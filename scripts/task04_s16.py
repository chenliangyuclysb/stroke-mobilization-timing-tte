"""S16 analysis with Jeffreys-penalized B hazards and a Firth outcome model."""

import numpy as np
import pandas as pd

from task03_common import StepError
from task03_firth import FirthModelError
from task04_endpoint import OutcomeModelFailure, outcome_fit_summary, prepare_outcome_fit
from task04_jeffreys import JeffreysFitError, fit_jeffreys
from task04_weights import ROLE, WeightModelFailure, design


def _validate_options(options):
    if (not isinstance(options, dict) or set(options) != {"max_iterations", "score_tolerance"}
            or type(options["max_iterations"]) is not int or options["max_iterations"] <= 0
            or type(options["score_tolerance"]) not in (int, float)
            or not np.isfinite(options["score_tolerance"]) or options["score_tolerance"] <= 0):
        raise StepError("S16 的惩罚估计数值参数无效。")


def _clipped_b_weights(log_weights, quantiles):
    values = log_weights.to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise WeightModelFailure("S16 的 B 组累积对数权重不可用。", stage="b_denominator",
                                 failure_type="invalid_weight")
    ordered = np.sort(values)
    limits = []
    for quantile in quantiles:
        position = (len(ordered) - 1) * quantile
        index = int(position)
        fraction = position - index
        if fraction == 0:
            limits.append(ordered[index])
        else:
            # Linear interpolation on the original scale, evaluated in log space.
            limits.append(np.logaddexp(ordered[index] + np.log1p(-fraction),
                                       ordered[index + 1] + np.log(fraction)))
    with np.errstate(over="ignore", under="ignore"):
        clipped = np.exp(np.clip(values, *limits))
    if not np.isfinite(clipped).all() or (clipped <= 0).any():
        raise WeightModelFailure("S16 的 B 组截断权重无法表示。", stage="b_denominator",
                                 failure_type="invalid_weight")
    return pd.Series(clipped, index=log_weights.index)


def _cloglog_predictor(matrix, event, offset, stage, options):
    try:
        coefficients = fit_jeffreys(matrix, event, link="cloglog", offset=offset, **options)
    except JeffreysFitError as error:
        if error.reason == "invalid_input":
            raise StepError("S16 的互补对数风险模型输入无效。") from None
        failure_type = {"rank_deficient": "insufficient_rank", "nonconvergence": "non_convergence"}.get(
            error.reason, "numerical_error",
        )
        raise WeightModelFailure("S16 的互补对数风险模型未得到可用拟合。", stage=stage,
                                 failure_type=failure_type) from None
    predictor = matrix @ coefficients + offset
    if not np.isfinite(predictor).all():
        raise WeightModelFailure("S16 的互补对数风险模型给出非有限线性预测。", stage=stage,
                                 failure_type="non_finite_estimate")
    return predictor


def _b_weights(baseline, risk, settings, retained, options):
    main, block = settings["main_hours"], settings["block_hours"]
    observations = risk.loc[risk["micros_after_t0"].lt(main * 3_600_000_000)].copy()
    observations["block"] = observations["micros_after_t0"] // (block * 3_600_000_000)
    exposure = (observations["interval_end"] - observations["node_time"]).dt.total_seconds().to_numpy() / (block * 3600)
    if not np.all((exposure > 0) & (exposure <= 1)):
        raise StepError("S16 的实际风险时段长度越界或缺失。")
    if observations.empty or not len(retained):
        raise WeightModelFailure("S16 的 B 组缺少风险记录或保留克隆。", stage="b_denominator",
                                 failure_type="degenerate_response")
    offset = np.log(exposure)
    event = observations["starts_oob"].to_numpy(dtype=bool)
    denominator = design.risk_matrix(baseline, observations, ROLE, settings, True, time_terms=("block",),
                                     baseline_spec=design.restricted_baseline_spec(),
                                     interactions=design.ICH_INTERACTIONS)
    time_columns = pd.get_dummies(observations["block"], drop_first=True, dtype=float).to_numpy()
    numerator = np.column_stack((np.ones(len(observations)), time_columns))
    denominator_eta = _cloglog_predictor(denominator, event, offset, "b_denominator", options)
    numerator_eta = _cloglog_predictor(numerator, event, offset, "b_numerator", options)
    keep = observations["stay_id"].isin(retained).to_numpy()
    if event[keep].any():
        raise StepError("S16 的 B 组保留克隆与已识别离床事件不一致。")
    den, num = denominator_eta[keep], numerator_eta[keep]
    # log(S_num / S_den) = exp(eta_den) - exp(eta_num), with the interval offset included.
    # Factor out the larger term and use expm1 to avoid cancellation for near-equal predictors.
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        difference = np.abs(den - num)
        magnitude = np.exp(np.maximum(den, num) + np.log(-np.expm1(-difference)))
        log_ratio = np.copysign(magnitude, den - num)
    if not np.isfinite(log_ratio).all():
        raise WeightModelFailure("S16 的 B 组时段对数权重无法表示。", stage="b_denominator",
                                 failure_type="invalid_weight")
    paths = pd.Series(log_ratio, index=observations.loc[keep, "stay_id"].to_numpy())
    if not retained.isin(paths.index).all():
        raise StepError("S16 的 B 组保留克隆缺少风险时段。")
    cumulative = paths.groupby(level=0).sum().reindex(retained)
    return _clipped_b_weights(cumulative, settings["weight_quantiles"])


def fit_s16_weights(baseline, risk, settings, supplement, *, penalized_options):
    """Reuse locked A Firth weights and fit penalized B weights for the same clone risk sets."""
    _validate_options(penalized_options)
    main, block = settings["main_hours"], settings["block_hours"]
    if (main, block) != (24, 12) or baseline.index.name != "stay_id" or not baseline.index.is_unique:
        raise StepError("S16 的权重输入没有唯一的患者抽样键或锁定窗口。")
    a_censor, b_censor = design.clone_flags(baseline, main)
    try:
        _, a_weights, _ = design.restricted_a_weights(baseline, risk, block, settings, supplement)
    except (design.ModelFailure, FirthModelError) as error:
        if error.failure_type in {"invalid_input", "unexpected_node_state"}:
            raise StepError(str(error)) from None
        raise WeightModelFailure(str(error), stage="a_firth", failure_type=error.failure_type) from None
    if not a_weights.index.equals(baseline.index[a_censor.isna()]):
        raise StepError("S16 的 A 组权重与锁定的保留克隆不一致。")
    b_weights = _b_weights(baseline, risk, settings, baseline.index[b_censor.isna()], penalized_options)
    return {"A": a_weights, "B": b_weights}


def fit_s16_outcome(baseline, weights, outcome, *, penalized_options):
    """Fit the locked weighted outcome design using Firth logistic regression."""
    _validate_options(penalized_options)
    data = prepare_outcome_fit(baseline, weights, outcome, require_both_outcomes=False)
    try:
        coefficients = fit_jeffreys(data.design, data.observed, link="logit", weights=data.weights,
                                    **penalized_options)
    except JeffreysFitError as error:
        if error.reason == "invalid_input":
            raise StepError("S16 的 Firth 结局模型输入无效。") from None
        raise OutcomeModelFailure("S16 的 Firth 结局模型未得到可用拟合。", model="outcome",
                                  failure_type=error.reason) from None
    return outcome_fit_summary(data, coefficients)


def estimate_s16(baseline, risk, outcome, settings, supplement, *, penalized_options):
    """Obtain the S16 standardized risks and contrasts using the same fits as bootstrap."""
    weights = fit_s16_weights(baseline, risk, settings, supplement, penalized_options=penalized_options)
    return fit_s16_outcome(baseline, weights, outcome, penalized_options=penalized_options)

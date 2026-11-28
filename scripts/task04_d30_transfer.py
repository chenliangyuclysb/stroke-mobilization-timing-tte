"""S2 arm-specific ICU-transfer censoring weights for TASK_04."""

import numpy as np
import pandas as pd

from task03_common import StepError
from task03_d15 import CORE_BASELINE, CORE_NUMERIC, baseline_groups, rass_groups
from task04_d29_sensitivity import D29_WEIGHT_FALLBACK, LABELS, SensitivityResult, compare_design
from task04_d29_sensitivity import event_counts, fit_weights_sensitivity
from task04_endpoint import OutcomeModelFailure, _check_separation
from task04_s16 import _clipped_b_weights, _cloglog_predictor
from task04_weights import WeightModelFailure, design


def _sources(ctx, baseline, settings):
    source = ctx.config["task_03"]["design_restricted"]
    hours = settings["main_hours"]
    with ctx.connect() as db:
        ctx.bind_parquet(db, "s2_exposure", ctx.derived(source["exposure_key"]))
        ctx.bind_parquet(db, "s2_tv", ctx.derived(source["tv_key"]))
        db.register("s2_index", baseline[["t0"]].reset_index())
        boundaries = db.execute("""
            SELECT x.stay_id, x.icu_outtime, x.deathtime, x.observation_end
            FROM s2_index i JOIN s2_exposure x USING (stay_id, t0)
            ORDER BY x.stay_id
        """).fetchdf().set_index("stay_id", verify_integrity=True)
        nodes = db.execute("""
            SELECT v.stay_id, v.node_time, v.gcs AS tv_gcs, v.rass AS tv_rass,
                   v.rass_fallback_used AS tv_rass_fallback_used, v.fio2 AS tv_fio2,
                   v.spo2 AS tv_spo2, v.vasopressor AS tv_vasopressor,
                   v.invasive_ventilation AS tv_invasive_ventilation
            FROM s2_index i JOIN s2_tv v USING (stay_id, t0)
            WHERE v.node_time >= i.t0 AND v.node_time < i.t0 + (? * INTERVAL 1 HOUR)
            ORDER BY v.stay_id, v.node_time
        """, [hours]).fetchdf()
    if (not boundaries.index.equals(baseline.index) or boundaries["icu_outtime"].isna().any()
            or not boundaries["observation_end"].eq(baseline["observation_end"]).all()
            or nodes.duplicated(["stay_id", "node_time"]).any()):
        raise StepError("S2 的转出时间或时变协变量与锁定人群不一致。")
    rooms = boundaries["icu_outtime"]
    exit_before_death = boundaries["deathtime"].isna() | rooms.lt(boundaries["deathtime"])
    transfer = rooms.where(rooms.eq(boundaries["observation_end"]) & exit_before_death)
    absent = nodes["tv_fio2"].isna() & nodes["tv_invasive_ventilation"].eq(False).fillna(False)
    nodes.loc[absent, "tv_fio2"] = settings["fio2_without_invasive"]
    return transfer, nodes


def _window(baseline, transfer, deviation, planned):
    # A recorded transfer at an exact tie ends the ICU observation.
    censor_at_transfer = transfer.le(planned) & (deviation.isna() | transfer.le(deviation))
    end = pd.concat([planned, baseline["observation_end"], deviation], axis=1).min(axis=1)
    kept = baseline.index[deviation.isna() & ~censor_at_transfer]
    return end, transfer.where(censor_at_transfer), kept


def _transfer_periods(baseline, nodes, end, transfer, block):
    frame = nodes.loc[nodes["node_time"].lt(nodes["stay_id"].map(end))].copy()
    elapsed = frame["node_time"] - frame["stay_id"].map(baseline["t0"])
    period = pd.Timedelta(hours=block)
    if (elapsed.lt(pd.Timedelta(0)).any() or elapsed.mod(period).ne(pd.Timedelta(0)).any()
            or (frame.groupby("stay_id").size().reindex(baseline.index, fill_value=0)
                != ((end - baseline["t0"]) / period).map(np.ceil)).any()):
        raise StepError("S2 的实际风险时段未与 12 小时网格对齐。")
    frame["block"] = (elapsed // period).astype(int)
    interval_end = frame["node_time"] + period
    terminal = frame["stay_id"].map(end)
    interval_end = interval_end.where(interval_end.le(terminal), terminal)
    exposure = ((interval_end - frame["node_time"]) / period).to_numpy(dtype=float)
    if not np.all((0 < exposure) & (exposure <= 1)):
        raise StepError("S2 的可观察小时数越界。")
    event = interval_end.eq(frame["stay_id"].map(transfer)).to_numpy(dtype=bool)
    if int(event.sum()) != int(transfer.notna().sum()):
        raise StepError("S2 的转出事件未唯一落入风险时段。")
    return frame, event, np.log(exposure)


def _predict(matrix, event, offset, stage, options):
    if options is not None:
        return _cloglog_predictor(matrix, event, offset, stage, options)
    try:
        _check_separation(matrix, event)
        eta, _ = design.binomial_predictions(matrix, event, offset=offset)
    except OutcomeModelFailure as error:
        raise WeightModelFailure("S2 转出模型分离或分离诊断失败。", stage=stage,
                                 failure_type=error.failure_type) from None
    except design.ModelFailure as error:
        raise WeightModelFailure("S2 转出模型无法拟合。", stage=stage,
                                 failure_type=error.failure_type) from None
    return eta + offset


def _arm_log_weights(ctx, groups, nodes, end, transfer, retained, block, supplement, options):
    rows, event, offset = _transfer_periods(groups, nodes, end, transfer, block)
    fields = ctx.d29["sensitivity"]["s2"]
    rows["tv_rass_or_eye_group"] = rass_groups(rows["tv_rass"], rows["tv_rass_fallback_used"], supplement)
    rows = rows.join(groups[[*CORE_NUMERIC, *CORE_BASELINE]], on="stay_id", validate="many_to_one")
    denominator = design.model_matrix(rows, (*CORE_NUMERIC, *fields["tv_numeric"]),
                                      (*CORE_BASELINE, *fields["tv_categorical"], "block"))
    numerator = np.column_stack((np.ones(len(rows)), pd.get_dummies(rows["block"], drop_first=True, dtype=float)))
    eta_d = _predict(denominator, event, offset, "b_denominator", options)
    eta_n = _predict(numerator, event, offset, "b_numerator", options)
    keep = rows["stay_id"].isin(retained).to_numpy()
    difference = eta_d[keep] - eta_n[keep]
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        magnitude = np.exp(np.maximum(eta_d[keep], eta_n[keep]) + np.log(-np.expm1(-np.abs(difference))))
    accumulated = pd.Series(np.copysign(magnitude, difference), index=rows.loc[keep, "stay_id"])
    if not np.isfinite(accumulated).all():
        raise WeightModelFailure("S2 转出权重不可表示。", stage="b_denominator", failure_type="invalid_weight")
    return accumulated.groupby(level=0).sum().reindex(retained)


def _product_weights(ctx, baseline, risk, nodes, windows, settings, supplement, options):
    groups = baseline_groups(baseline, supplement)
    uncapped = settings | {"weight_quantiles": (0.0, 1.0)}
    strategy = fit_weights_sensitivity(baseline, risk, uncapped, supplement, penalized_options=options)
    final = {}
    for arm, (end, transfer, retained) in zip(("A", "B"), windows, strict=True):
        transfer_logs = _arm_log_weights(ctx, groups, nodes, end, transfer, retained, settings["block_hours"],
                                         supplement, options)
        final[arm] = _clipped_b_weights(
            np.log(strategy[arm].reindex(retained)) + transfer_logs, settings["weight_quantiles"],
        )
    return final


def run_s2(ctx, baseline, risk, outcome, weights, settings, supplement, fit_binary):
    """Apply D30-3 and the D29 design gate to both strategy arms."""
    transfer, nodes = _sources(ctx, baseline, settings)
    a_deviation, b_deviation = design.clone_flags(baseline, settings["main_hours"])
    b_end = baseline["t0"] + pd.Timedelta(hours=settings["main_hours"])
    windows = (_window(baseline, transfer, a_deviation, baseline["a_end"]),
               _window(baseline, transfer, b_deviation, b_end))
    kept = {arm: window[2] for arm, window in zip(("A", "B"), windows, strict=True)}
    retained = tuple(len(value) for value in kept.values())
    counts = event_counts(outcome, kept)
    method = "原策略偏离权重 × 稳定化转出权重，乘积截断"
    base = dict(key="S2", description=LABELS["S2"], counts=counts, retained_counts=retained)
    if min(counts[0], counts[2]) < ctx.d29["minimum_events"]:
        return SensitivityResult(**base, design_status="未评估（事件数不足）", weight_method="未拟合",
                                 unavailable="事件数不足，仅描述")
    try:
        final = _product_weights(ctx, baseline, risk, nodes, windows, settings, supplement, None)
    except WeightModelFailure as error:
        if error.reason not in D29_WEIGHT_FALLBACK and error.failure_type != "non_finite_estimate":
            return SensitivityResult(**base, design_status="未评估（权重拟合失败）", weight_method=method,
                                     unavailable="不可估计（原权重拟合失败）")
        method = "S16 惩罚权重 × 惩罚稳定化转出权重，乘积截断"
        try:
            final = _product_weights(ctx, baseline, risk, nodes, windows, settings, supplement,
                                     ctx.analysis04["d28"]["penalized_options"])
        except WeightModelFailure:
            return SensitivityResult(**base, design_status="未评估（权重拟合失败）", weight_method=method,
                                     unavailable="不可估计（惩罚权重拟合失败）")
    passed, ratios, maximum = compare_design(baseline, final, ctx)
    if not passed:
        return SensitivityResult(**base, design_status="未通过", weight_method=method, ess_ratios=ratios,
                                 max_abs_smd=maximum, unavailable="不可估计（未通过设计门槛），仅描述")
    return SensitivityResult(**base, design_status="通过", weight_method=method, ess_ratios=ratios,
                             max_abs_smd=maximum, estimate=fit_binary(ctx, baseline, final, outcome))

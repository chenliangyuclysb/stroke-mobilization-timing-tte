"""D30 S14 chained baseline imputation and Rubin pooling over all 20 sets."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp

from task03_common import StepError
from task04_d29_models import BinaryEstimate
from task04_d29_sensitivity import (
    D29_WEIGHT_FALLBACK, LABELS, SensitivityResult, compare_design, event_counts,
    fit_weights_sensitivity, rubin_pool,
)
from task04_weights import WeightModelFailure, design


ORDERED_FIELDS = {"admission_to_t0_hours", "limb_strength_min"}
BINARY_FIELDS = {
    "gcs_verbal_ett", "rass_fallback_used", "cam_icu_positive", "icp_monitored", "invasive_ventilation",
    "vasopressor", "evd_in_place", "pt_consult", "ot_consult", "dnr_dni", "thrombolysis_in_hospital",
    "thrombolysis_outside", "thrombectomy", "outside_hospital_transfer", "ich_ivh", "ich_infratentorial",
    "prior_support_discharge", "charlson_dementia",
}
GCS_COMPONENTS = ("gcs_eye", "gcs_motor", "gcs_verbal")


@dataclass(frozen=True)
class ImputationTarget:
    name: str
    method: str
    missing: np.ndarray
    donors: np.ndarray


class ImputationFailure(Exception):
    """An imputation model could not produce all required values."""


def _imputation_settings(ctx):
    settings = ctx.d29["sensitivity"]["s14"]
    if (settings["imputations"] != 20 or settings["minimum_pass"] != 18
            or type(settings["seed"]) is not int or settings["seed"] < 0
            or any(type(settings[key]) is not int or settings[key] <= 0
                   for key in ("sweeps", "pmm_donors"))
            or any(type(value) not in {int, float} or not np.isfinite(value) or value <= 0
                   for value in (settings.get("pmm_ridge", 1.0e-5), settings.get("logistic_prior_sd", 2.5)))):
        raise StepError("S14 的插补配置与 D30 不一致。")
    return settings


def _protocol_missing(frame, name, null):
    """Leave protocol-inapplicable values structural, even in the completed sets."""
    supported = np.ones(len(frame), dtype=bool)
    if name in {"ich_ivh", "ich_infratentorial"}:
        supported = frame["stroke_type"].eq("ich").fillna(False).to_numpy(dtype=bool)
    elif name == "rass_eye_score":
        supported = frame["rass_fallback_used"].eq(True).fillna(False).to_numpy(dtype=bool)
    elif name == "gcs_verbal":
        supported = ~frame["gcs_verbal_ett"].eq(True).fillna(False).to_numpy(dtype=bool)
    return null & supported, ~null & supported


def _prepare_frame(baseline):
    numeric, categorical = design.restricted_baseline_spec()
    variables = tuple(dict.fromkeys((*numeric, *categorical)))
    if not baseline.columns.is_unique or not set(variables).issubset(baseline.columns):
        raise StepError("S14 缺少锁定的基线模型字段。")
    source = baseline.copy()
    for name in numeric:
        source[name] = design.numeric_covariate(source[name])
    # Unknown race is an originally encoded missing category, whereas EVD
    # state records the protocol's uncertainty state and remains unchanged.
    race = source["race_group"].astype("string")
    source["race_group"] = race.mask(race.str.strip().str.lower().eq("unknown"))
    ordinal = set(numeric) | ORDERED_FIELDS
    targets = []
    for name in variables:
        if name == "gcs":
            continue  # Compute missing totals from the imputed item scores.
        missing, donors = _protocol_missing(source, name, source[name].isna().to_numpy())
        if not missing.any():
            continue
        if not donors.any():
            raise ImputationFailure("S14 至少一个基线字段缺少适用的插补供者。")
        method = "pmm" if name in ordinal else "binary" if name in BINARY_FIELDS else "nominal"
        targets.append(ImputationTarget(name, method, missing, donors))
    return source, variables, ordinal, targets


def _numeric_values(column, name, settings):
    if name == "admission_to_t0_hours":
        first, second, latest = settings["admission_to_t0_hours_categories"]
        order = {str(first): first, str(second): second, f"at_least_{latest}": latest}
        return column.astype("string").map(order).to_numpy(dtype=float, na_value=np.nan)
    return pd.to_numeric(column, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _model_matrix(completed, name, variables, ordinal, auxiliaries, settings):
    terms = [np.ones((len(completed), 1)), auxiliaries]
    for field in variables:
        if field == name or (name in GCS_COMPONENTS and field == "gcs"):
            continue
        values = completed[field]
        if field in ordinal:
            numeric = _numeric_values(values, field, settings)
            present = np.isfinite(numeric)
            if present.any():
                scale = numeric[present].std()
                if scale > 0:
                    scaled = np.zeros(len(numeric))
                    scaled[present] = (numeric[present] - numeric[present].mean()) / scale
                    terms.append(scaled[:, None])
            if present.any() and not present.all():
                terms.append((~present).astype(float)[:, None])
        else:
            strings = values.astype("string").fillna("__structural__")
            terms.append(pd.get_dummies(strings, drop_first=True, dtype=float).to_numpy())
    return np.column_stack(terms)


def _supported_columns(x, observed):
    return x[:, np.any(x[observed] != 0, axis=0)]


def _pmm(matrix, donor_y, observed, missing, rng, donors, ridge):
    x = _supported_columns(matrix, observed)
    xo = x[observed]
    count = min(donors, len(donor_y))
    if len(donor_y) <= 1 or np.ptp(donor_y) == 0:
        return rng.integers(len(donor_y), size=missing.sum())
    normal = xo.T @ xo
    normal.flat[:: len(normal) + 1] += ridge * normal.diagonal().copy()
    factor = cholesky(normal, lower=True)
    mean = cho_solve((factor, True), xo.T @ donor_y)
    residual = donor_y - xo @ mean
    variance = residual @ residual / rng.chisquare(max(1, len(donor_y) - np.linalg.matrix_rank(xo)))
    draw = mean + np.sqrt(variance) * solve_triangular(factor.T, rng.normal(size=len(mean)))
    predictions = xo @ mean
    distances = np.abs((x[missing] @ draw)[:, None] - predictions)
    # Randomize ties after collapsing differences below numerical precision.
    scale = np.maximum(1.0, distances.max(axis=1))
    distances = np.round(distances / scale[:, None], 10)
    perm = rng.permutation(len(donor_y))
    nearest = perm[np.argsort(distances[:, perm], axis=1, kind="stable")[:, :count]]
    return nearest[np.arange(len(nearest)), rng.integers(count, size=len(nearest))]


def _logistic_draw(matrix, label_ids, class_count, observed, missing, rng, prior_sd):
    """Binary or multinomial logistic, with weak normal priors and a Laplace draw."""
    if class_count == 1:
        return np.zeros(missing.sum(), dtype=int)
    x = _supported_columns(matrix, observed)
    xo = x[observed]
    terms, columns = class_count - 1, x.shape[1]
    rows = np.arange(len(xo))
    inverse_prior = prior_sd ** -2

    def likelihood(coefficients):
        eta = np.column_stack((xo @ coefficients.reshape(terms, columns).T, np.zeros(len(xo))))
        normalizer = logsumexp(eta, axis=1)
        probabilities = np.exp(eta - normalizer[:, None])
        return eta, normalizer, probabilities

    def objective(coefficients):
        eta, normalizer, residual = likelihood(coefficients)
        loss = (normalizer - eta[rows, label_ids]).sum()
        residual[rows, label_ids] -= 1
        score = (residual[:, :terms].T @ xo).ravel()
        return loss + inverse_prior * np.dot(coefficients, coefficients) / 2, score + inverse_prior * coefficients

    fit = minimize(objective, np.zeros(terms * columns), jac=True, method="L-BFGS-B")
    if not fit.success or not np.isfinite(fit.x).all():
        raise ImputationFailure("S14 分类插补模型未得到有限解。")
    probabilities = likelihood(fit.x)[2][:, :terms]
    information = np.empty((terms * columns, terms * columns))
    for a in range(terms):
        for b in range(a + 1):
            block = xo.T @ (xo * (probabilities[:, a] * (int(a == b) - probabilities[:, b]))[:, None])
            left, right = slice(a * columns, (a + 1) * columns), slice(b * columns, (b + 1) * columns)
            information[left, right] = block
            information[right, left] = block.T
    information.flat[:: len(information) + 1] += inverse_prior
    factor = cholesky(information, lower=True)
    draw = fit.x + solve_triangular(factor.T, rng.normal(size=len(fit.x)))
    eta = np.column_stack((x[missing] @ draw.reshape(terms, columns).T, np.zeros(missing.sum())))
    probabilities = np.exp(eta - logsumexp(eta, axis=1)[:, None])
    cumulative = np.cumsum(probabilities, axis=1)
    return (rng.random(len(eta))[:, None] > cumulative[:, :-1]).sum(axis=1)


def _update_gcs(completed, source):
    eligible = source["gcs"].isna() & ~source["gcs_verbal_ett"].eq(True).fillna(False)
    completed.loc[eligible, "gcs"] = completed.loc[eligible, list(GCS_COMPONENTS)].sum(axis=1, min_count=3)


def _imputed_sets(baseline, outcome, settings, options):
    source, variables, ordinal, targets = _prepare_frame(baseline)
    unknown = outcome.isna().to_numpy(dtype=float)
    early = source["first_oob_time"].le(source["a_end"]).fillna(False).to_numpy(dtype=float)
    auxiliaries = np.column_stack((outcome.fillna(0).to_numpy(dtype=float), unknown, early))
    streams = np.random.SeedSequence(options["seed"]).spawn(options["imputations"])
    for stream in streams:
        rng = np.random.default_rng(stream)
        completed = source.copy()
        for target in targets:
            observed = source.loc[target.donors, target.name].to_numpy()
            completed.loc[target.missing, target.name] = rng.choice(observed, size=target.missing.sum())
        _update_gcs(completed, source)
        for _ in range(options["sweeps"]):
            for target in targets:
                name = target.name
                matrix = _model_matrix(completed, name, variables, ordinal, auxiliaries, settings)
                values = source.loc[target.donors, name]
                if target.method == "pmm":
                    donor_y = _numeric_values(values, name, settings)
                    if not np.isfinite(donor_y).all():
                        raise StepError("S14 有序变量超出锁定的编码。")
                    draw = _pmm(matrix, donor_y, target.donors, target.missing, rng,
                                options["pmm_donors"], options.get("pmm_ridge", 1.0e-5))
                    completed.loc[target.missing, name] = values.to_numpy()[draw]
                else:
                    classes, inverse = np.unique(values.to_numpy(), return_inverse=True)
                    if target.method == "binary" and len(classes) > 2:
                        raise StepError("S14 二分类变量的原始类别数不正确。")
                    pred = _logistic_draw(matrix, inverse, len(classes), target.donors, target.missing,
                                          rng, options.get("logistic_prior_sd", 2.5))
                    completed.loc[target.missing, name] = classes[pred]
                if name in GCS_COMPONENTS:
                    _update_gcs(completed, source)
        changed_code = source["dnr_dni"].isna() & completed["dnr_dni"].notna()
        completed.loc[changed_code, "dnr_dni_status"] = np.where(
            completed.loc[changed_code, "dnr_dni"].astype(bool), "dnr_dni", "full_code",
        )
        yield completed


def _fit_imputed_weights(ctx, sample, risk, settings, supplement):
    try:
        return fit_weights_sensitivity(sample, risk, settings, supplement), False
    except WeightModelFailure as error:
        if error.reason not in D29_WEIGHT_FALLBACK and error.failure_type != "non_finite_estimate":
            return None, False
    try:
        penalty = ctx.config["task_04"]["d28"]["penalized_options"]
        return fit_weights_sensitivity(sample, risk, settings, supplement, penalized_options=penalty), True
    except WeightModelFailure:
        return None, True


def run_s14(ctx, baseline, risk, outcome, weights, settings, supplement, fit_binary):
    """Apply D30 pooling even when individual completed sets fail the design gate."""
    options = _imputation_settings(ctx)
    key, label = "S14", LABELS["S14"]
    count = options["imputations"]
    indexes = {arm: weights[arm].index for arm in ("A", "B")}
    counts = event_counts(outcome, indexes)
    retained = tuple(len(indexes[arm]) for arm in ("A", "B"))
    if min(counts[0], counts[2]) < ctx.d29["minimum_events"]:
        return SensitivityResult(key, label, "未评估（事件数不足）", "未拟合", counts,
                                 unavailable="事件数不足，仅描述", retained_counts=retained)
    fits, ratios, maxima = [], [], []
    passes = penalties = 0
    try:
        for number, completed in enumerate(_imputed_sets(baseline, outcome, settings, options), 1):
            fitted_weights, penalized = _fit_imputed_weights(ctx, completed, risk, settings, supplement)
            penalties += int(penalized)
            if fitted_weights is not None:
                if any(not fitted_weights[arm].index.equals(indexes[arm]) for arm in indexes):
                    raise StepError("S14 插补改变了固定策略下的保留克隆。")
                passed, ess, maximum = compare_design(completed, fitted_weights, ctx)
                passes += int(passed)
                ratios.append(ess)
                if maximum is not None:
                    maxima.append(maximum)
                fit = fit_binary(ctx, completed, fitted_weights, outcome)
                if fit.points is not None and fit.variances is not None:
                    fits.append(fit)
            if number % 5 == 0 or number == count:
                ctx.log_progress(f"S14 已处理 {ctx.mask(number)} / {count} 套插补。")
    except (ImputationFailure, np.linalg.LinAlgError):
        return SensitivityResult(key, label, "插补模型未完成", "—", counts,
                                 unavailable="不可估计（无法生成全部插补数据）", retained_counts=retained)

    gate = "通过" if passes >= options["minimum_pass"] else "未通过设计门槛"
    design_status = gate
    method = f"S16 惩罚权重用于 {ctx.mask(penalties)} 套" if penalties else "A 组 Firth／B 组原模型"
    min_ratios = tuple(np.min(ratios, axis=0)) if ratios else None
    max_smd = max(maxima) if maxima else None
    if len(fits) != count:
        return SensitivityResult(key, label, design_status, method, counts, min_ratios, max_smd,
                                 unavailable="不可估计（至少一套无法拟合，未剔除插补套）",
                                 retained_counts=retained)
    points, bounds = rubin_pool([fit.points for fit in fits], [fit.variances for fit in fits],
                                ctx.analysis04["d28"]["confidence_level"])
    model = "患者聚类三明治，Rubin 合并"
    if any("Firth" in fit.method for fit in fits):
        model += "（部分插补采用 Firth 结局估计）"
    estimate = BinaryEstimate(counts, points, bounds, method=model,
                              status="可估计" if gate == "通过" else gate)
    return SensitivityResult(key, label, design_status, method, counts, min_ratios, max_smd,
                             estimate=estimate, retained_counts=retained)

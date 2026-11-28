"""D29 secondary and safety endpoints from structured, local data."""

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgError, cho_factor, cho_solve, qr
from scipy.optimize import minimize
from scipy.special import log_expit
from scipy.stats import norm

from task03_common import StepError, sql_literal
from task04_endpoint import _outcome_design


SECONDARY_NAMES = {
    "snf": "出院至专业护理机构（SNF）",
    "ltac": "出院至长期急性照护机构（LTAC）",
    "hospice": "出院至临终关怀",
    "hospital_death": "院内死亡",
    "death_90d": "t0 后 90 天内全因死亡",
    "discharge_home": "出院回家（含家庭护理）",
    "ordinal_disposition": "有序出院去向（共同不利优势比）",
}
ORDINAL_LABELS = ("回家", "回家并接受家庭护理", "康复或辅助生活", "SNF 或 LTAC", "临终关怀或死亡")


def _endpoint_parameters(ctx):
    result = ctx.config["task_04"]["d29"]["endpoints"]
    groups = tuple(tuple(label.strip().upper() for label in level) for level in result["disposition_levels"])
    statuses = {
        key: tuple(label.strip().upper() for label in ctx.config["outcome_definition"][key])
        for key in ("adverse", "favorable", "unknown")
    }
    expected_known = set(statuses["adverse"]) | set(statuses["favorable"])
    labels = [label for group in groups for label in group]
    components = result["secondary_components"]
    if (len(groups) != 5 or any(not group for group in groups) or len(labels) != len(set(labels))
            or set(labels) != expected_known or expected_known.intersection(statuses["unknown"])
            or set(components) != {"snf", "ltac", "hospice", "hospital_death"}
            or set(components.values()) != set(statuses["adverse"]) or result["death_days"] != 90):
        raise StepError("D29 的次要结局分组与锁定结局定义不一致。")
    return result, groups, statuses["unknown"]


def _register_population(ctx, db, baseline):
    if (baseline.index.name != "stay_id" or not baseline.index.is_unique or baseline.empty
            or baseline.index.hasnans or "t0" not in baseline.columns or baseline["t0"].isna().any()):
        raise StepError("D29 结局基线索引无效。")
    population_key = ctx.config["task_03"]["design_final"]["population_key"]
    ctx.bind_parquet(db, "d29_population", ctx.derived(population_key))
    ctx.bind_parquet(db, "d29_admissions", ctx.parquet("hosp", "admissions"))
    ctx.bind_parquet(db, "d29_patients", ctx.parquet("hosp", "patients"))
    keys = pd.DataFrame({"position": np.arange(len(baseline)), "stay_id": baseline.index,
                         "t0": baseline["t0"].to_numpy()})
    db.register("d29_keys", keys)
    db.execute("""
        CREATE TEMP TABLE d29_index AS
        SELECT k.position, k.stay_id, k.t0, p.subject_id, p.hadm_id,
               a.admittime, a.dischtime, a.deathtime, a.hospital_expire_flag AS death_flag,
               NULLIF(upper(trim(a.discharge_location)), '') AS location, d.dod,
               a.hadm_id IS NOT NULL AS in_admissions, d.subject_id IS NOT NULL AS in_patients
        FROM d29_keys k
        JOIN d29_population p ON k.stay_id = p.stay_id AND k.t0 = p.t0 AND p.era_role = 'primary'
        LEFT JOIN d29_admissions a ON p.subject_id = a.subject_id AND p.hadm_id = a.hadm_id
        LEFT JOIN d29_patients d ON p.subject_id = d.subject_id
    """)
    checks, = db.execute("""
        SELECT count(*), count(DISTINCT position), count(DISTINCT subject_id), count(DISTINCT hadm_id),
               count(*) FILTER (WHERE in_admissions), count(*) FILTER (WHERE in_patients),
               count(*) FILTER (WHERE death_flag IS NOT NULL AND death_flag NOT IN (0, 1))
        FROM d29_index
    """).fetchall()
    if any(n != len(baseline) for n in checks[:-1]) or checks[-1]:
        raise StepError("D29 结局表与主分析患者没有一一对应，或院内死亡标记不可用。")


def secondary_outcomes(ctx, baseline):
    """Return the six binary and one ordinal SAP secondary endpoints in memory."""
    options, levels, unknown = _endpoint_parameters(ctx)
    components = options["secondary_components"]

    def codes(values):
        return ", ".join(map(sql_literal, values))

    location_levels = " ".join(
        f"WHEN location IN ({codes(level)}) THEN {index}" for index, level in enumerate(levels, start=1)
    )
    death_code = sql_literal(components["hospital_death"])
    with ctx.connect() as db:
        _register_population(ctx, db, baseline)
        db.execute(f"""
            CREATE TEMP TABLE d29_classified AS
            SELECT *, CASE
                WHEN death_flag = 1 OR location = {death_code} THEN TRUE
                WHEN death_flag = 0 OR location IN ({codes(sum(levels, ()))}) THEN FALSE
                ELSE NULL END AS in_hospital_death,
                CASE WHEN death_flag = 1 THEN {len(levels)}
                     {location_levels}
                     WHEN location IS NULL OR location IN ({codes(unknown)}) THEN NULL
                     ELSE -1 END AS ordinal_disposition
            FROM d29_index
        """)
        invalid, = db.execute("""
            SELECT count(*) FROM d29_classified
            WHERE ordinal_disposition = -1 OR dod < CAST(t0 AS DATE)
        """).fetchone()
        if invalid:
            raise StepError("D29 次要结局存在未映射出院去向或早于基线的死亡日期。")
        indicators = ", ".join(
            f"CASE WHEN in_hospital_death THEN 0 WHEN ordinal_disposition IS NULL THEN NULL "
            f"ELSE CAST(location = {sql_literal(components[key])} AS INTEGER) END AS {key}"
            for key in ("snf", "ltac", "hospice")
        )
        results = db.execute(f"""
            SELECT {indicators}, CAST(in_hospital_death AS INTEGER) AS hospital_death,
                   CAST(coalesce(dod <= CAST(t0 AS DATE) + INTERVAL {int(options['death_days'])} DAY, FALSE)
                        AS INTEGER) AS death_90d,
                   CAST(ordinal_disposition IN (1, 2) AS INTEGER) AS discharge_home,
                   ordinal_disposition
            FROM d29_classified ORDER BY position
        """).fetchdf()
    return {key: pd.Series(results[key].array, index=baseline.index, dtype="Float64", name=key)
            for key in SECONDARY_NAMES}


def _ordinal_scores(parameters, design, observed, level_count):
    """Return log probabilities and scores of one ordered logistic fit."""
    size = design.shape[1]
    strategy_and_controls = parameters[:size]
    cuts = parameters[size:]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        increments = np.exp(cuts[1:])
        boundaries = np.r_[-np.inf, cuts[0], cuts[0] + np.cumsum(increments), np.inf]
        prediction = design @ strategy_and_controls
        lo, hi = boundaries[observed] - prediction, boundaries[observed + 1] - prediction
        lo_present = observed > 0
        hi_present = observed < level_count - 1
        interior = lo_present & hi_present
        log_probability = log_expit(hi) + log_expit(-lo)
        log_probability[interior] += np.log(-np.expm1(lo[interior] - hi[interior]))
        lo_score = np.exp(log_expit(lo) + log_expit(-lo) - log_probability)
        hi_score = np.exp(log_expit(hi) + log_expit(-hi) - log_probability)

    coefficients = design * (lo_score - hi_score)[:, None]
    transformed = np.zeros((len(observed), level_count - 1))
    transformed[np.flatnonzero(lo_present), observed[lo_present] - 1] -= lo_score[lo_present]
    transformed[np.flatnonzero(hi_present), observed[hi_present]] += hi_score[hi_present]
    cut_scores = np.cumsum(transformed[:, ::-1], axis=1)[:, ::-1]
    cut_scores[:, 1:] *= increments
    return log_probability, np.column_stack((coefficients, cut_scores))


def _independent_controls(controls, strategy):
    # Keep the strategy coefficient outside the alias reduction. The intercept is in the cutpoints.
    basis = np.column_stack((np.ones(len(strategy)), strategy))
    orthogonal, _ = qr(basis, mode="economic")
    residual = controls - orthogonal @ (orthogonal.T @ controls)
    _, triangle, pivot = qr(residual, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(triangle))
    tolerance = max(controls.shape) * np.finfo(float).eps * max(np.linalg.norm(controls, axis=0))
    retained = pivot[:np.count_nonzero(diagonal > tolerance)]
    return np.column_stack((strategy, controls[:, retained]))


def _ordinal_fit(design, observed, weights, patients, level_count, config, confidence):
    params = design.shape[1]
    groups, group_index = np.unique(patients, return_inverse=True)
    threshold_count = level_count - 1
    if len(observed) <= params + threshold_count or len(groups) < 2:
        return None
    distribution = np.bincount(observed, weights=weights, minlength=level_count)
    if np.any(distribution <= 0):
        return None
    cumulative = np.cumsum(distribution)[:-1] / distribution.sum()
    thresholds = np.log(cumulative) - np.log1p(-cumulative)
    start = np.r_[np.zeros(params), thresholds[0], np.log(np.diff(thresholds))]
    weight_sum = weights.sum()

    def objective(values):
        log_likelihood, scores = _ordinal_scores(values, design, observed, level_count)
        if not np.all(np.isfinite(log_likelihood)) or not np.all(np.isfinite(scores)):
            return np.inf, np.zeros_like(values)
        return -(weights @ log_likelihood) / weight_sum, -(weights @ scores) / weight_sum

    fitted = minimize(objective, start, method="BFGS", jac=True,
                      options={"maxiter": config["max_iterations"], "gtol": config["score_tolerance"]})
    if not fitted.success or not np.isfinite(fitted.fun) or not np.all(np.isfinite(fitted.x)):
        return None
    _, scores = _ordinal_scores(fitted.x, design, observed, level_count)
    weighted_scores = scores * weights[:, None]
    cluster_scores = np.zeros((len(groups), len(fitted.x)))
    np.add.at(cluster_scores, group_index, weighted_scores)
    # Central differences of the analytical score provide observed information.
    steps = np.cbrt(np.finfo(float).eps) * np.maximum(1, np.abs(fitted.x))
    perturbations = np.diag(steps)
    information = weight_sum * np.column_stack([
        (objective(fitted.x + shift)[1] - objective(fitted.x - shift)[1]) / (2 * step)
        for shift, step in zip(perturbations, steps, strict=True)
    ])
    try:
        influence = cho_solve(cho_factor((information + information.T) / 2), cluster_scores.T)
    except (ValueError, LinAlgError):
        return None
    correction = (len(groups) / (len(groups) - 1)) * (len(observed) - 1) / (len(observed) - len(fitted.x))
    margin = norm.isf((1 - confidence) / 2) * np.sqrt(correction * np.sum(influence[0] ** 2))
    with np.errstate(over="ignore"):
        result = np.exp([fitted.x[0], fitted.x[0] - margin, fitted.x[0] + margin])
    if not np.isfinite(result).all() or np.any(result <= 0):
        return None
    return result


def _ordinal_bands(counts, threshold, minimum_levels):
    """Merge neighboring levels using pooled counts, with lower-level ties."""
    bands = [(index,) for index in range(counts.shape[1])]
    merged = counts.copy()
    while True:
        cumulative = merged.cumsum(axis=1)[:, :-1]
        if ((cumulative >= threshold) & (merged.sum(axis=1)[:, None] - cumulative >= threshold)).all():
            return merged, bands, True
        if len(bands) == minimum_levels:
            return merged, bands, False
        pooled = merged.sum(axis=0)
        smallest = int(np.argmin(pooled))
        neighbors = [index for index in (smallest - 1, smallest + 1) if 0 <= index < len(bands)]
        other = min(neighbors, key=lambda index: (pooled[index], index))
        first, second = sorted((smallest, other))
        bands[first] += bands.pop(second)
        merged[:, first] += merged[:, second]
        merged = np.delete(merged, second, axis=1)


def ordinal_estimate(ctx, baseline, weights, outcome):
    """Return the common odds ratio, interval, final bands and report counts inputs."""
    options, levels, _ = _endpoint_parameters(ctx)
    minimum_levels = options.get("ordinal_min_levels")
    if options.get("ordinal_event_rule") != "merge_cumulative" or minimum_levels != 3:
        raise StepError("D30 有序结局相邻等级合并规则尚未确认。")
    indexes, all_strategies, all_values, all_weights, counts = [], [], [], [], []
    for code, indicator in (("A", 1), ("B", 0)):
        arm = weights[code]
        values = outcome.reindex(arm.index)
        known = values.notna()
        categories = values.loc[known].to_numpy(dtype=int) - 1
        counts.append(np.bincount(categories, minlength=len(levels)))
        indexes.extend(baseline.index.get_indexer(arm.index[known]))
        all_strategies.extend(np.full(len(categories), indicator))
        all_values.extend(categories)
        all_weights.extend(arm.loc[known].to_numpy(dtype=float))
    counts, bands, adequate = _ordinal_bands(np.array(counts), ctx.d29["minimum_events"], minimum_levels)
    if not adequate:
        return None, counts, bands, "不可估计（三个等级的累计切点仍有低频组，未拟合）"
    if np.any(counts.sum(axis=0) == 0):
        return None, counts, bands, "不可估计（有序等级无观测）"
    mapping = np.empty(len(levels), dtype=int)
    for index, band in enumerate(bands):
        mapping[list(band)] = index
    covariates = _outcome_design(baseline)[np.asarray(indexes), 1:]
    design = _independent_controls(covariates, np.array(all_strategies))
    fit = _ordinal_fit(design, mapping[np.asarray(all_values)], np.array(all_weights), np.array(indexes), len(bands),
                       options["ordinal_fit"], ctx.config["task_04"]["d28"]["confidence_level"])
    status = "已估计，仅作探索性结果" if fit is not None else "不可估计（加权比例优势模型不收敛或方差不可估计）"
    return fit, counts, bands, status


def _binary_results(ctx, baseline, weights, outcomes, names):
    from task04_d29_models import binary_result_rows, event_cells, fit_binary

    lines = ["| 结局 | A 组事件/可判定 | B 组事件/可判定 | 方法 | 状态 |", "|---|---:|---:|---|---|"]
    retained_counts = (len(weights["A"]), len(weights["B"]))
    rows = []
    for key, label in names.items():
        estimate = fit_binary(ctx, baseline, weights, outcomes[key])
        a, b = event_cells(ctx, estimate.counts, retained_counts=retained_counts)
        lines.append(f"| {label} | {a} | {b} | {estimate.method} | {estimate.status} |")
        rows.extend(binary_result_rows(label, estimate))
    return lines, rows


def _effect_table(rows):
    header = ["| 结局或效应量 | 估计 | 95% CI | 方法 | 状态 |", "|---|---:|---:|---|---|"]
    return header + ["| " + " | ".join(row) + " |" for row in rows]


def secondary(ctx, baseline, weights, *, include_ordinal=False):
    """Generate only the authorized D29 secondary results and masked counts."""
    outcomes = secondary_outcomes(ctx, baseline)
    names = {key: label for key, label in SECONDARY_NAMES.items() if key != "ordinal_disposition"}
    lines, rows = _binary_results(ctx, baseline, weights, outcomes, names)
    method = "加权比例优势模型，患者聚类三明治"
    ordinal_name = SECONDARY_NAMES["ordinal_disposition"]
    if include_ordinal:
        fit, counts, bands, status = ordinal_estimate(ctx, baseline, weights, outcomes["ordinal_disposition"])
        levels = ["＋".join(ORDINAL_LABELS[index] for index in band) for band in bands]
        lines.extend(["", "有序结果仅作探索。检查各策略的所有累计切点，每侧均须达到 D30 事件数门槛。"
                         "需要合并时按两策略合计频数找出最少等级及相邻较少等级。并列取原顺序较低的等级。"
                         "下表为实际使用的分组。", "",
                      "| 有序出院去向 | A 组 | B 组 |", "|---|---:|---:|"])
        cells = []
        minimum = ctx.config["privacy"]["min_cell"]
        # Home and adverse component totals are also released in the binary table.
        independent_band = next(index for index, band in enumerate(bands) if 2 in band)
        for strategy, arm in zip(("A", "B"), counts, strict=True):
            displayed = [ctx.mask(int(count)) for count in arm]
            small = int((arm < minimum).sum())
            unknown = len(weights[strategy]) - int(arm.sum())
            if small == 1 or (small == 0 and 0 < unknown < minimum):
                if arm[independent_band] >= minimum:
                    displayed[independent_band] = "—（互补遮盖）"
                else:
                    displayed = [value if count < minimum else "—（互补遮盖）"
                                 for value, count in zip(displayed, arm, strict=True)]
            cells.append(displayed)
        for label, a, b in zip(levels, *cells, strict=True):
            lines.append(f"| {label} | {a} | {b} |")
        ordinal = ("—", "—") if fit is None else (f"{fit[0]:.3f}", f"{fit[1]:.3f} 至 {fit[2]:.3f}")
        rows.append((ordinal_name, *ordinal, method, status))
    else:
        rows.append((ordinal_name, "—", "—", method, "待确认低事件数规则，未拟合"))
    lines.extend(["", "事件数和可判定数均基于各策略未删失克隆。必要时同时遮盖分母以免反推出小计数。"
                     "院内死亡同时是主要结局组成项和次要结局。"
                     "90 天死亡以 t0 日期起算，缺失的死亡日期按存活处理。",
                  "", *_effect_table(rows)])
    return lines, rows

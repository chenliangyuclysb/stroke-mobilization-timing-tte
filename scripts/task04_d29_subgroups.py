"""Prespecified subgroup risk differences and patient-clustered interaction tests."""

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.stats import chi2

from task03_common import StepError
from task04_d28_interval import _clustered_coefficient_covariance, margin_intervals
from task04_d29_models import clone_counts, event_cells, fit_coefficients, result_table
from task04_endpoint import OutcomeModelFailure, _outcome_design, prepare_outcome_fit


def _strata(ctx, baseline):
    levels = ctx.d29["subgroups"]
    age_threshold = ctx.d29["subgroup_age"]
    age = pd.to_numeric(baseline["age_at_admission"], errors="coerce")
    age_group = pd.Series(pd.NA, index=baseline.index, dtype="string")
    age_group.loc[age.lt(age_threshold)] = "younger"
    age_group.loc[age.ge(age_threshold)] = "older"
    return (
        ("卒中类型", baseline["stroke_type"], levels["stroke_type"]),
        ("年龄", age_group, {"younger": f"<{age_threshold} 岁", "older": f"≥{age_threshold} 岁"}),
        ("护理单元", baseline["careunit_group"], levels["careunit_group"]),
    )


def _subset(baseline, weights, outcome, include):
    sample = baseline.loc[include]
    retained = {arm: values.loc[values.index.isin(sample.index)] for arm, values in weights.items()}
    return sample, retained, outcome.loc[sample.index]


def _interaction_p(prediction, groups, levels, coefficients, covariance):
    representatives = [np.flatnonzero(groups.eq(level).to_numpy(dtype=bool))[0] for level in levels]
    strategy_contrasts = prediction[0, representatives] - prediction[1, representatives]
    contrasts = strategy_contrasts[1:] - strategy_contrasts[0]
    effects = contrasts @ coefficients
    variances = contrasts @ covariance @ contrasts.T
    try:
        quadratic = float(effects @ cho_solve(cho_factor(variances), effects))
    except (ValueError, LinAlgError):
        return None
    return float(chi2.sf(quadratic, len(effects))) if np.isfinite(quadratic) and quadratic >= 0 else None


def _group_results(ctx, name, baseline, weights, outcome, groups, labels):
    counts = []
    support = []
    threshold = ctx.d29["minimum_events"]
    for level, label in labels.items():
        sample, retained, endpoint = _subset(baseline, weights, outcome, groups.eq(level).fillna(False))
        cells = clone_counts(sample, retained, endpoint)
        a, b = event_cells(ctx, cells, retained_counts=(len(retained["A"]), len(retained["B"])))
        counts.append((name, label, a, b))
        if min(cells[0], cells[2]) >= threshold:
            support.append(level)

    estimates = {level: ("—", "—", "—", "任一策略事件数 <10，仅描述") for level in labels}
    interaction = (name, "—", "预设亚组事件支持不足，未检验")
    if not support:
        return counts, estimates, interaction

    sample, retained, endpoint = _subset(baseline, weights, outcome, groups.isin(support))
    sample_groups = groups.loc[sample.index]
    if len(support) > 1:
        modifiers = np.column_stack([sample_groups.eq(key).to_numpy(dtype=float) for key in support[1:]])
    else:
        modifiers = np.empty((len(sample), 0))
    controls = np.column_stack((_outcome_design(sample), modifiers))
    method = "—"
    try:
        data = prepare_outcome_fit(sample, retained, endpoint, covariates=controls, strategy_modifiers=modifiers)
        coefficients, method = fit_coefficients(ctx, data)
        covariance = _clustered_coefficient_covariance(data, coefficients)
    except (OutcomeModelFailure, StepError) as error:
        if isinstance(error, OutcomeModelFailure) and error.failure_type == "nonconvergence":
            method = "已尝试 Firth logistic"
        for level in support:
            estimates[level] = ("—", "—", method, "不可估计（结局或方差拟合失败）")
        return counts, estimates, (name, "—", "交互不可估计")

    prediction = data.prediction.reshape(2, len(sample), -1)
    for level in support:
        subset_prediction = prediction[:, sample_groups.eq(level).to_numpy(dtype=bool)].reshape(-1, len(coefficients))
        subset = replace(data, prediction=subset_prediction)
        try:
            fit, bounds, _ = margin_intervals(subset, coefficients, covariance=covariance,
                                              confidence_level=ctx.analysis04["d28"]["confidence_level"])
        except StepError:
            estimates[level] = ("—", "—", method, "不可估计（标准化或区间失败）")
            continue
        difference = f"{100 * fit[2]:.2f} 个百分点"
        interval = f"{100 * bounds[0, 2]:.2f} 至 {100 * bounds[1, 2]:.2f} 个百分点"
        estimates[level] = difference, interval, method, "可估计"

    if len(support) == len(labels) and len(support) > 1:
        p_value = _interaction_p(prediction, sample_groups, support, coefficients, covariance)
        if p_value is None:
            interaction = (name, "—", "交互项协方差不可估计")
        else:
            interaction = (name, "<0.001" if p_value < 0.001 else f"{p_value:.3f}", method)
    return counts, estimates, interaction


def subgroups(ctx, baseline, weights, outcome):
    """Keep primary weights and standardize predictions over each supported subgroup."""
    counts, rows, interactions = [], [], []
    for name, groups, labels in _strata(ctx, baseline):
        if not groups.dropna().isin(labels).all():
            raise StepError("发现未配置的预设亚组水平。")
        details, estimates, interaction = _group_results(ctx, name, baseline, weights, outcome, groups, labels)
        counts.extend(details)
        rows.extend((f"{name} · {label} · 风险差", *estimates[level]) for level, label in labels.items())
        interactions.append(interaction)

    lines = ["| 亚组变量 | 水平 | A 组事件/可判定 | B 组事件/可判定 |", "|---|---|---:|---:|"]
    lines.extend("| " + " | ".join(row) + " |" for row in counts)
    lines.extend(["", *result_table(rows), "", "| 交互项 | P 值 | 方法或状态 |", "|---|---:|---|"])
    lines.extend("| " + " | ".join(row) + " |" for row in interactions)
    lines.extend(["", "沿用原样本最终权重。按各亚组基线分布标准化风险差。"
                  "交互检验对结局模型策略与亚组的乘积项采用患者聚类 Wald 检验。"
                  "仅当全部预设水平达到事件数要求时给出交互检验。"])
    for name, value, method in interactions:
        rows.append((f"{name} · 交互检验", value if value == "—" else f"P = {value}", "—",
                     "患者聚类 Wald", method))
    return lines, rows

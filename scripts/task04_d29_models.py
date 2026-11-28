"""D29 fixed-weight binary outcome models and aggregate-safe reporting."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from task03_common import StepError
from task04_d28_interval import margin_intervals
from task04_endpoint import OutcomeModelFailure, _outcome_design, fit_locked_outcome, prepare_outcome_fit
from task04_jeffreys import JeffreysFitError, fit_jeffreys


@dataclass(frozen=True)
class BinaryEstimate:
    counts: tuple[int, int, int, int]
    points: np.ndarray | None = None
    bounds: np.ndarray | None = None
    variances: np.ndarray | None = None
    method: str = "—"
    status: str = "不可估计"


def clone_counts(baseline, weights, outcome):
    if (not baseline.index.is_unique or not isinstance(outcome, pd.Series)
            or not outcome.index.equals(baseline.index) or set(weights) != {"A", "B"}
            or not outcome.dropna().isin((0, 1)).all()):
        raise StepError("D29 二分类结局与患者索引不一致。")
    cells = []
    for arm in ("A", "B"):
        indexes = weights[arm].index
        if not indexes.is_unique or not indexes.isin(baseline.index).all():
            raise StepError("D29 克隆权重与原始样本索引不一致。")
        known = outcome.loc[indexes].dropna()
        cells.extend((int(known.eq(1).sum()), len(known)))
    return tuple(cells)


def fit_coefficients(ctx, data):
    try:
        return fit_locked_outcome(data), "加权 logistic，患者聚类三明治"
    except OutcomeModelFailure as error:
        if error.failure_type not in {"separation", "nonconvergence"}:
            raise
    try:
        fit = fit_jeffreys(data.design, data.observed, link="logit", weights=data.weights,
                           **ctx.analysis04["d28"]["penalized_options"])
    except JeffreysFitError:
        raise OutcomeModelFailure("Firth logistic 未得到可用拟合。", model="outcome",
                                  failure_type="nonconvergence") from None
    return fit, "Firth logistic，沿用原权重，患者聚类三明治"


def _named_covariates(ctx, baseline, names):
    from task04_weights import design

    if len(set(names)) != len(names) or not set(names).issubset(baseline.columns):
        raise StepError("D29 预设结局调整变量未全部找到。")
    locked = tuple(ctx.config["task_03"]["design_restricted"]["outcome_adjustment"]["covariates"])
    if tuple(names) == (*locked, "nihss"):
        nihss = design.numeric_covariate(baseline["nihss"])
        if nihss.isna().any():
            raise StepError("S15 结局拟合样本含缺失 NIHSS。")
        return np.column_stack((_outcome_design(baseline), nihss.to_numpy()))
    numeric = tuple(name for name in names if name in (*design.BASE_NUMERIC, *design.TEXT_NUMERIC))
    categorical = tuple(dict.fromkeys(("stroke_type", *(name for name in names if name not in numeric))))
    return design.model_matrix(baseline, numeric, categorical)


def fit_binary(ctx, baseline, weights, outcome, *, covariates=None):
    counts = clone_counts(baseline, weights, outcome)
    if min(counts[0], counts[2]) < ctx.d29["minimum_events"]:
        return BinaryEstimate(counts, status="任一策略事件数 <10，仅描述")
    method = "—"
    try:
        if isinstance(covariates, (tuple, list)) and all(isinstance(name, str) for name in covariates):
            covariates = _named_covariates(ctx, baseline, covariates)
        data = prepare_outcome_fit(baseline, weights, outcome, covariates=covariates)
        parameters, method = fit_coefficients(ctx, data)
        summary, bounds, variances = margin_intervals(
            data, parameters, confidence_level=ctx.analysis04["d28"]["confidence_level"],
        )
    except OutcomeModelFailure as error:
        reasons = {"rank_deficient": "标准化设计不可识别", "empty_level": "结局水平不足",
                   "nonconvergence": "Firth logistic 未收敛", "other": "结局或标准化拟合失败"}
        status = reasons.get(error.failure_type, "模型拟合失败")
        if error.failure_type == "nonconvergence":
            method = "已尝试 Firth logistic"
        return BinaryEstimate(counts, method=method, status=f"不可估计（{status}）")
    return BinaryEstimate(counts, np.asarray(summary[:4]), bounds, variances, method, "可估计")


def event_cells(ctx, counts, *, retained_counts=None):
    cells = []
    minimum = ctx.config["privacy"]["min_cell"]
    totals = counts[1::2] if retained_counts is None else retained_counts
    for events, observed, retained in zip(counts[::2], counts[1::2], totals, strict=True):
        if events >= minimum and observed - events < minimum:
            cells.append(f"— / {ctx.mask(observed)}（非事件 <{minimum}）" if retained == observed else
                         f"— / —（非事件 <{minimum}）")
        elif 0 < retained - observed < minimum:
            cells.append(f"{ctx.mask(events)} / —（未知 <{minimum}）")
        else:
            cells.append(f"{ctx.mask(events)} / {ctx.mask(observed)}")
    return tuple(cells)


def binary_result_rows(label, result):
    if result.points is None:
        return [(label, "—", "—", result.method, result.status)]
    names = ("策略 A 标准化风险", "策略 B 标准化风险", "风险差", "风险比")
    formats = ("{:.2%}", "{:.2%}", "{:.2f} 个百分点", "{:.3f}")
    rows = []
    for index, (name, fmt) in enumerate(zip(names, formats, strict=True)):
        multiplier = 100 if index == 2 else 1
        lower = fmt.format(multiplier * result.bounds[0, index])
        upper = fmt.format(multiplier * result.bounds[1, index])
        rows.append((f"{label} · {name}", fmt.format(multiplier * result.points[index]),
                     f"{lower} 至 {upper}", result.method, result.status))
    return rows


def result_table(rows):
    header = ["| 分析 | 点估计 | 95% CI | 估计方法 | 状态 |", "|---|---:|---:|---|---|"]
    return header + ["| " + " | ".join(row) + " |" for row in rows]

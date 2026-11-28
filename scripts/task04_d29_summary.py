"""E-values and consolidation of released phase-two results."""

from math import isfinite, sqrt

from task03_common import StepError
from task04_d28_interval import estimate_main_intervals


MAIN_HEADER = "| 指标 | 锁定点估计 | 主 95% CI（患者聚类三明治） | v1.0 Bootstrap 95% CI（作废） |"
S16_HEADER = "| 指标 | S16 点估计 | 95% Bootstrap 百分位 CI |"
MAIN_LABELS = ("策略 A 标准化风险", "策略 B 标准化风险", "风险差（A − B）", "风险比（A / B）")


def e_values(risk_ratio, lower, upper):
    """Return the point and nearest-null confidence-limit E-values."""
    if not all(isfinite(value) and value > 0 for value in (risk_ratio, lower, upper)) or not lower <= risk_ratio <= upper:
        raise StepError("E 值所用风险比与主区间不一致。")

    def value(ratio):
        ratio = max(ratio, 1 / ratio)
        return ratio + sqrt(ratio * (ratio - 1))

    point = value(risk_ratio)
    if lower <= 1 <= upper:
        return point, 1.0
    return point, value(upper if upper < 1 else lower)


def _read_table(report, header, fields):
    lines = report.splitlines()
    if lines.count(header) != 1:
        raise StepError("主分析或 S16 的既有表格缺失或重复。")
    rows = tuple(tuple(cell.strip() for cell in line.strip("|").split("|"))
                 for line in lines[lines.index(header) + 2:lines.index(header) + 6])
    if len(rows) != 4 or tuple(row[0] for row in rows) != MAIN_LABELS or any(len(row) != fields for row in rows):
        raise StepError("主分析或 S16 的既有指标行不完整。")
    return rows


def evalue_report(ctx, baseline, weights, outcome):
    """Use unrounded D28 estimates after matching their released risk-ratio display."""
    report = ctx.aggregate("primary").read_text(encoding="utf-8")
    fitted, bounds = estimate_main_intervals(
        baseline, weights, outcome, confidence_level=ctx.analysis04["d28"]["confidence_level"],
    )
    rr, lower, upper = float(fitted[3]), float(bounds[0, 3]), float(bounds[1, 3])
    published = _read_table(report, MAIN_HEADER, 4)[-1]
    if published[1:3] != (f"{rr:.3f}", f"{lower:.3f} 至 {upper:.3f}"):
        raise StepError("E 值的风险比或区间无法复现 D28 主分析汇总。")
    point, nearest = e_values(rr, lower, upper)
    return [
        "| 输入 | 风险比或界限 | E 值 |",
        "|---|---:|---:|",
        f"| D28 主分析点估计 | {rr:.3f} | {point:.3f} |",
        f"| D28 主分析 95% CI | {lower:.3f} 至 {upper:.3f} | {nearest:.3f} |",
        "",
        "区间 E 值使用最接近无效值 1 的界限。区间覆盖 1 时，区间 E 值为 1。",
        "[VanderWeele 与 Ding 的 E 值定义](https://pubmed.ncbi.nlm.nih.gov/28693043/)",
    ]


def summary_results(ctx, secondary, safety, subgroups, sensitivity):
    """Build one table using released main, phase-two and S16 metrics."""
    report = ctx.aggregate("primary").read_text(encoding="utf-8")
    main = _read_table(report, MAIN_HEADER, 4)
    s16 = _read_table(report, S16_HEADER, 3)
    sources = (
        ("主分析", [(label, point, ci, "患者聚类三明治", "可估计") for label, point, ci, _ in main]),
        ("次要结局", secondary),
        ("安全性结局", safety),
        ("亚组", subgroups),
        ("敏感性分析 S1–S15", sensitivity),
        ("敏感性分析 S16", [(label, point, ci, "惩罚估计，患者级百分位 bootstrap", "可估计") for label, point, ci in s16]),
    )
    lines = [
        "| 分析类别 | 指标 | 点估计或检验值 | 95% CI | 方法 | 状态 |",
        "|---|---|---:|---:|---|---|",
    ]
    for category, rows in sources:
        if not rows or any(len(row) != 5 for row in rows):
            raise StepError("D29 汇总缺少已要求的阶段结果。")
        lines.extend("| " + " | ".join((category, *row)) + " |" for row in rows)
    return lines

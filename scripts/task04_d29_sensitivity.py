"""Locked S1–S15 definitions and D29 design diagnostics."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import norm, t

from task03_common import StepError, sql_identifier
from task03_d15 import CORE_BASELINE, CORE_NUMERIC, CORE_TIME_VARYING, baseline_groups, pool_categories, support_variables
from task03_firth import FirthModelError
from task04_d29_models import BinaryEstimate, binary_result_rows, event_cells, fit_binary, result_table
from task04_s16 import _b_weights as penalized_b_weights
from task04_s16 import _clipped_b_weights, _cloglog_predictor
from task04_weights import EXTRA_FIELDS, ROLE, WeightModelFailure, design


HOUR_MICROS = 3_600_000_000
D29_WEIGHT_FALLBACK = {"separation", "nonconvergence", "nonfinite_weights"}
LABELS = {
    "S1": "策略 A 对 B-48",
    "S2": "ICU 转出时删失并加权",
    "S3": "未知评估节点计入 A 组允许延迟理由",
    "S4": "严格 RASS 规则",
    "S5": "未知出院去向全部计为不良",
    "S6": "未知出院去向全部计为非不良",
    "S7": "排除仅接受溶栓或取栓后监测者",
    "S8": "排除院外转入者",
    "S9": "仅真正 ICU",
    "S10": "JH-HLM ≥3 视为离床",
    "S11": "JH-HLM ≥5 视为离床",
    "S12": "将离床时间移至前一次 JH-HLM 记录",
    "S13a": "组内权重不截断",
    "S13b": "组内权重第 5–95 百分位截断",
    "S14": "20 套链式方程插补与 Rubin 合并",
    "S15": "有入院 NIHSS 的缺血性卒中患者加调 NIHSS",
}
PENDING_RULES = {
    "S2": "ICU 转出删失权重模型及其与策略删失权重的关系待确认",
    "S4": "严格 RASS 时间零和人群重建规则待确认",
    "S10": "改变离床阈值后的人群范围待确认",
    "S11": "改变离床阈值后的人群范围待确认",
    "S12": "前次活动记录缺失或不晚于时间零时的口径待确认",
    "S14": "插补模型及全套插补数据的设计门槛规则待确认",
}


@dataclass(frozen=True)
class SensitivityResult:
    key: str
    description: str
    design_status: str
    weight_method: str
    counts: tuple[int, int, int, int] | None
    ess_ratios: tuple[float, float] | None = None
    max_abs_smd: float | None = None
    estimate: BinaryEstimate | None = None
    unavailable: str = ""
    retained_counts: tuple[int, int] | None = None
    population_counts: tuple[int, int, int] | None = None
    details: tuple[str, ...] = ()


def compare_design(baseline, weights, ctx, *, nihss=False):
    """Calculate the gate in each arm's uncensored sample."""
    ratios = tuple(design.ess(weights[arm]) / len(weights[arm]) for arm in ("A", "B"))
    numeric, category = design.restricted_baseline_spec()
    if nihss:
        numeric += ("nihss",)
    smd = design.balance(baseline, ROLE, weights["A"], weights["B"], baseline_spec=(numeric, category))
    values = [value for _, value, available in smd if available]
    if not values or np.isnan(values).any():
        return False, ratios, None
    maximum = max(values)
    passed = min(ratios) >= ctx.d29["minimum_ess_ratio"] and maximum <= ctx.d29["maximum_abs_smd"]
    return passed, ratios, maximum


def _a_weights_nihss(baseline, risk, block, settings, supplement):
    """Extend only the locked A model's numerical predictors with admission NIHSS."""
    categories = baseline_groups(baseline, supplement)
    first, retained, observations, event = design.strategy_a_risk(baseline, risk, block)
    unpooled, unexpected = support_variables(categories, observations, supplement)
    if unexpected:
        raise StepError("S15 的 A 组第二段风险集含未经确认的临床状态。")
    frame = pool_categories(unpooled, supplement, settings["admission_to_t0_hours_categories"])
    additions = ("limb_strength_min", *design.ICH_INTERACTIONS, *design.D19_PROXIES)
    for field in (*additions, "nihss"):
        frame[field] = frame["stay_id"].map(baseline[field])
    categorical = (*tuple(name for name in CORE_BASELINE if name != "limb_strength_group"),
                   *CORE_TIME_VARYING, *additions)
    return design.firth_a_weights(first, retained, frame, event, (*CORE_NUMERIC, "nihss"), categorical,
                                  settings, supplement["firth"], interactions=design.ICH_INTERACTIONS)[1]


def _b_weights_nihss(baseline, risk, settings, retained, options):
    """Use the S16 penalty and log-domain weights with the S15 NIHSS predictor."""
    main, block = settings["main_hours"], settings["block_hours"]
    observations = risk.loc[risk["micros_after_t0"].lt(main * HOUR_MICROS)].copy()
    observations["block"] = observations["micros_after_t0"] // (block * HOUR_MICROS)
    exposure = (observations["interval_end"] - observations["node_time"]).dt.total_seconds().to_numpy() / (block * 3600)
    if observations.empty or not np.all((exposure > 0) & (exposure <= 1)):
        raise StepError("S15 的 B 组风险时段长度无效。")
    offset = np.log(exposure)
    event = observations["starts_oob"].to_numpy(dtype=bool)
    numeric, categorical = design.restricted_baseline_spec()
    denominator = design.risk_matrix(baseline, observations, ROLE, settings, True, time_terms=("block",),
                                     baseline_spec=((*numeric, "nihss"), categorical),
                                     interactions=design.ICH_INTERACTIONS)
    time_columns = pd.get_dummies(observations["block"], drop_first=True, dtype=float).to_numpy()
    numerator = np.column_stack((np.ones(len(observations)), time_columns))
    denominator_eta = _cloglog_predictor(denominator, event, offset, "b_denominator", options)
    numerator_eta = _cloglog_predictor(numerator, event, offset, "b_numerator", options)
    keep = observations["stay_id"].isin(retained).to_numpy()
    if event[keep].any():
        raise StepError("S15 的 B 组未删失克隆出现了违反策略的离床事件。")
    den, num = denominator_eta[keep], numerator_eta[keep]
    difference = den - num
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        magnitude = np.exp(np.maximum(den, num) + np.log(-np.expm1(-np.abs(difference))))
    log_ratio = np.copysign(magnitude, difference)
    if not np.isfinite(log_ratio).all():
        raise WeightModelFailure("S15 的 B 组时段对数权重无法表示。", stage="b_denominator",
                                 failure_type="invalid_weight")
    paths = pd.Series(log_ratio, index=observations.loc[keep, "stay_id"].to_numpy())
    if not retained.isin(paths.index).all():
        raise StepError("S15 的 B 组未删失克隆缺少风险时段。")
    return _clipped_b_weights(paths.groupby(level=0).sum().reindex(retained), settings["weight_quantiles"])


def fit_weights_sensitivity(baseline, risk, settings, supplement, *, penalized_options=None, nihss=False):
    """Re-estimate A and B weights under the pre-specified sensitivity design."""
    block, delay = settings["block_hours"], settings["main_hours"]
    censor_a, censor_b = design.clone_flags(baseline, delay)
    retained_a, retained_b = (baseline.index[censor.isna()] for censor in (censor_a, censor_b))
    if not len(retained_a) or not len(retained_b):
        raise WeightModelFailure("敏感性分析缺少未删失克隆。", stage="b_denominator",
                                 failure_type="degenerate_response")
    stage = "a_firth"
    try:
        if nihss:
            weight_a = _a_weights_nihss(baseline, risk, block, settings, supplement)
        else:
            weight_a = design.restricted_a_weights(baseline, risk, block, settings, supplement)[1]
        stage = "b_denominator"
        if penalized_options is None:
            numeric, categorical = design.restricted_baseline_spec()
            if nihss:
                numeric += ("nihss",)
            hazards, _ = design.pooled_hazards(baseline, risk, ROLE, delay, block, settings, True,
                                              baseline_spec=(numeric, categorical),
                                              interactions=design.ICH_INTERACTIONS)
            weight_b = design.strategy_b_weights(hazards, censor_b, settings)[1]
        elif nihss:
            weight_b = _b_weights_nihss(baseline, risk, settings, retained_b, penalized_options)
        else:
            weight_b = penalized_b_weights(baseline, risk, settings, retained_b, penalized_options)
    except (design.ModelFailure, FirthModelError) as error:
        if error.failure_type in {"invalid_input", "unexpected_node_state"}:
            raise StepError(str(error)) from None
        raise WeightModelFailure(str(error), stage=stage, failure_type=error.failure_type) from None
    if not weight_a.index.equals(retained_a) or not weight_b.index.equals(retained_b):
        raise StepError("敏感性分析的最终权重与策略保留克隆不一致。")
    return {"A": weight_a, "B": weight_b}


def load_design_variant(ctx, *, delay, unknown_allowed=False):
    """Rebuild strategy-window risk sets using the same validated D25 inputs."""
    task = ctx.config["task_03"]
    restricted = task["design_restricted"]
    if unknown_allowed:
        settings = task["design"]
        task = task | {"design": settings | {
            "allowed_reason_node_statuses": settings["allowed_reason_node_statuses_sensitivity"],
        }}
    bindings = SimpleNamespace(config=ctx.config, task=task, derived=ctx.derived, bind_parquet=ctx.bind_parquet)
    settings = design.confirmed_settings(bindings)
    grace, block, delays = design.horizons(bindings)
    if delay not in delays:
        raise StepError("敏感性分析的策略观察窗未通过既定配置校验。")
    sources = {"analysis_population": task["design_final"]["population_key"],
               "baseline_covariates": restricted["baseline_key"], "tv_covariates": restricted["tv_key"],
               "grid": restricted["grid_key"], "exposure": restricted["exposure_key"]}
    with ctx.connect() as db:
        design.setup_design(bindings, db, grace, delay, block, d15=True, sources=sources, roles=(ROLE,))
        baseline, risk = design.role_data(db, ROLE, settings, supplemental_fields=EXTRA_FIELDS,
                                          baseline_spec=design.restricted_baseline_spec())
    design.restricted_covariates(baseline, ROLE, restricted["minimum_motor"])
    return baseline, risk, settings | {"main_hours": delay, "block_hours": block}


def load_nihss(ctx, baseline):
    """Link already extracted admission NIHSS for the locked baseline, without accessing notes."""
    key = ctx.config["task_03"]["design_restricted"]["baseline_key"]
    with ctx.connect() as db:
        ctx.bind_parquet(db, "s15_baseline", ctx.derived(key))
        db.register("s15_requested", baseline[["t0"]].reset_index())
        values = db.execute("""
            SELECT r.stay_id, b.nihss FROM s15_requested r JOIN s15_baseline b
            ON r.stay_id = b.stay_id AND r.t0 = b.t0 ORDER BY r.stay_id
        """).fetchdf().set_index("stay_id", verify_integrity=True)
    if len(values) != len(baseline) or not values.index.isin(baseline.index).all():
        raise StepError("S15 的基线 NIHSS 与锁定人群键无法一一核对。")
    return values.reindex(baseline.index)["nihss"]


def _subset(baseline, risk, outcome, keep):
    selected = baseline.loc[keep].copy()
    return selected, risk.loc[risk["stay_id"].isin(selected.index)].copy(), outcome.reindex(selected.index)


def _restriction(baseline, key):
    if key == "S7":
        therapy_columns = ("thrombolysis_in_hospital", "thrombolysis_outside", "thrombectomy")
        support_columns = ("prior_invasive_ventilation", "prior_vasopressor", "prior_evd")
        therapy, support = (baseline[list(names)].astype("boolean") for names in (therapy_columns, support_columns))
        therapy_present = therapy.eq(True).fillna(False).any(axis=1)
        support_absent = support.eq(False).fillna(False).all(axis=1)
        return ~(therapy_present & support_absent)
    if key == "S8":
        return ~baseline["outside_hospital_transfer"].eq(True).fillna(False)
    return baseline["careunit_group"].eq("true_icu").fillna(False)


def run_predefined(ctx, key, baseline, risk, outcome, weights, settings, supplement, fit_binary):
    """Evaluate a sensitivity analysis whose population and model are already specified."""
    if key in PENDING_RULES:
        raise StepError(f"{key} 的分析口径待确认。")
    label = LABELS[key]
    covariates = None
    fixed = None
    nihss = key == "S15"
    if key == "S1":
        task = ctx.config["task_03"]
        adjustment = task["design_restricted"]["outcome_adjustment"]
        delay = task["design_final"]["sensitivity_comparison_hours"]
        baseline, risk, settings = load_design_variant(ctx, delay=delay)
        if not outcome.index.equals(baseline.index) or delay != adjustment["sensitivity_comparison_hours"]:
            raise StepError("S1 的 D25 结局范围或既定调整集对应的时间窗不一致。")
        covariates = tuple(adjustment["sensitivity_covariates"])
    elif key == "S3":
        baseline, risk, settings = load_design_variant(ctx, delay=settings["main_hours"], unknown_allowed=True)
        if not outcome.index.equals(baseline.index):
            raise StepError("S3 的 D25 结局范围与原主分析不一致。")
    elif key in ("S5", "S6"):
        fixed, outcome = weights, outcome.fillna(int(key == "S5"))
    elif key in ("S7", "S8", "S9"):
        baseline, risk, outcome = _subset(baseline, risk, outcome, _restriction(baseline, key))
    elif key in ("S13a", "S13b"):
        quantiles = [0, 1] if key == "S13a" else [value / 100 for value in ctx.d29["sensitivity"]["s13_percentiles"]]
        settings = settings | {"weight_quantiles": quantiles}
    elif nihss:
        baseline = baseline.assign(nihss=load_nihss(ctx, baseline))
        nihss_rule = ctx.config["task_03"]["nihss_adjustment_d20"]
        keep = baseline["stroke_type"].eq(nihss_rule["sensitivity_stroke_type"]) & baseline["nihss"].notna()
        baseline, risk, outcome = _subset(baseline, risk, outcome, keep)
        covariates = tuple(ctx.config["task_03"]["design_restricted"]["outcome_adjustment"]["covariates"]) + ("nihss",)
    return evaluate(ctx, fit_binary, key, label, baseline, risk, outcome, settings, supplement,
                    fixed=fixed, covariates=covariates, nihss=nihss)


def event_counts(outcome, kept):
    counts = []
    for arm in ("A", "B"):
        selected = outcome.reindex(kept[arm]).dropna()
        counts.extend((int(selected.eq(1).sum()), len(selected)))
    return tuple(counts)


def evaluate(ctx, fit_binary, key, label, baseline, risk, outcome, settings, supplement, *, fixed=None,
             covariates=None, nihss=False):
    """Apply the D29 fallback and design gate before fitting a sensitivity endpoint."""
    if (not baseline.index.is_unique or not outcome.index.equals(baseline.index)
            or not outcome.dropna().isin((0, 1)).all()):
        raise StepError("敏感性分析的结局与患者索引不一致。")
    if fixed is None:
        censor = design.clone_flags(baseline, settings["main_hours"])
        kept = {arm: baseline.index[removed.isna()] for arm, removed in zip(("A", "B"), censor, strict=True)}
    else:
        kept = {arm: fixed[arm].index for arm in ("A", "B")}
    counts = event_counts(outcome, kept)
    retained_counts = tuple(len(kept[arm]) for arm in ("A", "B"))
    if min(counts[0], counts[2]) < ctx.d29["minimum_events"]:
        return SensitivityResult(key, label, "未评估（事件数不足）" if fixed is None else "不适用",
                                 "未拟合" if fixed is None else "沿用主分析", counts,
                                 unavailable="事件数不足，仅描述", retained_counts=retained_counts)
    if fixed is not None:
        estimate = fit_binary(ctx, baseline, fixed, outcome, covariates=covariates)
        return SensitivityResult(key, label, "不适用（权重不重估）", "沿用主分析", counts,
                                 estimate=estimate, retained_counts=retained_counts)

    method = "A 组 Firth／B 组原模型"
    try:
        weights = fit_weights_sensitivity(baseline, risk, settings, supplement, nihss=nihss)
    except WeightModelFailure as error:
        if error.reason not in D29_WEIGHT_FALLBACK and error.failure_type != "non_finite_estimate":
            return SensitivityResult(key, label, "未评估（权重拟合失败）", method, counts,
                                     unavailable="不可估计（原权重拟合失败）", retained_counts=retained_counts)
        method = "S16 惩罚权重"
        try:
            weights = fit_weights_sensitivity(baseline, risk, settings, supplement, nihss=nihss,
                penalized_options=ctx.config["task_04"]["d28"]["penalized_options"])
        except WeightModelFailure:
            return SensitivityResult(key, label, "未评估（权重拟合失败）", method, counts,
                                     unavailable="不可估计（惩罚权重拟合失败）", retained_counts=retained_counts)
    passed, ratios, max_smd = compare_design(baseline, weights, ctx, nihss=nihss)
    if not passed:
        return SensitivityResult(key, label, "未通过", method, counts, ratios, max_smd,
                                 unavailable="不可估计（未通过设计门槛），仅描述", retained_counts=retained_counts)
    estimate = fit_binary(ctx, baseline, weights, outcome, covariates=covariates)
    return SensitivityResult(key, label, "通过", method, counts, ratios, max_smd, estimate,
                             retained_counts=retained_counts)


def pending_sensitivity_keys(approved_variants=None):
    """Identify branches that still need a confirmed analysis implementation."""
    approved_variants = {} if approved_variants is None else approved_variants
    if (not isinstance(approved_variants, dict) or set(approved_variants).difference(PENDING_RULES)
            or not all(callable(builder) for builder in approved_variants.values())):
        raise StepError("敏感性分析的确认分支配置无效。")
    return tuple(key for key in PENDING_RULES if key not in approved_variants)


def run_sensitivities(ctx, baseline, risk, outcome, weights, settings, supplement, *, approved_variants=None):
    """Run S1–S15 in order and return a partial report at the first undefined branch.

    Each approved branch accepts the same design inputs and fitter as run_predefined,
    without the key argument, and returns its corresponding SensitivityResult.
    """
    pending = set(pending_sensitivity_keys(approved_variants))
    results = []
    inputs = (baseline, risk, outcome, weights, settings, supplement, fit_binary)
    for key in LABELS:
        if key in pending:
            lines, rows = render_sensitivities(ctx, results)
            return lines, rows, key
        ctx.log_progress(f"开始 {key} 敏感性分析。")
        if key in PENDING_RULES:
            result = approved_variants[key](ctx, *inputs)
        else:
            result = run_predefined(ctx, key, *inputs)
        if not isinstance(result, SensitivityResult) or result.key != key:
            raise StepError(f"{key} 敏感性分析结果与方案编号不一致。")
        results.append(result)
    lines, rows = render_sensitivities(ctx, results)
    return lines, rows, None


def _result_event_cells(ctx, result, paired):
    if result.counts is None:
        return "—", "—"
    cells = event_cells(ctx, result.counts, retained_counts=result.retained_counts)
    if result.key != "S5" or paired is None or paired.counts is None:
        return cells
    minimum = ctx.config["privacy"]["min_cell"]
    # S5 and S6 differ only in how unknown dispositions are assigned. Protect
    # low unknown counts that could otherwise be recovered by subtraction.
    output = []
    for cell, i in zip(cells, (0, 2), strict=True):
        events, known = result.counts[i:i + 2]
        paired_events, paired_known = paired.counts[i:i + 2]
        if (events >= minimum and known == paired_known and abs(events - paired_events) < minimum
                and cell[0].isdigit()):
            cell = f"— / {cell.split(' / ', 1)[1]}（互补遮盖）"
        output.append(cell)
    return tuple(output)


def render_sensitivities(ctx, results=()):
    """Build the S1–S15 report and reusable summary rows without running fits."""
    completed = {}
    for result in results:
        if not isinstance(result, SensitivityResult) or result.key not in LABELS or result.key in completed:
            raise StepError("敏感性分析报告包含无效或重复的方案编号。")
        completed[result.key] = result
    lines = [
        "| 分析 | A 组事件 / 已知结局 | B 组事件 / 已知结局 | 设计门槛 | A 组 Kish ESS 比例 | "
        "B 组 Kish ESS 比例 | 最大绝对 SMD | 权重模型 | 结局模型 | 状态 |",
        "|---|---:|---:|---|---:|---:|---:|---|---|---|",
    ]
    summary_rows = []
    for key, description in LABELS.items():
        record = completed.get(key)
        label = f"{key} · {description}"
        if record is None:
            status = PENDING_RULES.get(key, "尚未运行")
            record = SensitivityResult(key, description, "未评估", "—", None, unavailable=status)
        a, b = _result_event_cells(ctx, record, completed.get("S6"))
        ratios = ("—", "—") if record.ess_ratios is None else tuple(f"{value:.2%}" for value in record.ess_ratios)
        maximum = "—" if record.max_abs_smd is None else f"{record.max_abs_smd:.3f}"
        estimate = record.estimate
        outcome_method = "—" if estimate is None else estimate.method
        status = record.unavailable if estimate is None else estimate.status
        row = (label, a, b, record.design_status, *ratios, maximum, record.weight_method, outcome_method, status)
        lines.append("| " + " | ".join(row) + " |")
        if estimate is None:
            summary_rows.append((label, "—", "—", record.weight_method, status))
        else:
            for name, point, interval, method, estimate_status in binary_result_rows(label, estimate):
                summary_rows.append((name, point, interval, f"权重 {record.weight_method}，结局 {method}", estimate_status))
    population = [(record.key, record.population_counts) for record in completed.values()
                  if record.population_counts is not None]
    if population:
        lines += ["", "## 与主分析人群的重叠和差异", "",
                  "| 分析 | 重叠 | 新纳入 | 主分析有而本项无 |", "|---|---:|---:|---:|"]
        for key, (overlap, added, removed) in population:
            retained = "—" if removed < ctx.config["privacy"]["min_cell"] else ctx.mask(overlap)
            lines.append(f"| {key} | {retained} | {ctx.mask(added)} | {ctx.mask(removed)} |")
    for record in completed.values():
        if record.details:
            lines.extend(["", *record.details])
    if "S14" in completed:
        options = ctx.d29["sensitivity"]["s14"]
        lines.extend(["", f"S14 使用固定种子 {options['seed']}，每套 {options['sweeps']} 次链式遍历。"
                      f"预测均值匹配使用 {options['pmm_donors']} 个供者。二分类和无序分类的 logit 插补"
                      f"使用标准化系数上的弱正态先验（标准差 {options['logistic_prior_sd']:g}）和预测抽样。"])
    lines += ["", "事件计数来自各策略的未删失克隆。Kish ESS 比例以该策略的未删失克隆数为分母。"
              "重估权重时须满足双臂 ESS 比例及最大绝对 SMD 门槛。",
              "", "## 估计结果", "", *result_table(summary_rows)]
    return lines, summary_rows


def rubin_pool(points, variances, confidence_level):
    """Pool risks and risk difference on their natural scale, and risk ratio on log scale."""
    values, within = np.array(points, dtype=float, copy=True), np.asarray(variances, dtype=float)
    if (values.ndim != 2 or values.shape[1] != 4 or values.shape != within.shape or len(values) < 2
            or not np.isfinite(values).all() or not np.isfinite(within).all() or np.any(within < 0)
            or np.any(values[:, 3] <= 0) or not 0 < confidence_level < 1):
        raise StepError("S14 的插补估计或三明治方差不完整。")
    values[:, 3] = np.log(values[:, 3])
    m = len(values)
    mean = values.mean(axis=0)
    within_mean = within.mean(axis=0)
    between = values.var(axis=0, ddof=1)
    added = (1 + 1 / m) * between
    total = within_mean + added
    degrees = np.full(4, np.inf)
    variable = added > 0
    degrees[variable] = (m - 1) * (total[variable] / added[variable]) ** 2
    alpha = (1 - confidence_level) / 2
    critical = np.full(4, norm.isf(alpha))
    critical[variable] = t.isf(alpha, degrees[variable])
    margin = critical * np.sqrt(total)
    bounds = np.stack((mean - margin, mean + margin))
    mean[3], bounds[:, 3] = np.exp(mean[3]), np.exp(bounds[:, 3])
    return mean, bounds

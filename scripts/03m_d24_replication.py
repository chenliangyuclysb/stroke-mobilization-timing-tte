"""Run the single signed D24 overlap restriction and replication weight refit."""

from argparse import ArgumentParser
import csv
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from task03_common import StepError, run_step
from task03_firth import FirthModelError


design = import_module("03e_design_diagnostics")
ROLE = "replication"
MODEL = "d24_prespecified"
BALANCE_FIELDS = ("cam_icu_status", "dnr_dni_status")
EXTRA_FIELDS = ("prior_invasive_ventilation", "prior_vasopressor", "prior_evd", *BALANCE_FIELDS)
DIAGNOSTIC_KEYS = ("d24_positivity", "d24_ess", "d24_smd", "d24_weights")
EYE_CATEGORY = "gcs_eye_category"


def config_d24(ctx):
    overlap = ctx.task["design_replication_overlap"]
    if (
        overlap["support_rule"] != "early_min_to_non_early_max" or overlap["eye_source"] != "gcs_eye"
        or overlap["eye_scores"] != [3, 4] or overlap["eye_other"] != "not_applicable"
    ):
        raise StepError("D24 共同支持域或 GCS 睁眼分组配置与已确认决定不一致。")
    return overlap


def support_bounds(propensity, early):
    score, early = np.asarray(propensity, dtype=float), np.asarray(early, dtype=bool)
    if score.ndim != 1 or early.shape != score.shape or not np.isfinite(score).all() or not 0 < early.sum() < len(early):
        raise design.ModelFailure("D24 完整人群缺少可比较的两组倾向评分。")
    lower, upper = float(score[early].min()), float(score[~early].max())
    below, above = score < lower, score > upper
    return lower, upper, ~(below | above), below, above


def validate_full_overlap(ctx, quintiles, delays, model):
    previous = ctx.aggregate("restricted_positivity")
    if not previous.is_file():
        raise StepError("D24 缺少 D19 完整人群的倾向评分汇总参考。")
    with previous.open(newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row["era_role"] == ROLE and row["model"] == model]
    reference = {(row["delay_hours"], row["quintile"]): (row["early_oob"], row["without_recorded_early_oob"], row["both_present"])
                 for row in rows}
    actual = {(str(delay), str(group)): (ctx.mask(early), ctx.mask(other), "是" if min(early, other) > 0 else "否")
              for delay in delays for group, early, other in quintiles}
    if len(rows) != len(reference) or actual != reference:
        raise StepError("D24 完整人群倾向评分五分位与既有 D19 汇总不一致。")


def support_table(ctx, lower, upper, keep, below, above, early):
    minimum = ctx.config["privacy"]["min_cell"]
    lower_printed = f"{lower:.6f}" if np.count_nonzero(early) >= minimum else "已抑制"
    upper_printed = f"{upper:.6f}" if np.count_nonzero(~early) >= minimum else "已抑制"
    rows = [
        ("lower_early_min", lower_printed), ("upper_non_early_max", upper_printed),
        ("full_d18", ctx.mask(len(keep))), ("retained", ctx.mask(np.count_nonzero(keep))),
        ("excluded_any", ctx.mask(np.count_nonzero(~keep))),
        ("below_lower", ctx.mask(np.count_nonzero(below))), ("above_upper", ctx.mask(np.count_nonzero(above))),
        ("below_and_above", ctx.mask(np.count_nonzero(below & above))),
        ("retained_early_oob", ctx.mask(np.count_nonzero(keep & early))),
        ("retained_without_recorded_early_oob", ctx.mask(np.count_nonzero(keep & ~early))),
    ]
    ctx.write_csv(ctx.aggregate("d24_support"), ("measure", "value"), rows)


def baseline_table(ctx, baseline, specification, output_key):
    minimum = ctx.config["privacy"]["min_cell"]
    max_chars = ctx.config["privacy"]["max_value_chars"]
    numeric, categorical = specification
    output = [("total", "all", "all", ctx.mask(len(baseline)), "", "", "", "")]
    for name in numeric:
        values = design.numeric_covariate(baseline[name]).dropna().to_numpy()
        n = len(values)
        quantiles = tuple(f"{value:.3f}" for value in np.quantile(values, [0.25, 0.5, 0.75])) if n >= minimum else ("已抑制",) * 3
        output.append(("continuous", name, "observed", ctx.mask(n), ctx.mask(len(baseline) - n), *quantiles))
    for name in (*categorical, *BALANCE_FIELDS):
        counts = baseline[name].astype("string").fillna("missing").value_counts()
        rare = counts[counts < minimum]
        for label, count in counts[counts >= minimum].items():
            value = " ".join(str(label).split())[:max_chars]
            output.append(("categorical", name, value, ctx.mask(int(count)), "", "", "", ""))
        if len(rare):
            output.append(("categorical", name, f"其他(<{minimum})", ctx.mask(int(rare.sum())), "", "", "", ""))
    ctx.write_csv(ctx.aggregate(output_key), ("type", "covariate", "level", "n", "missing", "q1", "median", "q3"), output)


def eye_categories(baseline, settings):
    values = design.numeric_covariate(baseline[settings["eye_source"]])
    result = pd.Series(settings["eye_other"], index=baseline.index, dtype="string")
    for score in settings["eye_scores"]:
        result.loc[values.eq(score)] = str(score)
    return result


def adherence_counts(ctx, baseline, delays):
    counts = {}
    rows = []
    for delay in delays:
        censor = design.clone_flags(baseline, delay)
        counts[delay] = tuple(int(values.isna().sum()) for values in censor)
        rows.extend((ROLE, delay, arm, ctx.mask(n)) for arm, n in zip(("A", "B"), counts[delay]))
    ctx.write_csv(ctx.aggregate("d24_adherence"), ("era_role", "delay_hours", "arm", "retained"), rows)
    return counts


def decide_comparison(result, known_positivity_failure, gate):
    positive, effective, _ = result["checks"]
    violations = [name for name, value, _ in result["smd"] if value is not None and value > gate]
    complete = len(result["ess"]) == 2 and bool(result["smd"]) and all(value is not None for _, value, _ in result["smd"])
    if known_positivity_failure or positive is False or violations:
        return "descriptive_only", violations
    if not complete or positive is not True or effective is not True:
        return "unverified", violations
    return "eligible", violations


def flag_value(status):
    return {"descriptive_only": "false", "unverified": "", "eligible": "true"}[status]


def write_decision(ctx, overall, decisions, baseline_n, retained_n, counts, delays):
    rows = []
    for delay in delays:
        status, words = decisions.get(delay, (overall, ""))
        mask_a, mask_b = (ctx.mask(n) for n in counts[delay]) if delay in counts else ("", "")
        rows.append((delay, status, flag_value(status), mask_a, mask_b, words))
    rows.append(("overall", overall, flag_value(overall), "", "", ""))
    ctx.write_csv(ctx.aggregate("d24_decision"), ("comparison_delay_hours", "status", "replication_effect_estimation",
                  "adherent_a", "adherent_b", "criteria_or_reason", "full_d18", "trimmed"),
                  ((*row, ctx.mask(baseline_n), ctx.mask(retained_n) if retained_n is not None else "") for row in rows))


def replication_inputs(ctx, settings, specification, grace, block, delays):
    restricted = ctx.task["design_restricted"]
    sources = {
        "analysis_population": restricted["population_key"], "baseline_covariates": restricted["baseline_key"],
        "tv_covariates": restricted["tv_key"], "grid": restricted["grid_key"], "exposure": restricted["exposure_key"],
    }
    if restricted["b_model"] != "prespecified_spline":
        raise StepError("D24 需要沿用 D19 的预设样条模型。")
    with ctx.connect() as db:
        design.setup_design(ctx, db, grace, max(delays), block, d15=True, sources=sources, roles=(ROLE,))
        baseline, risk = design.role_data(db, ROLE, settings, baseline_spec=specification, supplemental_fields=EXTRA_FIELDS)
    design.restricted_covariates(baseline, ROLE, restricted["minimum_motor"])
    return baseline, risk


def original_support(ctx, baseline, settings, specification, delays):
    original = design.propensity_scores(baseline, ROLE, settings, True, baseline_spec=specification,
                                         interactions=design.ICH_INTERACTIONS)
    validate_full_overlap(ctx, original[2], delays, "d19_prespecified")
    return (*support_bounds(original[0], original[1]), original[1])


def retained_baseline_table(ctx, retained, specification, overlap):
    profile = retained.assign(**{EYE_CATEGORY: eye_categories(retained, overlap)})
    profile_spec = (specification[0], (*specification[1], EYE_CATEGORY))
    baseline_table(ctx, profile, profile_spec, "d24_retained_baseline")


def action(ctx):
    settings = design.confirmed_settings(ctx)
    overlap = config_d24(ctx)
    restricted = ctx.task["design_restricted"]
    supplement = ctx.task["design_supplement"]
    grace, block, delays = design.horizons(ctx)
    specification = design.restricted_baseline_spec()
    baseline, risk = replication_inputs(ctx, settings, specification, grace, block, delays)
    try:
        lower, upper, keep, below, above, early = original_support(ctx, baseline, settings, specification, delays)
    except (design.ModelFailure, StepError) as error:
        write_decision(ctx, "unverified", {}, len(baseline), None, {}, delays)
        raise StepError(f"D24 完整人群倾向评分无法验证。{error}") from None

    support_table(ctx, lower, upper, keep, below, above, early)
    baseline_table(ctx, baseline.loc[~keep], specification, "d24_exclusions")
    retained = baseline.loc[keep].copy()
    retained_baseline_table(ctx, retained, specification, overlap)
    risk = risk.loc[risk["stay_id"].isin(retained.index)].copy()
    counts = adherence_counts(ctx, retained, delays)
    observed_early = retained["first_oob_time"].le(retained["a_end"])
    known_positivity_failure = not observed_early.any() or observed_early.all()
    attempt = {"label": MODEL, "propensity": None, "metrics": {}, "errors": []}
    weight_spec = (specification[0], (*specification[1], EYE_CATEGORY))
    if not retained.empty:
        try:
            attempt["propensity"] = design.propensity_scores(retained, ROLE, settings, True, baseline_spec=specification,
                                                             interactions=design.ICH_INTERACTIONS)
        except design.ModelFailure as error:
            attempt["errors"].append(f"截断后倾向评分：{error}")
        retained[EYE_CATEGORY] = eye_categories(retained, overlap)
        a_weights = None
        try:
            a_weights = design.restricted_a_weights(retained, risk, block, settings, supplement,
                                                    additional_categorical=(EYE_CATEGORY,))
        except (design.ModelFailure, FirthModelError) as error:
            attempt["errors"].append(f"A 第二段保留模型：{error}")
        for delay in delays:
            result = design.metrics(retained, risk, attempt["propensity"], a_weights, ROLE, delay, block, settings, True,
                                    balance_fields=BALANCE_FIELDS, baseline_spec=weight_spec, interactions=design.ICH_INTERACTIONS)
            attempt["metrics"][delay] = result
            if result["error"]:
                attempt["errors"].append(f"B-{delay} 小时：{result['error']}")

    design.diagnostic_tables(ctx, {ROLE: [attempt]}, delays, grace, settings, restricted=restricted, keys=DIAGNOSTIC_KEYS)
    decisions = {}
    adjustments = []
    for delay in delays:
        result = attempt["metrics"].get(delay, {"checks": (None, None, None), "ess": [], "smd": []})
        status, violations = decide_comparison(result, known_positivity_failure, restricted["gate_max_smd"])
        positive, effective, _ = result["checks"]
        if known_positivity_failure:
            positive = False
        check = "、".join("无法评估" if value is None else "通过" if value else "未通过" for value in (positive, effective))
        decisions[delay] = (status, f"阳性和有效样本量依次为 {check}" + (f"。停止阈值超标字段 {', '.join(violations)}" if violations else ""))
        if len(result["ess"]) == 2:
            minimum = min(n for _, n, _ in result["ess"])
            adjustments.extend((delay, name, design.display_diagnostic(ctx, value, minimum))
                               for name, value, _ in result["smd"]
                               if value is not None and value > restricted["adjustment_smd"])
        if attempt["propensity"] is not None:
            graph = design.plot_overlap(ctx, ROLE, delay, attempt["propensity"], settings, output_key="d24_positivity")
            ctx.details.append(f"- 时间外重复 B-{delay} h 截断后的倾向评分重叠图。 [{Path(graph).name}]({graph})")
    ctx.write_csv(ctx.aggregate("d24_adjustment"), ("delay_hours", "variable", "abs_smd"), adjustments)
    statuses = {status for status, _ in decisions.values()}
    overall = "descriptive_only" if "descriptive_only" in statuses else "unverified" if "unverified" in statuses else "eligible"
    write_decision(ctx, overall, decisions, len(baseline), len(retained), counts, delays)

    ctx.details.extend([
        f"- D18 时间外重复共 {ctx.mask(len(baseline))} 人。共同支持域保留 {ctx.mask(len(retained))} 人，"
        f"排除 {ctx.mask(len(baseline) - len(retained))} 人。下限为完整人群早期离床者最低评分，"
        "上限为完整人群未见早期离床者最高评分，保留两端边界。",
        "- 截断界限使用完整 D19 人群原倾向评分模型，汇总五分位与原 D19 核验一致。"
        "截断后在保留人群只重拟合一次同规格倾向模型。",
        "- A 和 B 的权重模型新增基线 GCS 睁眼类别。3 和 4 分各一类，其余及缺失值归入不适用。"
        "阳性模型继续使用 D19 原规格。",
        "- 设计检查只使用时间外重复人群。结局阶段调整候选按两个窗口分别列出。",
    ])
    ctx.details.extend(f"- {error}" for error in attempt["errors"])
    ctx.details.extend(f"- A 对 B-{delay} h {word[1]}。" for delay, word in decisions.items())
    if overall == "descriptive_only":
        ctx.details.append("- D24 触发描述性报告条件。时间外重复的效应估计标记为 false。")
    elif overall == "unverified":
        ctx.details.append("- D24 的部分评价无法验证。当前结果未确认时间外重复可进行效应估计。")
        raise StepError("D24 权重或设计诊断未得到完整验证。")
    else:
        ctx.details.append("- 时间外重复的两项比较通过 D24 设计检查。")


def describe_retained(ctx):
    """Use the verified original support boundary only, without estimating weights."""
    settings = design.confirmed_settings(ctx)
    overlap = config_d24(ctx)
    grace, block, delays = design.horizons(ctx)
    specification = design.restricted_baseline_spec()
    baseline, _ = replication_inputs(ctx, settings, specification, grace, block, delays)
    try:
        lower, upper, keep, _, _, _ = original_support(ctx, baseline, settings, specification, delays)
    except design.ModelFailure as error:
        raise StepError(f"D24 保留人群描述无法复核。{error}") from None
    path = ctx.aggregate("d24_support")
    if not path.is_file():
        raise StepError("缺少 D24 已发布的共同支持域。")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        support = {row["measure"]: row["value"] for row in csv.DictReader(handle)}
    expected = {"lower_early_min": f"{lower:.6f}", "upper_non_early_max": f"{upper:.6f}",
                "full_d18": ctx.mask(len(baseline)), "retained": ctx.mask(np.count_nonzero(keep))}
    if any(support.get(key) != value for key, value in expected.items()):
        raise StepError("D24 保留人群与已发布支持域不一致。")
    retained_baseline_table(ctx, baseline.loc[keep], specification, overlap)
    return ["按已核验的原共同支持域汇总保留人群的基线特征。"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--retained-baseline", action="store_true")
    if parser.parse_args().retained_baseline:
        raise SystemExit(run_step(Path(__file__).name, "D24 保留人群基线描述", describe_retained))
    raise SystemExit(run_step(Path(__file__).name, "D24 时间外重复共同支持域诊断", action, summary_key="d24_design"))

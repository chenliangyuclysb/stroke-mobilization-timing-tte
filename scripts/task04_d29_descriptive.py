"""Aggregate D29 observed activity, descriptive figures, and manuscript flow."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from task03_common import StepError
from task04_weights import EXTRA_FIELDS, ROLE, design


LOW_FREQUENCY = "低频遮盖"
MISSING = "未记录"
STROKE_LABELS = {"ischemic": "Ischemic stroke", "ich": "Intracerebral hemorrhage"}
CARE_LABELS = {
    "true_icu": "ICU", "neuro_intermediate": "Neuro intermediate", "neuro_stepdown": "Neuro stepdown",
}
FLOW_D18 = {
    "index_t0": "有时间零点的索引患者",
    "withdraw_premorbid_text_exclusion": "撤销病前功能文本排除",
    "in_hospital_stroke_keyword": "按一期关键词排除疑似院内卒中（临时）",
    "drainage_excluded": "按 D7 排除脑室引流或腰大池引流在位者",
    "d18_no_invasive_gcs_motor": "限于无有创通气且达到 D18 运动分阈值者",
}
FLOW_D25 = {
    "d18_reference_primary": "D18 阶段主分析参照人群",
    "reviewed_yes": "核查确认为院内发病",
    "reviewed_no": "核查判定为非院内发病",
    "reviewed_uncertain": "核查判定不确定",
    "unreviewed_keyword_positive": "未核查且命中院内发病关键词",
    "unreviewed_keyword_negative": "未核查且未命中院内发病关键词",
    "main": "D25 定稿主分析人群",
    "sensitivity_exclude_uncertain": "排除核查不确定者的敏感性人群",
}
ROLE_LABELS = {"primary": "主分析年代", "replication": "时间外重复年代", "sensitivity": "早期敏感性年代"}


def _cell(value):
    return str(value).replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def _table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *("| " + " | ".join(map(_cell, row)) + " |" for row in rows)]


def _aggregate_rows(ctx, key, task="task_03"):
    path = ctx._file("out_aggregate", ctx.config[task]["files"][key])
    if not path.is_file():
        raise StepError("D29 描述或流程所需的已核验汇总文件缺失。")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _release_partition(ctx, counts):
    """A second hidden count prevents deduction from the displayed total."""
    threshold = ctx.config["privacy"]["min_cell"]
    values = list(map(int, counts))
    hidden = [i for i, count in enumerate(values) if count < threshold]
    if len(hidden) == 1 and len(values) >= 2:
        candidates = (i for i, count in enumerate(values) if count >= threshold)
        hidden.append(min(candidates, key=values.__getitem__))
    total = sum(values)
    return [(ctx.mask(count) if count < threshold else LOW_FREQUENCY, None) if i in hidden
            else (str(count), count / total) for i, count in enumerate(values)]


def _frequency(cell):
    count, proportion = cell
    return count if proportion is None else f"{count}（{proportion:.1%}）"


def _descriptive_numeric(ctx, values):
    n = len(values)
    known = design.numeric_covariate(values).dropna()
    minimum = ctx.config["privacy"]["min_cell"]
    (observed, _), (missing, _) = _release_partition(ctx, (len(known), n - len(known)))
    if len(known) < minimum:
        return f"{LOW_FREQUENCY}（缺失 {missing}）"
    first, median, last = np.quantile(known.to_numpy(), [0.25, 0.5, 0.75])
    return f"{median:.2f} [{first:.2f}, {last:.2f}]（可用 {observed}，缺失 {missing}）"


def _baseline_table(ctx, baseline, weights):
    numeric, categorical = design.restricted_baseline_spec()
    numeric = (*numeric, "limb_strength_min")
    categorical = tuple(name for name in (*categorical, *EXTRA_FIELDS) if name != "limb_strength_min")
    early = baseline["first_oob_time"].le(baseline["a_end"]).fillna(False)
    groups = (baseline.loc[early], baseline.loc[~early])
    window = ctx.config["strategies"]["grace_hours_A"]
    balance_fields = tuple(dict.fromkeys((*categorical, "limb_strength_min")))
    balance = dict((name, value) for name, value, _ in design.balance(
        baseline, ROLE, weights["A"], weights["B"],
        baseline_spec=(tuple(name for name in numeric if name != "limb_strength_min"), balance_fields),
    ))
    smaller = min(map(len, weights.values()))
    threshold = ctx.config["privacy"]["min_cell"]

    def smd_text(name, hidden_count):
        if hidden_count or smaller < threshold:
            return LOW_FREQUENCY
        value = balance[name]
        return "无法评估" if value is None else f"{value:.3f}" if np.isfinite(value) else "∞"

    counts = tuple(len(group) for group in groups)
    totals = _release_partition(ctx, counts)
    rows = [("患者数", *(cell[0] for cell in totals), "")]
    for name in numeric:
        numbers = tuple(_descriptive_numeric(ctx, group[name]) for group in groups)
        rows.append((name, *numbers, smd_text(name, min(counts) < threshold)))
    for name in categorical:
        by_group = [group[name].astype("string").fillna(MISSING).value_counts() for group in groups]
        levels = sorted(set().union(*(counts.index for counts in by_group)))
        max_chars = ctx.config["privacy"]["max_value_chars"]
        pooled = [level for level in levels if sum(count.get(level, 0) for count in by_group) < threshold]
        visible = [level for level in levels if level not in pooled]
        values = [[int(count.get(level, 0)) for level in visible] for count in by_group]
        labels = [" ".join(str(level).split())[:max_chars] for level in visible]
        if pooled:
            labels.append(f"其他(<{threshold})")
            for counts_by_level, count in zip(values, by_group, strict=True):
                counts_by_level.append(sum(int(count.get(level, 0)) for level in pooled))
        if not labels:
            continue
        cells = [_release_partition(ctx, row) for row in values]
        hidden_count = any(0 < count < threshold for row in values for count in row)
        rows.append((name, "", "", smd_text(name, hidden_count)))
        for label, left, right in zip(labels, *cells, strict=True):
            rows.append((f"↳ {label}", _frequency(left), _frequency(right), ""))
    return _table(("基线特征", f"{window} h 内记录离床，未加权", f"{window} h 内未记录离床，未加权",
                   "A/B 克隆加权绝对 SMD"), rows)


def _observed_activity(ctx, baseline):
    definition = ctx.config["exposure"]
    itemids = tuple(definition["jhhlm_itemids"])
    low, high = definition["jhhlm_valid_range"]
    late_hours = ctx.config["task_02"]["exposure_timing"]["late_hours"]
    if (not itemids or any(type(item) is not int or item <= 0 for item in itemids)
            or definition["mobility_goal_itemid"] in itemids
            or type(late_hours) is not int or late_hours < 1 or type(low) is not int or type(high) is not int or low >= high):
        raise StepError("D29 JH-HLM 观察窗口或有效等级配置无效。")
    joined_ids = ", ".join(map(str, itemids))
    with ctx.connect() as db:
        ctx.bind_parquet(db, "d29_exposure", ctx.derived(ctx.config["task_03"]["design_restricted"]["exposure_key"]))
        ctx.bind_parquet(db, "d29_activity_chart", ctx.derived("chart_items"))
        db.register("d29_keys", baseline[["t0"]].reset_index())
        activity = db.execute(f"""
            WITH population AS (
                SELECT k.stay_id, e.t0, e.first_oob_time, e.observation_end, e.icu_outtime, e.deathtime
                FROM d29_keys k JOIN d29_exposure e USING (stay_id, t0)
            ), recorded AS (
                SELECT p.stay_id, TRY_CAST(REGEXP_EXTRACT(TRIM(c.value), '^([0-9]+)', 1) AS INTEGER) AS level
                FROM population p JOIN d29_activity_chart c USING (stay_id)
                WHERE c.itemid IN ({joined_ids}) AND p.t0 < c.charttime
                  AND c.charttime <= p.t0 + INTERVAL {late_hours} HOUR
                  AND (c.charttime < p.observation_end OR
                       (c.charttime = p.observation_end AND p.observation_end = p.icu_outtime))
            ), highest AS (
                SELECT stay_id, MAX(level) AS highest_level
                FROM recorded WHERE level BETWEEN {low} AND {high} GROUP BY stay_id
            )
            SELECT p.*, h.highest_level
            FROM population p LEFT JOIN highest h USING (stay_id) ORDER BY stay_id
        """).fetchdf().set_index("stay_id")
    if not activity.index.is_unique or not activity.index.equals(baseline.index):
        raise StepError("D29 的活动来源与主分析患者索引未能一一对应。")
    observed = activity["first_oob_time"].notna()
    if (not activity["first_oob_time"].equals(baseline["first_oob_time"])
            or activity["observation_end"].isna().any()
            or activity["observation_end"].lt(activity["t0"]).any()
            or (observed & (activity["first_oob_time"].le(activity["t0"])
                            | activity["first_oob_time"].gt(activity["observation_end"]))).any()):
        raise StepError("D29 首次离床或观察结束时间与锁定口径不一致。")
    stop = activity["first_oob_time"].where(observed, activity["observation_end"])
    cause = np.select([observed, activity["observation_end"].eq(activity["deathtime"]),
                        activity["observation_end"].eq(activity["icu_outtime"])],
                      ["oob", "death", "icu_exit"], default="censored")
    durations = (stop - activity["t0"]).dt.total_seconds() / 3600
    return activity.assign(duration=durations, cause=cause)


def _cumulative_incidence(duration, cause, grid):
    """Evaluate Aalen–Johansen at the disclosure-safe reporting grid."""
    times = np.asarray(duration, dtype=float)
    causes = np.asarray(cause)
    if (not len(times) or len(times) != len(causes) or not np.isfinite(times).all() or np.any(times < 0)
            or not np.isin(causes, ["oob", "death", "icu_exit", "censored"]).all()):
        raise StepError("D29 累积发生率的随访时长或事件类型无效。")
    order = np.argsort(times, kind="stable")
    times, causes = times[order], causes[order]
    unique, first, counts = np.unique(times, return_index=True, return_counts=True)
    at_risk = len(times) - first
    mobilized = np.add.reduceat((causes == "oob").astype(int), first)
    all_events = np.add.reduceat((causes != "censored").astype(int), first)
    survival_after = np.cumprod(1 - all_events / at_risk)
    survival_before = np.r_[1.0, survival_after[:-1]]
    cif = np.r_[0.0, np.cumsum(survival_before * mobilized / at_risk)]
    accumulated = np.r_[0, np.cumsum(mobilized)]
    after_event = np.searchsorted(unique, grid, side="right")
    risk_before = len(times) - np.searchsorted(times, grid, side="left")
    if not np.isclose(counts.sum(), len(times)) or np.any(cif < 0) or np.any(cif > 1 + 1e-12):
        raise StepError("D29 的累积发生率核验失败。")
    return risk_before, accumulated[after_event], cif[after_event]


def _figure_path(ctx, key):
    dir_name = ctx.config["task_03"]["design"]["figures_directory"]
    filename = ctx.config["task_04"]["d29"]["files"][key]
    path = ctx._file("out_aggregate", str(Path(dir_name) / filename))
    if path.parent != ctx._file("out_aggregate", dir_name):
        raise StepError("D29 图形路径超出已配置的 figures 目录。")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save_figure(ctx, figure, key):
    path = _figure_path(ctx, key)
    staging = path.with_suffix(f".partial{path.suffix}")
    try:
        figure.savefig(staging, dpi=300, facecolor="white")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path.relative_to(ctx.paths["out_aggregate"]).as_posix()


def _cif_figures(ctx, baseline, activity):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    settings = ctx.config["task_04"]["d29"].get("descriptive", {})
    step = settings.get("cif_grid_hours", ctx.config["time_grid"]["block_hours"])
    threshold = ctx.config["privacy"]["min_cell"]
    if type(step) is not int or step <= 0:
        raise StepError("D29 累积发生率汇总时间间隔配置无效。")
    final_visible = np.sort(activity["duration"].to_numpy())[-threshold] if len(activity) >= threshold else 0
    grid = np.arange(0, int(final_visible // step) * step + 1, step)
    care_units = tuple(CARE_LABELS)
    line_formats = (("#0072B2", "-", "o"), ("#D55E00", "--", "s"), ("#009E73", ":", "^"))
    all_rows = []
    strata = [(None, "All patients"), *STROKE_LABELS.items()]
    with plt.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}):
        figure, axes = plt.subplots(1, len(strata), figsize=(7.2, 3.1), sharex=True, sharey=True, layout="constrained")
        try:
            for panel, (ax, (stroke, title)) in enumerate(zip(axes, strata, strict=True)):
                ax.set_title(title, fontsize=9, loc="left", fontweight="bold")
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
                ax.set_ylim(0, 1)
                ax.grid(axis="y", alpha=0.2)
                for unit, (color, style, marker) in zip((None,) if stroke is None else care_units, line_formats):
                    member = (pd.Series(True, index=baseline.index) if stroke is None else
                              baseline["stroke_type"].eq(stroke) & baseline["careunit_group"].eq(unit))
                    subset = activity.loc[member.fillna(False)]
                    label = "All care units" if unit is None else CARE_LABELS[unit]
                    if len(subset) < threshold:
                        all_rows.append((title, label, "—", ctx.mask(len(subset)), LOW_FREQUENCY, LOW_FREQUENCY))
                        continue
                    risk, events, incidence = _cumulative_incidence(subset["duration"], subset["cause"], grid)
                    keep = np.zeros(len(grid), dtype=bool)
                    previously_shown = 0
                    for pos, (hour, n, event_count) in enumerate(zip(grid, risk, events, strict=True)):
                        if n < threshold:
                            break
                        if hour > 0 and event_count - previously_shown >= threshold:
                            keep[pos] = True
                            previously_shown = event_count
                    for hour, n, event_count, value, allowed in zip(grid, risk, events, incidence, keep, strict=True):
                        if not allowed:
                            continue
                        at_risk = LOW_FREQUENCY if 0 < len(subset) - n < threshold else ctx.mask(int(n))
                        event_display = _release_partition(ctx, (event_count, len(subset) - event_count))[0][0]
                        all_rows.append((title, label, f"{hour:g}", at_risk, event_display,
                                         f"{value:.2%}"))
                    if keep.any():
                        ax.plot(grid[keep], incidence[keep], color=color, linestyle=style, marker=marker,
                                markersize=2.5, linewidth=1.4, label=label)
                if ax.lines:
                    ax.legend(loc="lower right", fontsize=6.7, frameon=False)
                else:
                    ax.text(0.5, 0.5, "No reportable points", color="#555555", ha="center", transform=ax.transAxes)
                if panel == 0:
                    ax.set_ylabel("Cumulative incidence of first out-of-bed activity")
            figure.supxlabel("Hours after time zero")
            output = _save_figure(ctx, figure, "descriptive_cif_figure")
        finally:
            plt.close(figure)
    return output, _table(("卒中类型", "护理单元（按新增离床事件合并）", "t0 后小时", "风险集", "累计记录离床人数", "累计发生率"), all_rows)


def _mobility_figure(ctx, baseline, activity):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    low, high = ctx.config["exposure"]["jhhlm_valid_range"]
    late_hours = ctx.config["task_02"]["exposure_timing"]["late_hours"]
    entries = list(range(low, high + 1)) + ["No record"]
    counts = [int(activity["highest_level"].eq(level).sum()) for level in entries[:-1]]
    counts.append(int(activity["highest_level"].isna().sum()))
    if sum(counts) != len(baseline):
        raise StepError("D29 的最高 JH-HLM 等级分母不一致。")
    released = _release_partition(ctx, counts)
    with plt.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}):
        figure, ax = plt.subplots(figsize=(4.8, 2.7), layout="constrained")
        try:
            for position, (_, proportion) in enumerate(released):
                if proportion is not None:
                    ax.bar(position, proportion, color="#0072B2" if position < len(entries) - 1 else "#737373", width=0.66)
            ax.set_xticks(range(len(entries)), [str(label) if share is not None else f"{label}*"
                                                for label, (_, share) in zip(entries, released, strict=True)])
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.set_ylim(bottom=0, top=None if ax.patches else 1)
            ax.set_xlabel(f"Highest JH-HLM level in the first {late_hours} hours")
            ax.set_ylabel("Patients")
            ax.grid(axis="y", alpha=0.2)
            output = _save_figure(ctx, figure, "descriptive_jhhlm_figure")
        finally:
            plt.close(figure)
    rows = [(MISSING if label == "No record" else str(label), _frequency(cell))
            for label, cell in zip(entries, released, strict=True)]
    return output, _table(("最高记录等级", "患者数（占主队列比例）"), rows)


def _description_tables(ctx):
    status = _aggregate_rows(ctx, "d24_decision")
    decisions = ((r["comparison_delay_hours"], r["full_d18"], r["trimmed"], r["adherent_a"], r["adherent_b"],
                  {"descriptive_only": "仅描述", "eligible": "通过", "unverified": "未核验"}.get(r["status"], r["status"]))
                 for r in status if r["comparison_delay_hours"] != "overall")
    rows = ["### 时间外重复年代", "", *_table(("比较窗口（h）", "D18 患者", "共同支持域内患者",
                    "A 组按方案克隆", "B 组按方案克隆", "D24 状态"), decisions)]
    for key, heading in (("d24_retained_baseline", "共同支持域内"), ("d24_exclusions", "共同支持域外")):
        report = _aggregate_rows(ctx, key)
        cols = ("covariate", "level", "n", "missing", "q1", "median", "q3")
        for row in report:
            if row["n"].startswith("<") and row["missing"].isdigit():
                row["missing"] = LOW_FREQUENCY
            elif row["missing"].startswith("<") and row["n"].isdigit():
                row["n"] = LOW_FREQUENCY
        rows.extend(["", f"#### {heading}", "", *_table(("基线变量", "类别或观察状态", "n", "缺失",
                      "Q1", "中位数", "Q3"), ([r[c] for c in cols] for r in report))])
    report = _aggregate_rows(ctx, "excluded_d18")
    cols = ("section", "variable", "level", "n", "denominator", "proportion", "q1", "median", "q3")
    rows.extend(["", "### D18 排除者", "", *_table(("年代角色", "项目", "变量", "水平", "n", "分母", "比例",
                 "Q1", "中位数", "Q3"), ([ROLE_LABELS[r["era_role"]], *(r[c] for c in cols)] for r in report))])
    return rows


def describe(ctx, baseline, weights):
    """Return masked aggregate report lines and save the two descriptive figures."""
    import matplotlib

    matplotlib.use("Agg")
    activity = _observed_activity(ctx, baseline)
    cif_path, cif = _cif_figures(ctx, baseline, activity)
    jhhlm_path, mobility = _mobility_figure(ctx, baseline, activity)
    reproducible_description = _description_tables(ctx)
    return ["## 观察到的基线特征", "",
            "按实际记录的离床状态分组。连续变量列中位数和四分位数，分类变量列人数和比例。"
            "SMD 比较患者聚类分析所用 A/B 策略克隆的截断加权基线分布。", "",
            *_baseline_table(ctx, baseline, weights), "", "## t0 后首次离床", "",
            "用 Aalen–Johansen 法估计初次记录离床的累积发生率，死亡和 ICU 转出作为竞争事件。"
            "同刻记录的 ICU 转出与实际离床沿用既定的离床优先规则。曲线采用固定时间网格，省略低频时间点。", "",
            f"![首次离床累积发生率]({cif_path})", "", *cif, "", "## JH-HLM 最高记录等级", "",
            "分母是定稿主分析队列。只取 t0 后观察窗内的实际活动记录。星号表示图中遮盖该等级。", "",
            f"![JH-HLM 最高记录等级分布]({jhhlm_path})", "", *mobility, "", *reproducible_description]


def _flow_counts(rows, remaining, excluded):
    """Suppress a remaining count and adjoining subtraction when one transition is low."""
    hidden = False
    for row in rows:
        retained, removed = row[remaining], row[excluded]
        remains_low = retained.startswith("<")
        removal_low = removed.startswith("<")
        if removal_low:
            retained = retained if remains_low else LOW_FREQUENCY
        elif hidden and retained and removed:
            removed = LOW_FREQUENCY
        hidden = remains_low or removal_low
        yield retained, removed


def _t0_flow(ctx):
    with ctx.connect() as db:
        ctx.bind_parquet(db, "d29_flow_cohort", ctx.derived("cohort"))
        ctx.bind_parquet(db, "d29_flow_exposure", ctx.derived("exposure"))
        counts = db.execute("""
            SELECT c.era_role, COUNT(*), COUNT(e.t0), COUNT(DISTINCT c.stay_id), COUNT(e.stay_id)
            FROM d29_flow_cohort c LEFT JOIN d29_flow_exposure e USING (stay_id)
            GROUP BY c.era_role
        """).fetchall()
    for role, total, with_t0, unique, matched in counts:
        if total != unique or total != matched or role not in ROLE_LABELS:
            raise StepError("D29 进入时间零点前后的索引队列核对失败。")
        kept, absent = (cell[0] for cell in _release_partition(ctx, (with_t0, total - with_t0)))
        yield ROLE_LABELS[role], ctx.mask(total), kept, absent


def flow_for_manuscript(ctx, baseline, weights, outcome):
    """Return the TARGET/RECORD counting table using verified study stages."""
    initial = _aggregate_rows(ctx, "flow", task="task_02")
    adms = _flow_counts(initial, "admissions_remaining", "admissions_excluded")
    people = _flow_counts(initial, "patients_remaining", "patients_excluded")
    lines = ["## RECORD 数据源及索引住院筛选", "",
             "采用同一获批 MIMIC-IV 版本的住院和 ICU 索引。去重前分别列住院和患者数。",
             "为避免从相邻总数相减推回低频计数，部分相邻值也已遮盖。", "",
             *_table(("筛选步骤", "住院剩余", "患者剩余", "排除住院", "排除患者"),
                      ((source["description"], a, p, x, y) for source, (a, x), (p, y) in zip(initial, adms, people, strict=True)))]
    lines.extend(["", "## TARGET 时间零点筛选", "",
                  *_table(("年代角色", "索引患者", "达到时间零点", "无时间零点"), _t0_flow(ctx))])
    d18 = _aggregate_rows(ctx, "flow_d18")
    for role in ROLE_LABELS:
        rows = [row for row in d18 if row["era_role"] == role]
        counts = _flow_counts(rows, "patients_remaining", "patients_excluded")
        lines.extend(["", f"## TARGET 时间零点及纳入条件（{ROLE_LABELS[role]}）", "",
                      *_table(("步骤", "患者剩余", "排除患者"),
                               ((FLOW_D18[row["step"]], *cells) for row, cells in zip(rows, counts, strict=True)))])
    d25 = _aggregate_rows(ctx, "flow_d25")
    final = next((row["patients"] for row in d25 if row["analysis_or_classification"] == "main"), None)
    if (final != ctx.mask(len(baseline)) or not outcome.index.equals(baseline.index)
            or any(not arm.index.isin(baseline.index).all() for arm in weights.values())):
        raise StepError("D29 流程图的定稿患者数与主分析未通过核验。")
    lines.extend(["", "## TARGET 核查更新及策略分支", "",
                  "院内发病核查分类为并列分组。D25 定稿患者进入两个策略克隆分支。", "",
                  *_table(("核查更新", "患者数"), ((FLOW_D25[r["analysis_or_classification"]], r["patients"]) for r in d25)), ""])
    for strategy in ("A", "B"):
        retained = weights[strategy]
        known = int(outcome.reindex(retained.index).notna().sum())
        known_display, unknown_display = (cell[0] for cell in _release_partition(ctx, [known, len(retained) - known]))
        kept_display, censored_display = (cell[0] for cell in _release_partition(ctx, [len(retained), len(baseline) - len(retained)]))
        lines.extend([f"### 策略 {strategy}", "", *_table(("克隆步骤", "克隆数"), (
            ("分配至策略", ctx.mask(len(baseline))), ("偏离策略后人工删失", censored_display),
            ("保留并获得权重", kept_display), ("排除于结局模型的结局未明克隆", unknown_display),
            ("纳入主结局模型", known_display))), ""])
    lines.append("同一患者可同时保留在两策略。克隆按策略计数，患者按索引去重计数。")
    return lines

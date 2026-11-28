"""Audit the completed TASK_02 design without regenerating its selection inputs."""

from importlib import import_module
from pathlib import Path

from task02_cohort import cumulative_filters, included_eras, make_cohort
from task02_common import StepError, run_step, sql_literal


grid = import_module("02b_time_grid")
exposure = import_module("02c_exposure")

NO_NODE_REASONS = {
    "observation_ended_by_first_node": "最早评估时点已到观察终点或更晚",
    "missing_or_inconsistent_time": "评估所需时间缺失或时序不一致",
    "other": "其他",
}
NO_T0_REASONS = {
    "prior_oob": "先前已记录离床",
    "cmo": "舒适治疗阻止入组",
    "unknown": "有候选节点因未知条件无法判定",
    "never_eligible": "观察终止前持续未达可观测活动条件",
    "other": "其他",
}
UNKNOWN_REASONS = {
    "hr_missing": "hr IS NULL",
    "map_missing": "map IS NULL",
    "spo2_missing": "spo2 IS NULL",
    "rass_missing": "rass IS NULL",
    "rass_missing_with_invasive_ventilation": "g.rass IS NULL AND g.rass_invasive_ventilation_in_window",
    "rass_missing_with_sedative_infusion": "g.rass IS NULL AND g.rass_sedative_infusion_in_window",
    "rass_missing_eye_score_missing": "g.rass IS NULL AND g.rass_eye_score IS NULL",
    "rass_missing_with_gcs_fallback": "g.rass_fallback_used",
    "gcs_missing": "NOT gcs_observed",
    "gcs_reference_missing": "NOT gcs_reference_observed",
    "evd_unknown": "evd_state = 'unknown'",
    "pressor_baseline_rate_missing": "p.pressor_baseline_rate_missing",
    "no_valid_jhhlm_with_known_conditions": "stability_status = 'eligible' AND activity_measurements = 0",
    "other_pressor_unknown": "g.pressor_unknown AND NOT p.pressor_baseline_rate_missing",
}


def strata(ctx):
    careunits = ["true_icu"] + [
        value.strip().lower().replace(" ", "_")
        for value in ctx.config["cohort"]["careunits_intermediate"]
    ]
    configured = {role for _, role in included_eras(ctx.config)}
    roles = [role for role in ("primary", "replication", "sensitivity") if role in configured]
    return careunits, roles


def percent(ctx, n, total):
    minimum = ctx.config["privacy"]["min_cell"]
    return f"{n / total:.2%}" if min(n, total - n) >= minimum else f"<{minimum}"


def bind_inputs(ctx, db):
    for key, name in (("cohort", "cohort"), ("grid", "activity_grid"), ("exposure", "study_exposure"),
                      ("exposure_strict", "strict_exposure"), ("chart_items", "chart_items")):
        ctx.bind_parquet(db, name, ctx.derived(key))
    totals = db.execute("""
        WITH grouped AS (
            SELECT subject_id, hadm_id, stay_id, count(*) FILTER (WHERE is_t0) AS t0_count,
                   min(node_time) FILTER (WHERE is_t0) AS node_t0,
                   count(*) FILTER (WHERE is_t0_strict) AS strict_t0_count,
                   min(node_time) FILTER (WHERE is_t0_strict) AS strict_node_t0
            FROM activity_grid GROUP BY subject_id, hadm_id, stay_id
        )
        SELECT (SELECT count(*) FROM study_exposure), (SELECT count(*) FROM strict_exposure),
               (SELECT count(*) FROM cohort),
               count(*), count(DISTINCT c.stay_id),
               count(*) FILTER (WHERE e.stay_id IS NULL OR se.stay_id IS NULL
                     OR e.era_role IS DISTINCT FROM c.era_role OR se.era_role IS DISTINCT FROM c.era_role
                     OR e.admission_era IS DISTINCT FROM c.admission_era
                     OR se.admission_era IS DISTINCT FROM c.admission_era
                     OR coalesce(g.t0_count, 0) > 1 OR coalesce(g.strict_t0_count, 0) > 1
                     OR e.t0 IS DISTINCT FROM g.node_t0 OR se.t0 IS DISTINCT FROM g.strict_node_t0
                     OR (se.t0 IS NOT NULL AND (e.t0 IS NULL OR e.t0 > se.t0)))
        FROM cohort c LEFT JOIN study_exposure e USING (subject_id, hadm_id, stay_id)
        LEFT JOIN strict_exposure se USING (subject_id, hadm_id, stay_id)
        LEFT JOIN grouped g USING (subject_id, hadm_id, stay_id)
    """).fetchone()
    if not totals[0] or len(set(totals[:-1])) != 1 or totals[-1]:
        raise StepError("现有队列、时间网格与两套暴露的时间零点、年代或键不一致。")


def rass_t0_rows(ctx, db, roles, n_t0):
    counts = db.execute("""
        SELECT c.era_role, count(*) FILTER (WHERE e.t0 IS NOT NULL), count(*) FILTER (WHERE se.t0 IS NOT NULL)
        FROM cohort c JOIN study_exposure e USING (subject_id, hadm_id, stay_id)
        JOIN strict_exposure se USING (subject_id, hadm_id, stay_id)
        GROUP BY c.era_role
    """).fetchall()
    if sum(main for _, main, _ in counts) != n_t0 or {role for role, *_ in counts}.difference(roles):
        raise StepError("RASS 两套口径的时间零点人数或年代分组核对失败。")
    by_role = {role: (main, strict) for role, main, strict in counts}
    return [(role, ctx.mask(main), ctx.mask(strict)) for role in roles for main, strict in [by_role.get(role, (0, 0))]]


def rass_fallback_counts(db):
    return {role: (n, fallback) for role, n, fallback in db.execute("""
        SELECT c.era_role, count(*) AS nodes, count(*) FILTER (WHERE g.rass_fallback_used) AS fallback_nodes
        FROM activity_grid g JOIN cohort c USING (subject_id, hadm_id, stay_id)
        GROUP BY c.era_role
    """).fetchall()}


def nonentry_totals_by_role(db):
    return {role: (total, no_nodes, no_t0, has_t0) for role, total, no_nodes, no_t0, has_t0 in db.execute("""
        SELECT era_role, count(*), count(*) FILTER (WHERE NOT has_nodes),
               count(*) FILTER (WHERE has_nodes AND NOT has_t0), count(*) FILTER (WHERE has_t0)
        FROM nonentry GROUP BY era_role
    """).fetchall()}


def classify_nonentry(ctx, db):
    offset = int(ctx.config["time_grid"]["t0_min_hours_after_admission"])
    db.execute(f"""
        CREATE TEMP TABLE nonentry AS
        WITH nodes AS (
            SELECT subject_id, hadm_id, stay_id, count(*) AS n_nodes,
                   bool_and(prior_mobilization) AS all_prior_oob,
                   bool_or(stability_status = 'eligible' AND prior_mobilization) AS eligible_but_prior_oob,
                   count(*) FILTER (WHERE NOT prior_mobilization AND NOT cmo) AS usable_candidates,
                   count(*) FILTER (WHERE NOT prior_mobilization AND NOT cmo
                                      AND stability_status = 'unknown') AS unknown_candidates,
                   count(*) FILTER (WHERE NOT prior_mobilization AND NOT cmo
                                      AND stability_status = 'not_eligible') AS ineligible_candidates
            FROM activity_grid GROUP BY subject_id, hadm_id, stay_id
        ), entry AS (
            SELECT c.careunit_group, c.era_role, c.admittime, c.intime, c.outtime, e.t0,
                   greatest(c.admittime + INTERVAL {offset} HOUR, c.intime) AS planned_first_node,
                   least(c.outtime, c.deathtime, c.dischtime) AS observation_end,
                   n.* EXCLUDE (subject_id, hadm_id, stay_id)
            FROM cohort c JOIN study_exposure e USING (subject_id, hadm_id, stay_id)
            LEFT JOIN nodes n USING (subject_id, hadm_id, stay_id)
        )
        SELECT careunit_group, era_role, n_nodes IS NOT NULL AS has_nodes, t0 IS NOT NULL AS has_t0,
               CASE WHEN n_nodes IS NULL THEN CASE
                        WHEN admittime IS NULL OR intime IS NULL OR outtime IS NULL
                          OR intime < admittime OR outtime < intime OR observation_end < admittime
                              THEN 'missing_or_inconsistent_time'
                        WHEN observation_end <= planned_first_node THEN 'observation_ended_by_first_node'
                        ELSE 'other' END
                    WHEN t0 IS NULL THEN CASE
                        WHEN all_prior_oob OR eligible_but_prior_oob THEN 'prior_oob'
                        WHEN usable_candidates = 0 THEN 'cmo'
                        WHEN unknown_candidates > 0 THEN 'unknown'
                        WHEN ineligible_candidates = usable_candidates THEN 'never_eligible'
                        ELSE 'other' END
               END AS reason
        FROM entry
    """)
    n_all, n_without_nodes, n_without_t0, n_t0 = db.execute("""
        SELECT count(*), count(*) FILTER (WHERE NOT has_nodes),
               count(*) FILTER (WHERE has_nodes AND NOT has_t0), count(*) FILTER (WHERE has_t0)
        FROM nonentry
    """).fetchone()
    if n_all != n_without_nodes + n_without_t0 + n_t0:
        raise StepError("未进入时间零点的分解未覆盖且互斥。")
    return n_all, n_without_nodes, n_without_t0, n_t0


def nonentry_rows(ctx, db, careunits, roles, *, has_nodes, reasons):
    counts = db.execute("""
        SELECT careunit_group, era_role, reason, count(*)
        FROM nonentry WHERE has_nodes = ? AND NOT has_t0
        GROUP BY careunit_group, era_role, reason
    """, [has_nodes]).fetchall()
    values = {tuple(row[:-1]): row[-1] for row in counts}
    return [
        (careunit, role, key, label, ctx.mask(values.get((careunit, role, key), 0)))
        for careunit in careunits for role in roles for key, label in reasons.items()
    ]


def pressor_baseline(ctx, db):
    db.execute("CREATE TEMP VIEW grid_nodes AS SELECT stay_id, node_time FROM activity_grid")
    grid.pressor_measures(ctx, db, grid.require_rules(ctx))
    mismatch = db.execute("""
        SELECT count(*) FROM activity_grid g LEFT JOIN grid_pressor p USING (stay_id, node_time)
        WHERE p.stay_id IS NULL OR g.pressor_unknown IS DISTINCT FROM p.pressor_unknown
           OR g.pressor_new_or_increased IS DISTINCT FROM p.pressor_new_or_increased
           OR g.pressor_in_use IS DISTINCT FROM p.pressor_in_use
    """).fetchone()[0]
    if mismatch:
        raise StepError("临时升压药重算结果与既有时间网格不一致。")


def node_reason_rows(ctx, db, careunits, roles, status, reasons, *, pressure_join=False):
    tests = ",\n".join(f"({sql_literal(reason)}, coalesce(({condition}), FALSE))" for reason, condition in reasons.items())
    join = "JOIN grid_pressor p USING (stay_id, node_time)" if pressure_join else ""
    observations = db.execute(f"""
        SELECT c.careunit_group, c.era_role, r.reason, count(*) AS denominator, count(*) FILTER (WHERE r.met) AS n
        FROM activity_grid g JOIN cohort c USING (subject_id, hadm_id, stay_id)
        {join}
        CROSS JOIN LATERAL (VALUES {tests}) r(reason, met)
        WHERE g.node_status = ? GROUP BY c.careunit_group, c.era_role, r.reason
    """, [status]).fetchall()
    values = {(careunit, role, reason): (denominator, n) for careunit, role, reason, denominator, n in observations}
    return [
        (careunit, role, reason, ctx.mask(denominator), ctx.mask(n), percent(ctx, n, denominator))
        for careunit in careunits for role in roles for reason in reasons
        for denominator, n in [values.get((careunit, role, reason), (0, 0))]
    ]


def exposure_rows(ctx, db, careunits, roles, n_t0):
    counts = db.execute("""
        SELECT c.careunit_group, c.era_role, e.exposure_class, count(*)
        FROM study_exposure e JOIN cohort c USING (subject_id, hadm_id, stay_id)
        WHERE e.t0 IS NOT NULL GROUP BY c.careunit_group, c.era_role, e.exposure_class
    """).fetchall()
    values = {tuple(row[:-1]): row[-1] for row in counts}
    classification = [
        (careunit, role, category) for careunit in careunits for role in roles
        for category in exposure.EXPOSURE_COUNT_CLASSES
    ]
    if set(values).difference(classification) or sum(values.values()) != n_t0:
        raise StepError("六类暴露计数未覆盖既有时间零点集合。")
    return [(*key, ctx.mask(values.get(key, 0))) for key in classification]


def coverage_rows(ctx, db, timing, careunits, n_t0):
    hours = int(ctx.config["time_grid"]["block_hours"])
    blocks = timing["late_hours"] // hours
    ids = ", ".join(str(int(itemid)) for itemid in ctx.config["exposure"]["jhhlm_itemids"])
    low, high = map(int, ctx.config["exposure"]["jhhlm_valid_range"])
    counts = db.execute(f"""
        WITH segments AS (
            SELECT e.subject_id, e.hadm_id, e.stay_id, c.admission_era, c.era_role, c.careunit_group,
                   s.block_number, e.observation_end, e.icu_outtime,
                   e.t0 + (s.block_number * INTERVAL {hours} HOUR) AS block_start,
                   e.t0 + ((s.block_number + 1) * INTERVAL {hours} HOUR) AS block_end
            FROM study_exposure e JOIN cohort c USING (subject_id, hadm_id, stay_id)
            CROSS JOIN range({blocks}) s(block_number) WHERE e.t0 IS NOT NULL
        ), records AS (
            SELECT s.subject_id, s.hadm_id, s.stay_id, s.admission_era, s.era_role, s.careunit_group, s.block_number,
                   s.observation_end > s.block_start AS observable,
                   s.observation_end >= s.block_end AS fully_observed,
                   count(m.charttime) > 0 AS has_record,
                   count(m.charttime) FILTER (WHERE try_cast(regexp_extract(trim(m.value), '^[0-9]+', 0) AS INTEGER)
                                                   BETWEEN {low} AND {high}) > 0 AS has_valid_record
            FROM segments s LEFT JOIN chart_items m
              ON s.subject_id = m.subject_id AND s.hadm_id = m.hadm_id AND s.stay_id = m.stay_id
             AND m.itemid IN ({ids}) AND m.charttime > s.block_start AND m.charttime <= s.block_end
             AND (m.charttime < s.observation_end OR (m.charttime = s.observation_end
                                                     AND m.charttime = s.icu_outtime))
            GROUP BY ALL
        )
        SELECT admission_era, era_role, careunit_group, count(*) AS planned, count(*) FILTER (WHERE observable) AS observable,
               count(*) FILTER (WHERE fully_observed) AS fully_observed,
               count(*) FILTER (WHERE has_record) AS has_record,
               count(*) FILTER (WHERE has_valid_record) AS has_valid_record,
               count(*) FILTER (WHERE fully_observed AND has_record) AS full_with_record
        FROM records GROUP BY admission_era, era_role, careunit_group
    """).fetchall()
    if sum(row[3] for row in counts) != n_t0 * blocks:
        raise StepError("既有时间零点与预定 JH-HLM 记录分段分母不一致。")
    values = {tuple(row[:3]): tuple(row[3:]) for row in counts}
    return [
        (
            era, role, careunit, ctx.mask(planned), ctx.mask(observed), ctx.mask(complete),
            ctx.mask(observed - complete), ctx.mask(planned - observed),
            ctx.mask(recorded), ctx.mask(valid), ctx.mask(full_recorded),
            percent(ctx, recorded, planned), percent(ctx, recorded, observed),
            percent(ctx, full_recorded, complete),
        )
        for era, role in included_eras(ctx.config) for careunit in careunits
        for planned, observed, complete, recorded, valid, full_recorded in [values.get((era, role, careunit), (0,) * 6)]
    ]


def timing_rows(ctx, db, careunits, roles):
    quantiles = db.execute("""
        WITH hours AS (
            SELECT c.careunit_group, c.era_role, epoch(e.t0 - c.admittime) / 3600.0 AS admission_hours,
                   epoch(e.t0 - c.intime) / 3600.0 AS icu_hours
            FROM study_exposure e JOIN cohort c USING (subject_id, hadm_id, stay_id)
            WHERE e.t0 IS NOT NULL
        )
        SELECT careunit_group, era_role, count(admission_hours), count(icu_hours),
               quantile_cont(admission_hours, [0.25, 0.50, 0.75]), quantile_cont(icu_hours, [0.25, 0.50, 0.75])
        FROM hours GROUP BY careunit_group, era_role
    """).fetchall()
    values = {tuple(row[:2]): tuple(row[2:]) for row in quantiles}
    threshold = ctx.config["privacy"]["min_cell"]
    out = []
    for careunit in careunits:
        for role in roles:
            admission_n, icu_n, admission_hours, icu_hours = values.get((careunit, role), (0, 0, None, None))
            for clock, n, hours in (("hospital_admission", admission_n, admission_hours), ("icu_entry", icu_n, icu_hours)):
                displayed = [f"{value:.2f}" for value in hours] if n >= threshold else ["已抑制"] * 3
                out.append((careunit, role, clock, ctx.mask(n), *displayed))
    return out


def t0_flags(ctx, db, roles, n_t0):
    make_cohort(ctx, db)
    filters = list(cumulative_filters())
    era_position = next(i for i, (key, _, _) in enumerate(filters) if key == "era")
    before_era = filters[era_position - 1][2]
    db.execute(f"""
        CREATE TEMP TABLE design_covariates AS
        WITH qualifying AS (SELECT * FROM cohort_eligibility WHERE {before_era})
        SELECT c.subject_id, c.hadm_id, c.stay_id, c.outside_hospital_transfer,
               EXISTS (SELECT 1 FROM qualifying q WHERE q.subject_id = c.subject_id
                         AND q.hadm_id <> c.hadm_id AND q.admittime < c.admittime
                         AND try_cast(left(q.admission_era, 4) AS INTEGER)
                             < try_cast(left(c.admission_era, 4) AS INTEGER)
               ) AS prior_qualifying_stroke_in_earlier_era
        FROM cohort c JOIN study_exposure e USING (subject_id, hadm_id, stay_id)
        WHERE e.t0 IS NOT NULL
    """)
    count, unique = db.execute("""
        SELECT count(*), count(DISTINCT subject_id)
        FROM design_covariates
    """).fetchone()
    if count != n_t0 or unique != n_t0:
        raise StepError("时间零点协变量与既有时间零点集合不一致。")
    flags = db.execute("""
        SELECT c.era_role, count(*) FILTER (WHERE d.outside_hospital_transfer),
               count(*) FILTER (WHERE d.prior_qualifying_stroke_in_earlier_era)
        FROM design_covariates d JOIN cohort c USING (subject_id, hadm_id, stay_id)
        GROUP BY c.era_role
    """).fetchall()
    by_role = {role: (transfers, earlier) for role, transfers, earlier in flags}
    return [
        (role, flag, ctx.mask(count)) for role in roles
        for flag, count in zip(("outside_hospital_transfer", "prior_qualifying_stroke_in_earlier_era"),
                               by_role.get(role, (0, 0)))
    ]


def action(ctx):
    careunits, roles = strata(ctx)
    timing = exposure.confirmed_timing(ctx)
    with ctx.connect() as db:
        bind_inputs(ctx, db)
        n_all, no_nodes, no_t0, n_t0 = classify_nonentry(ctx, db)
        entry_totals = nonentry_totals_by_role(db)
        fallback_counts = rass_fallback_counts(db)
        pressor_baseline(ctx, db)
        reason_headers = ("careunit_group", "era_role", "reason", "description", "stays")
        node_headers = ("careunit_group", "era_role", "reason", "nodes_in_status", "nodes_with_reason", "percent")
        tables = (
            ("design_no_nodes", reason_headers,
             nonentry_rows(ctx, db, careunits, roles, has_nodes=False, reasons=NO_NODE_REASONS)),
            ("design_no_t0", reason_headers,
             nonentry_rows(ctx, db, careunits, roles, has_nodes=True, reasons=NO_T0_REASONS)),
            ("design_unknown_reasons", node_headers,
             node_reason_rows(ctx, db, careunits, roles, "unknown_activity", UNKNOWN_REASONS, pressure_join=True)),
            ("design_not_eligible_reasons", node_headers,
             node_reason_rows(ctx, db, careunits, roles, "not_eligible",
                              grid.failure_conditions(ctx.config["stability"], rass_fallback=True))),
            ("design_exposure_counts", ("careunit_group", "era_role", "exposure_class", "patients"),
             exposure_rows(ctx, db, careunits, roles, n_t0)),
            ("design_jhhlm_coverage", ("admission_era", "era_role", "careunit_group", "planned_blocks", "observable_blocks",
             "fully_observed_blocks", "partially_observed_blocks", "unobserved_blocks", "blocks_with_record",
             "blocks_with_valid_record", "full_blocks_with_record", "planned_block_coverage", "observable_block_coverage",
             "fully_observed_block_coverage"), coverage_rows(ctx, db, timing, careunits, n_t0)),
            ("design_t0_timing", ("careunit_group", "era_role", "reference", "patients", "p25_hours", "median_hours", "p75_hours"),
             timing_rows(ctx, db, careunits, roles)),
            ("design_t0_flags", ("era_role", "covariate", "patients"), t0_flags(ctx, db, roles, n_t0)),
            ("design_rass_comparison", ("era_role", "patients_with_main_t0", "patients_with_strict_t0"),
             rass_t0_rows(ctx, db, roles, n_t0)),
        )
        if ctx.copy_parquet(db, "SELECT * FROM design_covariates", ctx.derived("design_covariates")) != n_t0:
            raise StepError("本地协变量 Parquet 校验失败。")
    for key, columns, rows in tables:
        ctx.write_csv(ctx.aggregate(key), columns, rows)

    def reference(key):
        filename = ctx.aggregate(key).name
        return f"[{filename}]({filename})"

    ctx.details.extend([
        f"在 {ctx.mask(n_all)} 次入选 ICU 住院中，{ctx.mask(no_nodes)} 次没有评估节点，"
        f"{ctx.mask(no_t0)} 次有节点但无时间零点，{ctx.mask(n_t0)} 次有时间零点。"
        "A1–A7 按主规则计算，敏感性年代单独汇总。",
        "",
        "### A1 评估节点与入组",
        *(f"- {role} 组纳入 {ctx.mask(total)}，无节点 {ctx.mask(without_nodes)}，"
          f"有节点但无时间零点 {ctx.mask(without_t0)}，有时间零点 {ctx.mask(with_t0)}。"
          for role in roles for total, without_nodes, without_t0, with_t0 in [entry_totals.get(role, (0,) * 4)]),
        "",
        f"无节点者按开始前观察已结束、时间缺失或时序异常及其他原因分类。{reference('design_no_nodes')}",
        "有节点但无时间零点时，依次检查已离床是否覆盖全部评估节点或阻止一个已达标节点入组、是否没有舒适治疗前的可入组候选节点、"
        f"其余节点是否存在未知、是否一直未达标。剩余列为其他。{reference('design_no_t0')}",
        "",
        "### A2–A3 节点诊断",
        "按既有节点状态分组。每个节点可贡献多个原因。基线升压药速率缺失包括基线输注或已识别换袋间隙中的规范化速率不可用，"
        f"与其他升压药信息不足分开。稳定条件已可判定但无有效活动记录者另列。{reference('design_unknown_reasons')}",
        "RASS 缺失按原始 RASS 观测统计。使用 GCS 睁眼分替代后，仍可能因其他条件不足而处于未知状态。"
        "通气、持续镇静镇痛输注和睁眼分缺失等子项允许重叠。",
        "",
        *(f"- {role} 组共有 {ctx.mask(total)} 个评估节点，其中 {ctx.mask(used)} 个使用 GCS 睁眼分替代，"
          f"占比 {percent(ctx, used, total)}。"
          for role in roles for total, used in [fallback_counts.get(role, (0, 0))]),
        "",
        f"明确未达标的条件沿用时间网格的阈值和比较符。{reference('design_not_eligible_reasons')}",
        "",
        "### A4 六类暴露",
        f"只统计有时间零点的住院，沿用既有六类暴露分类，转出和死亡保留合并口径。{reference('design_exposure_counts')}",
        "",
        "### A5 JH-HLM 记录完整度",
        f"主分母为每位有时间零点患者在 {timing['late_hours']} 小时内的所有预定右闭时间段。"
        "分子要求有至少一条指定 JH-HLM 记录，另列至少一条有效等级的段数。观察结束后没有记录不用于推断未离床。"
        f"另报完全、部分及未观察的段数，以及可观察段和完整观察段的覆盖率。{reference('design_jhhlm_coverage')}",
        "",
        "### A6–A7 时间零点与协变量",
        f"时间零点相对入院和入 ICU 分别用小时表示，并报告中位数和四分位数。{reference('design_t0_timing')}",
        "较早年代的卒中住院须早于本次入院，且符合分析年代限制和每人仅纳入一次以外的队列口径。两个协变量标记只写入独立本地文件。"
        f"{reference('design_t0_flags')}",
        "",
        "### RASS 规则对照",
        f"主规则和必须观测 RASS 的严格规则分别报告产生时间零点的人数。{reference('design_rass_comparison')}",
    ])


if __name__ == "__main__":
    raise SystemExit(run_step(Path(__file__).name, "A 设计阶段诊断", action, summary_key="design_diagnostics"))

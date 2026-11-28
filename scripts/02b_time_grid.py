"""Build local ICU observation nodes and reconstruct observable activity conditions."""

from pathlib import Path

from task02_common import StepError, run_step, sql_identifier, sql_literal


VITALS = ("hr", "map", "spo2", "rr", "fio2", "peep", "icp")
CHOICES = {
    "cmo_history": {"ever", "latest"},
    "block_activity_window": {"following", "preceding"},
    "prior_activity_start": {"icu_intime", "hospital_admission"},
}


def require_rules(ctx):
    rules = ctx.task.get("grid_rules", {})
    pending = [key for key, choices in CHOICES.items() if rules.get(key) not in choices]
    for key in ("gcs_reference_offset_hours", "gcs_reference_lookback_hours", "evd_status_fresh_hours"):
        if type(rules.get(key)) is not int or rules[key] <= 0:
            pending.append(key)
    for key in ("gcs_ett_values", "evd_open_values", "evd_clamped_values", "evd_removed_values", "evd_drain_type_values",
                "vasopressor_ignore_status", "vasopressor_continuous_categories", "other_conditions_omitted"):
        if not isinstance(rules.get(key), list):
            pending.append(key)
    for key in ("gcs_ett_values", "evd_open_values", "evd_clamped_values", "evd_removed_values", "evd_drain_type_values",
                "vasopressor_continuous_categories"):
        if key not in pending and not rules[key]:
            pending.append(key)
    for key in ("vasopressor_drugs", "evd_chart_items"):
        if not isinstance(rules.get(key), dict) or not rules[key]:
            pending.append(key)
    if type(rules.get("vasopressor_continuity_minutes")) is not int or rules["vasopressor_continuity_minutes"] < 0:
        pending.append("vasopressor_continuity_minutes")
    timing = ctx.task.get("exposure_timing", {})
    if timing.get("activity_at_t0") not in {"include", "exclude"}:
        pending.append("exposure_timing.activity_at_t0")
    if timing.get("activity_at_end") not in {"mobilization_first", "end_first"}:
        pending.append("exposure_timing.activity_at_end")
    if pending:
        raise StepError(f"时间网格需研究者确认方法配置（{', '.join(pending)}）。")
    return rules


def normalized_in(column, values, *, trim=True):
    if not values:
        return "FALSE"
    literals = ", ".join(sql_literal(value.strip().lower()) for value in values)
    expression = f"lower(trim({column}))" if trim else column
    return f"COALESCE({expression} IN ({literals}), FALSE)"


def make_nodes(ctx, db):
    grid = ctx.config["time_grid"]
    offset = int(grid["t0_min_hours_after_admission"])
    block = int(grid["block_hours"])
    lookback = int(grid["lookback_hours"])
    if offset < 0 or block <= 0 or lookback <= 0:
        raise StepError("时间网格的锚点、分段或回看时长配置无效。")
    db.execute(f"""
        CREATE TEMP TABLE grid_nodes AS
        WITH ends AS (
            SELECT subject_id, hadm_id, stay_id, admittime, intime,
                   greatest(admittime + INTERVAL {offset} HOUR, intime) AS assessment_start,
                   least(outtime, dischtime, deathtime) AS observation_end
            FROM cohort
            WHERE admittime IS NOT NULL AND intime IS NOT NULL AND outtime IS NOT NULL
        )
        SELECT e.*, series.node_time,
               least(series.node_time + INTERVAL {block} HOUR, observation_end) AS block_end,
               series.node_time - INTERVAL {lookback} HOUR AS lookback_start
        FROM ends e,
        LATERAL range(e.assessment_start, e.observation_end, INTERVAL {block} HOUR) series(node_time)
        WHERE e.assessment_start < e.observation_end
    """)


def clinical_roles(ctx, db):
    path = ctx.aggregate("chart_item_map")
    if not path.is_file():
        raise StepError("缺少 2.0 核对的本地图表条目映射。")
    columns = "{'role':'VARCHAR','itemid':'INTEGER','label':'VARCHAR','linksto':'VARCHAR','param_type':'VARCHAR','unitname':'VARCHAR'}"
    db.execute(f"""
        CREATE TEMP TABLE grid_item_roles AS
        SELECT DISTINCT role, itemid
        FROM read_csv({sql_literal(path)}, header = true, auto_detect = false, columns = {columns})
        WHERE linksto = 'chartevents'
    """)
    missing, = db.execute("""
        SELECT count(*) FROM (VALUES ('hr'), ('map'), ('spo2'), ('rr'), ('fio2'), ('peep'), ('icp'),
                              ('rass'), ('gcs'), ('jhhlm'), ('code_status')) roles(role)
        WHERE role NOT IN (SELECT role FROM grid_item_roles)
    """).fetchone()
    if missing:
        raise StepError("2.0 的图表条目映射缺少时间网格所需角色。")


def make_chart(ctx, db, rules):
    clinical_roles(ctx, db)
    ctx.bind_parquet(db, "chart_items", ctx.derived("chart_items"))
    allowed = ", ".join(sql_literal(role) for role in (
        *VITALS, "rass", "gcs", "jhhlm", "code_status", "neuro_drain_status", "neuro_drain_type"
    ))
    score = "coalesce(valuenum, try_cast(regexp_extract(trim(value), '^[+-]?[0-9]+', 0) AS DOUBLE))"
    gcs_ids = ctx.config["items"]["gcs"]
    if len(gcs_ids) != 3:
        raise StepError("GCS 组分需要已确认的眼、语言、运动三个条目。")
    fraction_low, fraction_high = map(float, rules["fio2_fraction_range"])
    percent_low, percent_high = map(float, rules["fio2_percent_range"])
    mobility_min, mobility_max = map(int, ctx.config["exposure"]["jhhlm_valid_range"])
    mobility_level = "try_cast(regexp_extract(trim(value), '^[0-9]+', 0) AS INTEGER)"
    observation_end = "least(c.outtime, c.dischtime, c.deathtime)"
    allow_at_end = "FALSE"
    if ctx.task["exposure_timing"]["activity_at_end"] == "mobilization_first":
        allow_at_end = f"r.role = 'jhhlm' AND e.charttime = {observation_end} AND e.charttime = c.outtime"
    db.execute(f"""
        CREATE TEMP TABLE grid_chart AS
        SELECT e.subject_id, e.hadm_id, e.stay_id, e.charttime, e.storetime, e.itemid, r.role,
               e.value, e.valuenum, CASE
                   WHEN r.role = 'jhhlm' THEN CASE WHEN {mobility_level} BETWEEN {mobility_min} AND {mobility_max}
                                                THEN {mobility_level} END
                   WHEN r.role IN ('gcs', 'rass') THEN {score}
                   WHEN r.role = 'fio2' THEN CASE
                       WHEN valuenum BETWEEN {fraction_low} AND {fraction_high} THEN valuenum
                       WHEN valuenum BETWEEN {percent_low} AND {percent_high} THEN valuenum / 100 END
                   WHEN isfinite(valuenum) THEN valuenum END AS numeric_value
        FROM chart_items e JOIN cohort c USING (subject_id, hadm_id, stay_id)
        JOIN grid_item_roles r USING (itemid)
        WHERE (r.role IN ({allowed}) OR starts_with(r.role, 'neuro_drain_'))
          AND e.charttime >= c.admittime
          AND (starts_with(r.role, 'neuro_drain_') OR e.charttime < {observation_end} OR ({allow_at_end}))
    """)


def vital_measures(db):
    medians = ",\n".join(f"median(m.numeric_value) FILTER (WHERE m.role = {sql_literal(role)}) AS {role}" for role in VITALS)
    role_values = ", ".join(sql_literal(role) for role in (*VITALS, "rass"))
    db.execute(f"""
        CREATE TEMP TABLE grid_vitals AS
        SELECT n.stay_id, n.node_time, {medians},
               arg_max(m.numeric_value, (m.charttime, coalesce(m.storetime, m.charttime), m.numeric_value))
                   FILTER (WHERE m.role = 'rass') AS rass,
               coalesce(bool_or(m.role = 'fio2' AND m.valuenum IS NOT NULL AND m.numeric_value IS NULL), FALSE)
                   AS fio2_invalid
        FROM grid_nodes n
        LEFT JOIN grid_chart m ON n.stay_id = m.stay_id AND m.role IN ({role_values})
            AND m.charttime BETWEEN greatest(n.lookback_start, n.intime) AND n.node_time
        GROUP BY n.stay_id, n.node_time
    """)


def rass_fallback_measures(ctx, db, rules):
    settings = rules.get("rass_fallback") or {}
    eye = settings.get("eye_itemid")
    cutoff = settings.get("eye_min")
    ventilation_ids = settings.get("invasive_ventilation_itemids") or []
    drugs = settings.get("sedative_drugs") or {}
    categories = settings.get("continuous_categories") or []
    ignored = settings.get("ignored_statuses")
    if (
        eye not in ctx.config["items"]["gcs"] or type(cutoff) is not int or not 1 <= cutoff <= 4
        or not ventilation_ids or not drugs or any(not itemids for itemids in drugs.values())
        or not categories or not isinstance(ignored, list)
    ):
        raise StepError("RASS 睁眼替代规则及相应的有创通气/持续输注条目配置无效。")
    ventilation_items = ", ".join(str(int(itemid)) for itemid in ventilation_ids)
    sedation_items = ", ".join(str(itemid) for itemid in sorted({int(i) for ids in drugs.values() for i in ids}))
    continuous = normalized_in("p.ordercategorydescription", categories)
    ignore = normalized_in("p.statusdescription", ignored)
    lower, upper = map(float, ctx.config["stability"]["rass_range"])
    ctx.bind_parquet(db, "procedureevents", ctx.parquet("icu", "procedureevents"))
    ctx.bind_parquet(db, "inputevents", ctx.parquet("icu", "inputevents"))
    db.execute(f"""
        CREATE TEMP TABLE grid_rass_fallback AS
        WITH nodes AS (
            SELECT n.stay_id, n.node_time, greatest(n.intime, n.lookback_start) AS window_start
            FROM grid_nodes n
        ), scored_eyes AS (
            SELECT stay_id, charttime, coalesce(storetime, charttime) AS recorded_at,
                   CASE WHEN min(numeric_value) = max(numeric_value) THEN min(numeric_value) END AS eye_score
            FROM grid_chart WHERE role = 'gcs' AND itemid = {int(eye)}
                AND numeric_value BETWEEN 1 AND 4 AND numeric_value = trunc(numeric_value)
            GROUP BY stay_id, charttime, recorded_at
        ), eyes AS (
            SELECT n.stay_id, n.node_time,
                   arg_max_null(m.eye_score, (m.charttime, m.recorded_at)) AS eye_score
            FROM nodes n LEFT JOIN scored_eyes m ON n.stay_id = m.stay_id
                AND m.charttime BETWEEN n.window_start AND n.node_time
            GROUP BY n.stay_id, n.node_time
        ), ventilation AS (
            SELECT DISTINCT n.stay_id, n.node_time
            FROM nodes n JOIN procedureevents p ON n.stay_id = p.stay_id
                AND p.itemid IN ({ventilation_items}) AND p.starttime <= n.node_time
                AND (p.endtime IS NULL OR p.endtime > n.window_start)
        ), sedation AS (
            SELECT DISTINCT n.stay_id, n.node_time
            FROM nodes n JOIN inputevents p ON n.stay_id = p.stay_id
                AND p.itemid IN ({sedation_items}) AND p.starttime <= n.node_time
                AND (p.endtime IS NULL OR p.endtime > n.window_start)
            WHERE {continuous} AND NOT ({ignore})
              AND p.rate IS DISTINCT FROM 0 AND p.endtime IS DISTINCT FROM p.starttime
        ), criteria AS (
            SELECT n.stay_id, n.node_time, v.rass, e.eye_score AS rass_eye_score,
                   i.stay_id IS NOT NULL AS rass_invasive_ventilation_in_window,
                   s.stay_id IS NOT NULL AS rass_sedative_infusion_in_window
            FROM nodes n JOIN grid_vitals v USING (stay_id, node_time)
            JOIN eyes e USING (stay_id, node_time)
            LEFT JOIN ventilation i USING (stay_id, node_time)
            LEFT JOIN sedation s USING (stay_id, node_time)
        )
        SELECT * EXCLUDE (rass),
               rass IS NULL AND NOT rass_invasive_ventilation_in_window
               AND NOT rass_sedative_infusion_in_window AND rass_eye_score IS NOT NULL AS rass_fallback_used,
               CASE WHEN rass IS NOT NULL THEN rass BETWEEN {lower} AND {upper}
                    WHEN NOT rass_invasive_ventilation_in_window AND NOT rass_sedative_infusion_in_window
                         THEN rass_eye_score >= {cutoff} END AS rass_criterion_passed
        FROM criteria
    """)


def gcs_measures(ctx, db, rules):
    eye, verbal, motor = [int(itemid) for itemid in ctx.config["items"]["gcs"]]
    offset = rules["gcs_reference_offset_hours"]
    duration = rules["gcs_reference_lookback_hours"]
    db.execute(f"""
        CREATE TEMP TABLE grid_gcs_windows AS
        SELECT stay_id, node_time, 'current' AS period, greatest(lookback_start, intime) AS window_start,
               node_time AS window_stop FROM grid_nodes
        UNION ALL
        SELECT stay_id, node_time, 'reference', greatest(node_time - INTERVAL {offset + duration} HOUR, intime),
               node_time - INTERVAL {offset} HOUR FROM grid_nodes
    """)
    ett = normalized_in("value", rules["gcs_ett_values"])
    db.execute(f"""
        CREATE TEMP TABLE grid_gcs AS
        WITH parsed AS (
            SELECT stay_id, charttime, itemid, CASE
                       WHEN itemid = {verbal} AND {ett} THEN 0
                       WHEN numeric_value = trunc(numeric_value) AND (
                            (itemid = {eye} AND numeric_value BETWEEN 1 AND 4)
                         OR (itemid = {verbal} AND numeric_value BETWEEN 1 AND 5)
                         OR (itemid = {motor} AND numeric_value BETWEEN 1 AND 6)) THEN numeric_value END AS score
            FROM grid_chart WHERE role = 'gcs'
        ), components AS (
            SELECT stay_id, charttime, itemid, min(score) AS score
            FROM parsed GROUP BY stay_id, charttime, itemid
            HAVING count(score) = count(*) AND min(score) = max(score)
        ), complete_events AS (
            SELECT stay_id, charttime,
                   sum(score) FILTER (WHERE itemid <> {verbal}) AS eye_motor,
                   max(score) FILTER (WHERE itemid = {verbal}) AS verbal_score
            FROM components GROUP BY stay_id, charttime HAVING count(*) = 3
        ), levels AS (
            SELECT w.stay_id, w.node_time, w.period,
                   arg_max(e.eye_motor, e.charttime) AS eye_motor,
                   arg_max(e.verbal_score, e.charttime) AS verbal_score
            FROM grid_gcs_windows w LEFT JOIN complete_events e ON w.stay_id = e.stay_id
                AND e.charttime BETWEEN w.window_start AND w.window_stop
            GROUP BY w.stay_id, w.node_time, w.period
        ), paired AS (
            SELECT stay_id, node_time,
                   max(eye_motor) FILTER (WHERE period = 'current') AS eye_motor,
                   max(eye_motor) FILTER (WHERE period = 'reference') AS eye_motor_reference,
                   max(verbal_score) FILTER (WHERE period = 'current') AS verbal_score,
                   max(verbal_score) FILTER (WHERE period = 'reference') AS verbal_reference
            FROM levels GROUP BY stay_id, node_time
        )
        SELECT stay_id, node_time, eye_motor + NULLIF(verbal_score, 0) AS gcs,
               eye_motor_reference + NULLIF(verbal_reference, 0) AS gcs_reference,
               eye_motor IS NOT NULL AS gcs_observed,
               eye_motor_reference IS NOT NULL AS gcs_reference_observed,
               CASE WHEN verbal_score = 0 OR verbal_reference = 0 THEN eye_motor_reference - eye_motor
                    ELSE eye_motor_reference + verbal_reference - eye_motor - verbal_score END AS gcs_drop,
               coalesce(verbal_score = 0 OR verbal_reference = 0, FALSE) AS gcs_compare_eye_motor
        FROM paired
    """)


def evd_measures(ctx, db, rules, *, coverage=False, diagnostics=False, normalize_status_ties=True):
    if diagnostics and not coverage:
        raise StepError("引流归因诊断须与 D7 可判定节点使用同一口径。")
    mappings = []
    chart_itemids = set()
    status_itemids = set()
    expected = set(map(int, ctx.config["items"]["evd_procedure"]))
    lumbar_procedures = set(map(int, ctx.config["items"].get("lumbar_drain_procedure", [])))
    if not expected.issubset(set(map(int, rules["evd_chart_items"]))):
        raise StepError("缺少已确认的逐设备 EVD 映射。")
    for itemid, chart in rules["evd_chart_items"].items():
        type_id = int(chart["type_itemid"])
        status_id = int(chart["status_itemid"])
        related = {int(value) for value in chart["related_itemids"]}
        if not {type_id, status_id}.issubset(related) or type_id == status_id:
            raise StepError("逐设备 EVD 类型、状态与关联条目配置不一致。")
        chart_itemids.update(related)
        status_itemids.add(status_id)
        for related_id in sorted(related):
            role = "type" if related_id == type_id else "status" if related_id == status_id else "related"
            mappings.append(f"({int(itemid)}, {int(itemid)}, {related_id}, {sql_literal(role)}, FALSE)")
            mappings.extend(
                f"({procedure}, {int(itemid)}, {related_id}, {sql_literal(role)}, TRUE)"
                for procedure in sorted(lumbar_procedures)
            )
    ids = ", ".join(map(str, sorted(chart_itemids)))
    (verified,) = db.execute(f"""
        SELECT count(DISTINCT itemid) FROM grid_item_roles
        WHERE itemid IN ({ids}) AND starts_with(role, 'neuro_drain_')
    """).fetchone()
    if verified != len(chart_itemids):
        raise StepError("2.0 的条目映射未涵盖各设备所需的全部引流条目。")

    typed = normalized_in("type_value", rules["evd_drain_type_values"])
    state_map = []
    assigned = set()
    for state, key in (("open", "evd_open_values"), ("clamped", "evd_clamped_values"), ("removed", "evd_removed_values")):
        values = {value.strip().lower() for value in rules[key]}
        if assigned.intersection(values):
            raise StepError("EVD 开放、夹闭或拔除的配置取值重叠。")
        assigned.update(values)
        state_map.append(f"WHEN {normalized_in('status_value', sorted(values))} THEN {sql_literal(state)}")
    classify_state = "CASE " + " ".join(state_map) + " ELSE 'unknown' END"
    freshness = rules["evd_status_fresh_hours"]
    lumbar_values = rules.get("evd_lumbar_type_values", [])
    if lumbar_procedures and not lumbar_values:
        raise StepError("腰大池引流缺少经确认的结构化类型取值。")
    lumbar_chart = normalized_in("d.value", lumbar_values)
    lumbar_latest = normalized_in("type_value", lumbar_values)
    presence_end = "n.lookback_start" if coverage else "n.node_time"
    status_floor = (f"a.node_time - INTERVAL {freshness} HOUR" if coverage else
                    f"greatest(a.lookback_start, a.node_time - INTERVAL {freshness} HOUR)")
    observed_state = "CASE WHEN nullif(status_value, '') IS NULL THEN 'unknown' ELSE 'known' END" if coverage else classify_state
    coverage_fields = """
        , coalesce(bool_or(NOT s.lumbar_device), FALSE) AS ventricular_present
        , coalesce(bool_or(s.lumbar_device), FALSE) AS lumbar_present
    """ if coverage else ""
    uncertain_assignment = f"""device_slot IS NULL OR (type_records > 0 AND NOT ({typed}))
                             OR (is_lumbar AND (NOT type_fresh OR NOT ({lumbar_latest})))"""
    approved_status = normalized_in("status_value", sorted(assigned))
    diagnostic_presence = ", e.endtime IS NULL AS end_inferred, max(d.charttime) AS last_related_at" if diagnostics else ""
    diagnostic_active = ", p.end_inferred, p.last_related_at" if diagnostics else ""
    diagnostic_status_columns = ", a.endtime, a.end_inferred, a.last_related_at" if diagnostics else ""
    coarse_state = classify_state.replace("status_value", "value")
    known_coarse_states = f"""count(DISTINCT {coarse_state}) FILTER (
        WHERE nullif(value, '') IS NOT NULL AND ({coarse_state}) <> 'unknown'
    )"""
    unmapped_coarse_values = f"""count(*) FILTER (
        WHERE nullif(value, '') IS NOT NULL AND ({coarse_state}) = 'unknown'
    )"""
    same_state_tie = f"""count(DISTINCT nullif(value, '')) > 1 AND ({known_coarse_states}) = 1
        AND ({unmapped_coarse_values}) = 0 AND count(*) FILTER (WHERE value = '') = 0"""
    # Decision 6 groups several recorded labels in one clinical state.
    # Only D7's coverage calculation reconciles these ties.
    merge_tie = f"""
        WHEN chart_role = 'status' AND {same_state_tie}
        THEN max({coarse_state}) FILTER (WHERE nullif(value, '') IS NOT NULL)
    """ if coverage and normalize_status_ties else ""
    diagnostic_collapse = f"""
        , count(*) FILTER (WHERE nullif(value, '') IS NOT NULL) AS raw_nonblank
        , count(DISTINCT value) > 1 AS conflicting_values
        , {known_coarse_states} AS distinct_mapped_states
        , {unmapped_coarse_values} AS unmapped_values
        , count(DISTINCT nullif(value, '')) AS distinct_nonblank_values
        , ({same_state_tie}) AS same_mapped_state_multiple_labels
    """ if diagnostics else ""
    diagnostic_status = f"""
        , max(d.charttime) FILTER (WHERE d.chart_role = 'status') AS latest_status_at
        , arg_max_null(d.value, (d.charttime, coalesce(d.storetime, d.charttime)))
              FILTER (WHERE d.chart_role = 'status') AS latest_status_value
        , coalesce(sum(d.raw_nonblank)
              FILTER (WHERE d.chart_role = 'status' AND d.charttime >= {status_floor}), 0) AS fresh_raw_nonblank
        , count(nullif(d.value, ''))
              FILTER (WHERE d.chart_role = 'status' AND d.charttime >= {status_floor}) AS fresh_collapsed_nonblank
        , arg_max_null(d.conflicting_values, (d.charttime, coalesce(d.storetime, d.charttime)))
              FILTER (WHERE d.chart_role = 'status' AND d.charttime >= {status_floor}) AS latest_conflicting
        , arg_max_null(d.same_mapped_state_multiple_labels,
                       (d.charttime, coalesce(d.storetime, d.charttime)))
              FILTER (WHERE d.chart_role = 'status' AND d.charttime >= {status_floor}) AS latest_same_mapped_state
        , arg_max_null(d.conflicting_values AND d.distinct_mapped_states > 1,
                       (d.charttime, coalesce(d.storetime, d.charttime)))
              FILTER (WHERE d.chart_role = 'status' AND d.charttime >= {status_floor}) AS latest_mixed_mapped_states
        , arg_max_null(d.conflicting_values AND d.unmapped_values > 0,
                       (d.charttime, coalesce(d.storetime, d.charttime)))
              FILTER (WHERE d.chart_role = 'status' AND d.charttime >= {status_floor}) AS latest_conflict_includes_unmapped
        , arg_max_null(d.conflicting_values AND d.distinct_nonblank_values = 1
                       AND d.unmapped_values = 0,
                       (d.charttime, coalesce(d.storetime, d.charttime)))
              FILTER (WHERE d.chart_role = 'status' AND d.charttime >= {status_floor}) AS latest_blank_plus_mapped
        , arg_max_null(d.raw_nonblank = 0, (d.charttime, coalesce(d.storetime, d.charttime)))
              FILTER (WHERE d.chart_role = 'status' AND d.charttime >= {status_floor}) AS latest_blank
        , arg_max_null(nullif(d.value, '') IS NOT NULL, (d.charttime, coalesce(d.storetime, d.charttime)))
              FILTER (WHERE d.chart_role = 'status' AND d.charttime >= {status_floor}) AS latest_collapsed_nonblank
    """ if diagnostics else ""
    diagnostic_states = f"""
        , ({uncertain_assignment}) AS assignment_unclear
        , NOT uncertain_presence AND NOT ({uncertain_assignment})
            AND count(*) OVER (PARTITION BY stay_id, node_time, device_slot) = 1
            AND latest_status_at < node_time - INTERVAL {freshness} HOUR
            AND nullif(latest_status_value, '') IS NOT NULL AS assigned_status_expired
    """ if diagnostics else ""
    d17_stages = f"""
        , episode_timing AS (
            SELECT a.stay_id, a.node_time, a.procedure_itemid, a.starttime,
                   coalesce(bool_or(d.charttime > a.node_time AND d.charttime <= a.endtime), FALSE)
                       AS later_assigned_status,
                   coalesce(bool_or(d.charttime >= a.node_time - INTERVAL {freshness} HOUR
                                     AND d.charttime < a.starttime), FALSE) AS fresh_before_start,
                   coalesce(bool_or(NOT a.end_inferred AND d.charttime <= a.node_time
                                     AND d.charttime > a.endtime
                                     AND d.charttime >= a.node_time - INTERVAL {freshness} HOUR), FALSE)
                       AS fresh_after_end
            FROM active a
            LEFT JOIN chart_at_time d ON d.stay_id = a.stay_id AND d.procedure_itemid = a.procedure_itemid
                AND d.device_slot = a.device_slot AND d.chart_role = 'status'
                AND nullif(d.value, '') IS NOT NULL
                AND d.charttime >= a.node_time - INTERVAL {freshness} HOUR
            GROUP BY a.stay_id, a.node_time, a.procedure_itemid, a.starttime
        ), crosscoded_overlap AS (
            SELECT DISTINCT a.stay_id, a.node_time
            FROM active a JOIN active b ON a.stay_id = b.stay_id AND a.node_time = b.node_time
               AND a.device_slot = b.device_slot AND a.is_lumbar AND NOT b.is_lumbar
            WHERE a.endtime IS NOT NULL AND b.endtime IS NOT NULL
              AND greatest(a.lookback_start, a.starttime, b.starttime)
                  <= least(a.node_time, a.endtime, b.endtime)
        ), d17_node_reviews AS (
            SELECT s.stay_id, s.node_time,
                bool_or(nullif(s.status_value, '') IS NOT NULL AND NOT ({approved_status}))
                    AS unmapped_status,
                bool_or(s.latest_status_at IS NULL AND e.later_assigned_status) AS status_after_node,
                bool_or(s.end_inferred AND s.node_time > s.last_related_at) AS inferred_after_last_record,
                bool_or(s.end_inferred AND s.endtime > s.last_related_at) AS inferred_end_exceeds_last_record,
                bool_or(s.end_inferred AND s.last_related_at IS NULL) AS no_linked_end_evidence,
                bool_or(s.is_lumbar AND s.device_slot IS NOT NULL AND ({lumbar_latest}) AND NOT s.type_fresh)
                    AS lumbar_type_expired,
                bool_or(s.latest_status_at >= s.node_time - INTERVAL {freshness} HOUR
                        AND nullif(s.status_value, '') IS NULL) AS recent_status_conflict_or_blank,
                bool_or(nullif(s.status_value, '') IS NULL AND s.fresh_raw_nonblank > 0)
                    AS unresolved_episode_raw_nonblank,
                bool_or(nullif(s.status_value, '') IS NULL AND s.fresh_collapsed_nonblank > 0)
                    AS unresolved_episode_collapsed_nonblank,
                bool_or(nullif(s.status_value, '') IS NULL AND s.latest_conflicting) AS latest_status_conflicting,
                bool_or(nullif(s.status_value, '') IS NULL AND s.latest_same_mapped_state)
                    AS latest_conflict_same_mapped_state,
                bool_or(nullif(s.status_value, '') IS NULL AND s.latest_mixed_mapped_states)
                    AS latest_conflict_mixed_mapped_states,
                bool_or(s.latest_same_mapped_state) AS same_clinical_state_multiple_labels,
                bool_or(s.latest_mixed_mapped_states) AS conflicting_clinical_states,
                bool_or(nullif(s.status_value, '') IS NULL AND s.latest_conflict_includes_unmapped)
                    AS latest_conflict_includes_unmapped,
                bool_or(nullif(s.status_value, '') IS NULL AND s.latest_blank_plus_mapped)
                    AS latest_conflict_blank_plus_mapped,
                bool_or(nullif(s.status_value, '') IS NULL AND s.latest_blank) AS latest_status_blank,
                bool_or(nullif(s.status_value, '') IS NULL AND s.latest_collapsed_nonblank)
                    AS argmax_missing_with_candidate,
                bool_or(nullif(s.status_value, '') IS NULL) AND bool_or(nullif(s.status_value, '') IS NOT NULL)
                    AS other_episode_has_status,
                bool_or(nullif(s.status_value, '') IS NULL AND e.fresh_before_start) AS fresh_same_slot_before_episode,
                bool_or(nullif(s.status_value, '') IS NULL AND e.fresh_after_end) AS fresh_same_slot_after_episode
            FROM statuses s JOIN episode_timing e USING (stay_id, node_time, procedure_itemid, starttime)
            GROUP BY s.stay_id, s.node_time
        ), raw_status_channels AS (
            SELECT n.stay_id, n.node_time,
                   count(DISTINCT c.itemid) FILTER (WHERE c.charttime <= n.node_time) AS prior_channels,
                   count(DISTINCT c.itemid) FILTER (
                       WHERE c.charttime BETWEEN n.node_time - INTERVAL {freshness} HOUR AND n.node_time
                   ) AS fresh_channels,
                   coalesce(bool_or(c.charttime > n.node_time), FALSE) AS has_future_raw
            FROM (SELECT DISTINCT stay_id, node_time FROM active) n
            LEFT JOIN grid_chart c ON c.stay_id = n.stay_id
                AND c.itemid IN ({', '.join(map(str, sorted(status_itemids)))})
            GROUP BY n.stay_id, n.node_time
        )
    """ if diagnostics else ""
    diagnostic_history = f"""
        , status_history AS (
            SELECT stay_id, min(charttime) AS first_status_at
            FROM grid_chart WHERE itemid IN ({', '.join(map(str, sorted(status_itemids)))})
            GROUP BY stay_id
        )
    """ if diagnostics else ""
    diagnostic_columns = """
        , coalesce(min(h.first_status_at) <= n.node_time, FALSE) AS has_any_status
        , count(s.procedure_itemid) > count(DISTINCT s.device_slot)
            OR coalesce(bool_or(s.assignment_unclear), FALSE) AS attribution_unknown
        , coalesce(bool_or(s.assigned_status_expired), FALSE) AS status_expired
        , count(s.procedure_itemid) > coalesce(max(r.prior_channels), 0) AS d17_fewer_status_channels
        , count(s.procedure_itemid) > coalesce(max(r.fresh_channels), 0) AS d17_fewer_fresh_status_channels
        , coalesce(bool_or(d.unmapped_status), FALSE) AS d17_unmapped_status
        , coalesce(bool_or(d.status_after_node), FALSE) AS d17_status_after_node
        , coalesce(bool_or(r.has_future_raw AND r.prior_channels = 0), FALSE) AS d17_future_only_raw_status
        , coalesce(bool_or(d.inferred_after_last_record), FALSE) AS d17_inferred_after_last_record
        , coalesce(bool_or(d.inferred_end_exceeds_last_record), FALSE) AS d17_inferred_end_exceeds_last_record
        , coalesce(bool_or(x.stay_id IS NOT NULL), FALSE) AS d17_crosscoded_same_slot
        , coalesce(bool_or(d.no_linked_end_evidence), FALSE) AS d17_no_linked_end_evidence
        , coalesce(bool_or(d.lumbar_type_expired), FALSE) AS d17_lumbar_type_expired
        , coalesce(bool_or(d.recent_status_conflict_or_blank), FALSE) AS d17_recent_status_conflict_or_blank
        , coalesce(bool_or(d.unresolved_episode_raw_nonblank), FALSE) AS d17_unresolved_episode_raw_nonblank
        , coalesce(bool_or(d.unresolved_episode_collapsed_nonblank), FALSE) AS d17_unresolved_episode_collapsed_nonblank
        , coalesce(bool_or(d.latest_status_conflicting), FALSE) AS d17_latest_status_conflicting
        , coalesce(bool_or(d.latest_conflict_same_mapped_state), FALSE) AS d17_latest_conflict_same_mapped_state
        , coalesce(bool_or(d.latest_conflict_mixed_mapped_states), FALSE) AS d17_latest_conflict_mixed_mapped_states
        , coalesce(bool_or(d.same_clinical_state_multiple_labels), FALSE) AS d17_same_clinical_state_multiple_labels
        , coalesce(bool_or(d.conflicting_clinical_states), FALSE) AS d17_conflicting_clinical_states
        , coalesce(bool_or(d.latest_conflict_includes_unmapped), FALSE) AS d17_latest_conflict_includes_unmapped
        , coalesce(bool_or(d.latest_conflict_blank_plus_mapped), FALSE) AS d17_latest_conflict_blank_plus_mapped
        , coalesce(bool_or(d.latest_status_blank), FALSE) AS d17_latest_status_blank
        , coalesce(bool_or(d.argmax_missing_with_candidate), FALSE) AS d17_argmax_missing_with_candidate
        , coalesce(bool_or(d.other_episode_has_status), FALSE) AS d17_other_episode_has_status
        , coalesce(bool_or(d.fresh_same_slot_before_episode), FALSE) AS d17_fresh_same_slot_before_episode
        , coalesce(bool_or(d.fresh_same_slot_after_episode), FALSE) AS d17_fresh_same_slot_after_episode
    """ if diagnostics else ""
    diagnostic_join = """
        LEFT JOIN status_history h ON h.stay_id = n.stay_id
        LEFT JOIN d17_node_reviews d ON d.stay_id = n.stay_id AND d.node_time = n.node_time
        LEFT JOIN raw_status_channels r ON r.stay_id = n.stay_id AND r.node_time = n.node_time
        LEFT JOIN crosscoded_overlap x ON x.stay_id = n.stay_id AND x.node_time = n.node_time
    """ if diagnostics else ""
    ctx.bind_parquet(db, "procedureevents", ctx.parquet("icu", "procedureevents"))
    db.execute(f"""
        CREATE TEMP TABLE grid_evd AS
        WITH mapping(procedure_itemid, device_slot, chart_itemid, chart_role, is_lumbar) AS (VALUES {', '.join(mappings)}),
        mapped_procedures AS (SELECT DISTINCT procedure_itemid, is_lumbar FROM mapping),
        procedure_episodes AS (
            SELECT e.stay_id, e.itemid AS procedure_itemid, e.starttime, c.outtime, p.is_lumbar,
                   CASE WHEN count(DISTINCT e.endtime) <= 1 THEN max(e.endtime) END AS endtime,
                   lead(e.starttime) OVER (PARTITION BY e.stay_id, e.itemid ORDER BY e.starttime) AS next_start,
                   count(DISTINCT e.endtime) > 1 AS conflicting_end
            FROM procedureevents e JOIN cohort c USING (stay_id)
            JOIN mapped_procedures p ON e.itemid = p.procedure_itemid
            WHERE e.starttime IS NOT NULL
            GROUP BY e.stay_id, e.itemid, e.starttime, c.outtime, p.is_lumbar
        ), drain_charts AS (
            SELECT m.stay_id, m.charttime, m.storetime, lower(trim(m.value)) AS value,
                   p.procedure_itemid, p.device_slot, p.chart_role
            FROM grid_chart m JOIN mapping p ON m.itemid = p.chart_itemid
        ), source_episode_device AS (
            SELECT e.stay_id, e.procedure_itemid, e.starttime,
                   CASE WHEN count(DISTINCT d.device_slot) = 1 THEN min(d.device_slot) END AS mapped_slot
            FROM procedure_episodes e JOIN drain_charts d ON e.stay_id = d.stay_id
              AND e.procedure_itemid = d.procedure_itemid AND d.chart_role = 'type' AND {lumbar_chart}
              AND d.charttime >= e.starttime AND (e.next_start IS NULL OR d.charttime < e.next_start)
              AND d.charttime <= least(e.endtime, e.outtime)
            WHERE e.is_lumbar
            GROUP BY e.stay_id, e.procedure_itemid, e.starttime
        ), presence AS (
            SELECT e.stay_id, e.procedure_itemid, e.starttime, e.next_start, e.conflicting_end, e.is_lumbar,
                   CASE WHEN e.is_lumbar THEN u.mapped_slot ELSE e.procedure_itemid END AS device_slot,
                   coalesce(e.endtime, CASE WHEN count(d.charttime) > 0 THEN least(max(d.charttime), e.outtime) END) AS endtime
                   {diagnostic_presence}
            FROM procedure_episodes e LEFT JOIN source_episode_device u USING (stay_id, procedure_itemid, starttime)
            LEFT JOIN drain_charts d ON e.stay_id = d.stay_id
              AND e.procedure_itemid = d.procedure_itemid AND d.charttime >= e.starttime
              AND (e.next_start IS NULL OR d.charttime < e.next_start)
              AND (NOT e.is_lumbar OR d.device_slot = u.mapped_slot)
            GROUP BY e.stay_id, e.procedure_itemid, e.starttime, e.next_start, e.conflicting_end,
                     e.endtime, e.outtime, e.is_lumbar, u.mapped_slot
        ), active AS (
            SELECT n.stay_id, n.node_time, n.lookback_start, p.procedure_itemid, p.starttime,
                   p.is_lumbar, p.device_slot, p.endtime,
                   p.endtime IS NULL OR p.conflicting_end OR p.device_slot IS NULL AS uncertain_presence
                   {diagnostic_active}
            FROM grid_nodes n JOIN presence p ON p.stay_id = n.stay_id AND p.starttime <= n.node_time
              AND (p.endtime IS NULL OR {presence_end} <= p.endtime)
              AND (p.endtime IS NOT NULL OR p.next_start IS NULL OR n.node_time < p.next_start)
        ), chart_at_time AS (
            SELECT stay_id, procedure_itemid, device_slot, chart_role, charttime, storetime,
                   CASE WHEN count(DISTINCT value) <= 1 THEN max(value)
                        {merge_tie} END AS value
                   {diagnostic_collapse}
            FROM drain_charts WHERE chart_role IN ('type', 'status')
            GROUP BY stay_id, procedure_itemid, device_slot, chart_role, charttime, storetime
        ), statuses AS (
            SELECT a.stay_id, a.node_time, a.procedure_itemid, a.starttime, a.uncertain_presence, a.is_lumbar, a.device_slot,
                   arg_max_null(d.value, (d.charttime, coalesce(d.storetime, d.charttime)))
                       FILTER (WHERE d.chart_role = 'status' AND d.charttime >= {status_floor}) AS status_value,
                   arg_max_null(d.value, (d.charttime, coalesce(d.storetime, d.charttime)))
                       FILTER (WHERE d.chart_role = 'type') AS type_value,
                   coalesce(max(d.charttime) FILTER (WHERE d.chart_role = 'type') >= a.node_time - INTERVAL {freshness} HOUR, FALSE) AS type_fresh,
                   count(*) FILTER (WHERE d.chart_role = 'type') AS type_records
                   {diagnostic_status}
                   {diagnostic_status_columns}
            FROM active a LEFT JOIN chart_at_time d ON a.stay_id = d.stay_id
              AND a.procedure_itemid = d.procedure_itemid AND a.device_slot = d.device_slot
              AND d.charttime BETWEEN a.starttime AND least(a.node_time, a.endtime)
            GROUP BY a.stay_id, a.node_time, a.procedure_itemid, a.starttime, a.uncertain_presence, a.is_lumbar, a.device_slot
                     {diagnostic_status_columns}
        ), states AS (
            SELECT stay_id, node_time, procedure_itemid, device_slot,
                   is_lumbar OR ({lumbar_latest}) AS lumbar_device,
                   CASE WHEN uncertain_presence OR ({uncertain_assignment})
                        THEN 'unknown' ELSE {observed_state} END AS device_state
                   {diagnostic_states}
            FROM statuses
        )
        {d17_stages}
        {diagnostic_history}
        SELECT n.stay_id, n.node_time,
               CASE WHEN count(s.procedure_itemid) = 0 THEN 'none'
                    WHEN count(s.procedure_itemid) > count(DISTINCT s.device_slot)
                         OR bool_or(device_state = 'unknown') THEN 'unknown'
                    WHEN bool_or(device_state = 'open') THEN 'open'
                    WHEN bool_and(device_state = 'removed') THEN 'removed'
                    WHEN bool_and(device_state = 'known') THEN 'known'
                    ELSE 'clamped' END AS evd_state
               {coverage_fields}
               {diagnostic_columns}
        FROM grid_nodes n LEFT JOIN states s USING (stay_id, node_time)
        {diagnostic_join}
        GROUP BY n.stay_id, n.node_time
    """)


def cmo_measures(ctx, db, rules):
    chart_value = ctx.config["items"]["code_status"]["cmo_value"]
    chart = normalized_in("value", [chart_value])
    stat = "bool_or(is_cmo)" if rules["cmo_history"] == "ever" else "arg_max(is_cmo, (at_time, is_cmo))"
    poe = ""
    if rules["poe_cmo_values"]:
        orders = normalized_in("field_value", rules["poe_cmo_values"])
        ctx.bind_parquet(db, "poe_code_status", ctx.derived("poe_code_status"))
        poe = f"""
            UNION ALL
            SELECT subject_id, hadm_id, ordertime AS at_time, {orders} AS is_cmo
            FROM poe_code_status WHERE nullif(trim(field_value), '') IS NOT NULL
        """
    db.execute(f"""
        CREATE TEMP TABLE grid_cmo AS
        WITH codes AS (
            SELECT subject_id, hadm_id, charttime AS at_time, {chart} AS is_cmo
            FROM grid_chart WHERE role = 'code_status' AND nullif(trim(value), '') IS NOT NULL
            {poe}
        )
        SELECT n.stay_id, n.node_time, coalesce({stat}, FALSE) AS cmo
        FROM grid_nodes n LEFT JOIN codes c ON n.subject_id = c.subject_id AND n.hadm_id = c.hadm_id
          AND c.at_time BETWEEN n.admittime AND n.node_time
        GROUP BY n.stay_id, n.node_time
    """)


def pressor_measures(ctx, db, rules):
    drugs = []
    factors = []
    seen = set()
    for drug, settings in rules["vasopressor_drugs"].items():
        name = sql_literal(drug)
        ids = {int(itemid) for itemid in settings["itemids"]}
        units = settings["units"]
        if not ids or seen.intersection(ids) or not isinstance(units, dict) or not units:
            raise StepError("升压药别名重复，或缺少已确认的条目和剂量单位。")
        seen.update(ids)
        drugs.extend(f"({itemid}, {name})" for itemid in sorted(ids))
        for unit, conversion in units.items():
            factor = conversion["factor"]
            divide = conversion["divide_by_weight"]
            if type(factor) not in (float, int) or not 0 < factor < float("inf"):
                raise StepError("升压药剂量单位换算系数配置无效。")
            if type(divide) is not bool:
                raise StepError("升压药体重换算标志配置无效。")
            factors.append(f"({name}, {sql_literal(unit.strip().lower())}, {float(factor)}, {str(divide).upper()})")
    skip = normalized_in("p.statusdescription", rules["vasopressor_ignore_status"])
    continuous = normalized_in("p.ordercategorydescription", rules["vasopressor_continuous_categories"])
    minutes = rules["vasopressor_continuity_minutes"]
    hours = int(ctx.config["stability"]["vasopressor_no_new_or_increase_hours"])
    ctx.bind_parquet(db, "inputevents", ctx.parquet("icu", "inputevents"))
    db.execute(f"""
        CREATE TEMP TABLE grid_pressor AS
        WITH drugs(itemid, drug) AS (VALUES {', '.join(drugs)}),
        units(drug, unit, factor, divide_by_weight) AS (VALUES {', '.join(factors)}),
        pieces AS (
            SELECT p.stay_id, d.drug, p.starttime, p.endtime,
                   CASE WHEN isfinite(p.rate) AND p.rate > 0 THEN
                       CASE WHEN u.divide_by_weight AND isfinite(p.patientweight) AND p.patientweight > 0
                              THEN p.rate * u.factor / p.patientweight
                            WHEN NOT u.divide_by_weight THEN p.rate * u.factor END END AS rate
            FROM inputevents p JOIN cohort c USING (subject_id, hadm_id, stay_id)
            JOIN drugs d ON p.itemid = d.itemid
            LEFT JOIN units u ON d.drug = u.drug AND lower(trim(p.rateuom)) = u.unit
            WHERE {continuous} AND NOT ({skip}) AND p.rate IS DISTINCT FROM 0
              AND p.starttime IS NOT NULL AND p.endtime IS DISTINCT FROM p.starttime
              AND p.starttime <= least(c.outtime, c.dischtime, c.deathtime)
        ), segments AS (
            SELECT stay_id, drug, starttime, endtime,
                   CASE WHEN min(rate) = max(rate) AND count(rate) = count(*) THEN min(rate) END AS rate
            FROM pieces GROUP BY stay_id, drug, starttime, endtime
        ), changes AS (
            SELECT *, max(endtime) FILTER (WHERE endtime > starttime) OVER prev AS prior_end
            FROM segments
            WINDOW prev AS (PARTITION BY stay_id, drug ORDER BY starttime, endtime
                            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ), relative_to_baseline AS (
            SELECT n.stay_id, n.node_time, p.drug, p.starttime, p.endtime, p.rate, p.prior_end,
                   n.node_time - INTERVAL {hours} HOUR AS baseline_time,
                   coalesce(p.starttime <= baseline_time AND (p.endtime IS NULL OR p.endtime > baseline_time), FALSE) AS on_at_baseline,
                   coalesce(p.starttime <= n.node_time AND (p.endtime IS NULL OR p.endtime > n.node_time), FALSE) AS on_at_node
            FROM grid_nodes n JOIN changes p ON n.stay_id = p.stay_id AND p.starttime <= n.node_time
             AND (p.starttime > n.node_time - INTERVAL {hours} HOUR OR p.endtime IS NULL
                  OR p.endtime >= n.node_time - INTERVAL {hours} HOUR - INTERVAL {minutes} MINUTE)
        ), drug_nodes AS (
            SELECT stay_id, node_time, drug, count(*) FILTER (WHERE on_at_baseline) AS direct_count,
                   count(rate) FILTER (WHERE on_at_baseline) AS direct_rate_count,
                   min(rate) FILTER (WHERE on_at_baseline) AS direct_min,
                   max(rate) FILTER (WHERE on_at_baseline) AS direct_max,
                   bool_or(on_at_baseline AND endtime IS NULL) AS uncertain_direct_end,
                   arg_max_null(rate, (endtime, starttime)) FILTER (WHERE endtime <= baseline_time) AS previous_rate,
                   max(endtime) FILTER (WHERE endtime <= baseline_time) AS previous_end,
                   min(starttime) FILTER (WHERE starttime > baseline_time) AS next_start,
                   bool_or(starttime > baseline_time AND (prior_end IS NULL OR starttime > prior_end + INTERVAL {minutes} MINUTE)) AS new_start,
                   max(rate) FILTER (WHERE starttime > baseline_time) AS peak_rate,
                   bool_or(starttime > baseline_time AND (rate IS NULL OR endtime IS NULL OR endtime < starttime)) AS unknown_piece,
                   bool_or(on_at_node) AS on_at_node
            FROM relative_to_baseline GROUP BY stay_id, node_time, drug
        ), drug_baselines AS (
            SELECT *, CASE
                       WHEN direct_count > 0 THEN CASE WHEN direct_count = direct_rate_count
                            AND direct_min = direct_max AND NOT uncertain_direct_end THEN direct_min END
                       WHEN next_start <= previous_end + INTERVAL {minutes} MINUTE THEN previous_rate
                       ELSE 0 END AS baseline_rate
            FROM drug_nodes
        )
        SELECT n.stay_id, n.node_time,
               coalesce(bool_or(p.new_start OR p.peak_rate > p.baseline_rate), FALSE) AS pressor_new_or_increased,
               coalesce(bool_or(p.baseline_rate IS NULL OR p.unknown_piece)
                   FILTER (WHERE p.drug IS NOT NULL), FALSE) AS pressor_unknown,
               coalesce(bool_or(
                   (p.direct_count > 0 AND p.direct_rate_count < p.direct_count)
                   OR (p.direct_count = 0 AND p.next_start <= p.previous_end + INTERVAL {minutes} MINUTE
                       AND p.previous_rate IS NULL)
               ) FILTER (WHERE p.drug IS NOT NULL), FALSE) AS pressor_baseline_rate_missing,
               coalesce(bool_or(p.on_at_node), FALSE) AS pressor_in_use
        FROM grid_nodes n LEFT JOIN drug_baselines p USING (stay_id, node_time)
        GROUP BY n.stay_id, n.node_time
    """)


def mobilization_measures(ctx, db, rules):
    threshold = int(ctx.config["exposure"]["jhhlm_oob_min"])
    timing = ctx.task["exposure_timing"]
    current_is_prior = "<" if timing["activity_at_t0"] == "include" else "<="
    baseline_start = "n.intime" if rules["prior_activity_start"] == "icu_intime" else "n.admittime"
    hours = int(ctx.config["time_grid"]["block_hours"])
    if rules["block_activity_window"] == "following":
        in_block = "m.charttime < n.block_end"
        if timing["activity_at_end"] == "mobilization_first":
            in_block += " OR (m.charttime = n.block_end AND n.block_end = n.observation_end)"
        in_block = f"m.charttime >= n.node_time AND ({in_block})"
    else:
        in_block = f"m.charttime > n.node_time - INTERVAL {hours} HOUR AND m.charttime <= n.node_time"
    db.execute(f"""
        CREATE TEMP TABLE grid_activity AS
        WITH first_mobilization AS (
            SELECT n.stay_id, min(m.charttime) AS first_mobility_time
            FROM (SELECT DISTINCT stay_id, intime, admittime FROM grid_nodes) n
            JOIN grid_chart m USING (stay_id)
            WHERE m.role = 'jhhlm' AND m.numeric_value >= {threshold} AND m.charttime >= {baseline_start}
            GROUP BY n.stay_id
        ), blocks AS (
            SELECT n.stay_id, n.node_time, count(m.numeric_value) AS activity_measurements,
                   coalesce(bool_or(m.numeric_value >= {threshold}), FALSE) AS block_mobilized
            FROM grid_nodes n LEFT JOIN grid_chart m ON n.stay_id = m.stay_id
                AND m.role = 'jhhlm' AND m.charttime >= n.intime AND {in_block}
            GROUP BY n.stay_id, n.node_time
        )
        SELECT b.*, coalesce(f.first_mobility_time {current_is_prior} b.node_time, FALSE) AS prior_mobilization
        FROM blocks b LEFT JOIN first_mobilization f USING (stay_id)
    """)


def failure_conditions(stability, *, rass_fallback=False):
    failures = {"cmo": "cmo", "evd_not_clamped": "evd_state = 'open'",
                "pressor_started_or_increased": "pressor_new_or_increased"}
    for role in ("map", "hr", "rass"):
        lower, upper = [float(value) for value in stability[f"{role}_range"]]
        failures[f"{role}_outside_range"] = f"{role} NOT BETWEEN {lower} AND {upper}"
    for role in ("fio2", "peep", "rr", "icp"):
        comparison = ">=" if role == "icp" else ">"
        failures[f"{role}_above_limit"] = f"{role} {comparison} {float(stability[f'{role}_max'])}"
    failures["spo2_below_limit"] = f"spo2 < {float(stability['spo2_min'])}"
    failures["gcs_drop_exceeds_limit"] = f"gcs_drop > {int(stability['gcs_max_drop_12h'])}"
    if rass_fallback:
        failures["rass_fallback_eye_below_limit"] = "rass_fallback_used AND rass_criterion_passed IS FALSE"
    return failures


def combine(ctx, db, rules):
    stability = ctx.config["stability"]
    required = set(stability["required_observed"])
    numeric_variables = {*VITALS, "rass", "gcs"}
    if not required.issubset(numeric_variables):
        raise StepError("必需观测字段含未定义的活动条件变量。")
    missing = ["NOT gcs_observed" if role == "gcs" else f"{sql_identifier(role)} IS NULL"
               for role in sorted(required - {"rass"})]
    missing += ["NOT gcs_reference_observed", "evd_state = 'unknown'", "pressor_unknown"]
    strict_missing = missing + (["rass IS NULL"] if "rass" in required else [])
    main_missing = missing + ["rass_criterion_passed IS NULL"]
    failures_strict = failure_conditions(stability)
    failures_main = failure_conditions(stability, rass_fallback=True)
    return f"""
        WITH measurements AS (
            SELECT n.subject_id, n.hadm_id, n.stay_id, n.node_time, n.block_end, n.observation_end,
                   v.* EXCLUDE (stay_id, node_time), g.* EXCLUDE (stay_id, node_time), e.evd_state, c.cmo,
                   p.pressor_new_or_increased, p.pressor_unknown, p.pressor_in_use,
                   a.activity_measurements, a.block_mobilized, a.prior_mobilization,
                   r.* EXCLUDE (stay_id, node_time)
            FROM grid_nodes n
            JOIN grid_vitals v USING (stay_id, node_time) JOIN grid_gcs g USING (stay_id, node_time)
            JOIN grid_evd e USING (stay_id, node_time) JOIN grid_cmo c USING (stay_id, node_time)
            JOIN grid_pressor p USING (stay_id, node_time) JOIN grid_activity a USING (stay_id, node_time)
            JOIN grid_rass_fallback r USING (stay_id, node_time)
        ), conditions AS (
            SELECT *, CASE WHEN {' OR '.join(main_missing)} THEN 'unknown'
                           WHEN {' OR '.join(f'({condition})' for condition in failures_main.values())} THEN 'not_eligible'
                           ELSE 'eligible' END AS stability_status,
                      CASE WHEN {' OR '.join(strict_missing)} THEN 'unknown'
                           WHEN {' OR '.join(failures_strict.values())} THEN 'not_eligible'
                           ELSE 'eligible' END AS stability_status_strict
            FROM measurements
        ), first_eligible AS (
            SELECT stay_id, min(node_time) FILTER (WHERE stability_status = 'eligible') AS t0,
                   min(node_time) FILTER (WHERE stability_status_strict = 'eligible') AS t0_strict
            FROM conditions WHERE NOT prior_mobilization GROUP BY stay_id
        )
        SELECT c.*, coalesce(c.node_time = f.t0, FALSE) AS is_t0,
               bool_or(evd_state = 'unknown') OVER (PARTITION BY subject_id) AS evd_unknown_any_node,
               CASE WHEN block_mobilized THEN 'mobilized'
                    WHEN stability_status = 'not_eligible' THEN 'not_eligible'
                    WHEN stability_status = 'unknown' OR activity_measurements = 0 THEN 'unknown_activity'
                    ELSE 'eligible_not_mobilized' END AS node_status,
               f.t0_strict, coalesce(c.node_time = f.t0_strict, FALSE) AS is_t0_strict,
               CASE WHEN block_mobilized THEN 'mobilized'
                    WHEN stability_status_strict = 'not_eligible' THEN 'not_eligible'
                    WHEN stability_status_strict = 'unknown' OR activity_measurements = 0 THEN 'unknown_activity'
                    ELSE 'eligible_not_mobilized' END AS node_status_strict
        FROM conditions c LEFT JOIN first_eligible f USING (stay_id)
    """


def action(ctx):
    rules = require_rules(ctx)
    with ctx.connect() as db:
        ctx.bind_parquet(db, "cohort", ctx.derived("cohort"))
        make_nodes(ctx, db)
        make_chart(ctx, db, rules)
        ctx.log_progress("2.2 观察节点和获准图表条目已生成，开始判定逐节点活动条件。")
        vital_measures(db)
        rass_fallback_measures(ctx, db, rules)
        gcs_measures(ctx, db, rules)
        evd_measures(ctx, db, rules)
        cmo_measures(ctx, db, rules)
        pressor_measures(ctx, db, rules)
        mobilization_measures(ctx, db, rules)
        query = combine(ctx, db, rules)
        rows = ctx.copy_parquet(db, query, ctx.derived("grid"))
        ctx.bind_parquet(db, "grid", ctx.derived("grid"))
        (nodes, stays, eligible, t0, strict_t0, duplicate_t0, duplicate_strict_t0,
         absent_gcs_reference, evd_unknown_patients, fallback_nodes) = db.execute("""
            SELECT count(*), count(DISTINCT stay_id), count(*) FILTER (WHERE stability_status = 'eligible'),
                   count(*) FILTER (WHERE is_t0),
                   count(*) FILTER (WHERE is_t0_strict),
                   count(*) FILTER (WHERE is_t0) - count(DISTINCT stay_id) FILTER (WHERE is_t0),
                   count(*) FILTER (WHERE is_t0_strict) - count(DISTINCT stay_id) FILTER (WHERE is_t0_strict),
                   count(*) FILTER (WHERE NOT gcs_reference_observed),
                   count(DISTINCT subject_id) FILTER (WHERE evd_unknown_any_node),
                   count(*) FILTER (WHERE rass_fallback_used)
            FROM grid
        """).fetchone()
        expected = db.execute("SELECT count(*) FROM grid_nodes").fetchone()[0]
        if rows != nodes or nodes != expected or duplicate_t0 or duplicate_strict_t0 or strict_t0 > t0:
            raise StepError("时间网格节点或时间零点唯一性校验失败。")
        statuses = db.execute("SELECT node_status, count(*) FROM grid GROUP BY node_status ORDER BY node_status").fetchall()
        fallback_by_era = db.execute("""
            SELECT c.era_role, count(*), count(*) FILTER (WHERE g.rass_fallback_used)
            FROM grid g JOIN cohort c USING (subject_id, hadm_id, stay_id)
            GROUP BY c.era_role ORDER BY c.era_role
        """).fetchall()
    ctx.details.append(f"- 生成 {ctx.mask(nodes)} 个评估节点，涵盖 {ctx.mask(stays)} 次 ICU 住院。符合可观测活动条件的节点 {ctx.mask(eligible)} 个，确定时间零点 {ctx.mask(t0)} 例。")
    threshold = ctx.config["privacy"]["min_cell"]
    share = f"（{absent_gcs_reference / nodes:.2%}）" if min(absent_gcs_reference, nodes) >= threshold else ""
    ctx.details.append(f"- 缺少 12 小时前 GCS 参考记录的节点 {ctx.mask(absent_gcs_reference)} 个{share}。")
    ctx.details.append(f"- 至少一个候选节点因引流状态不明而打标的患者 {ctx.mask(evd_unknown_patients)} 人。")

    def share_text(count, total):
        return f"（{count / total:.2%}）" if min(count, total - count) >= threshold else "（比例已抑制）"

    ctx.details.append(f"- 按原始 RASS 完整性要求，严格规则确定时间零点 {ctx.mask(strict_t0)} 例。")
    ctx.details.append(f"- 主规则用 GCS 睁眼分替代缺失 RASS 的节点为 {ctx.mask(fallback_nodes)} / {ctx.mask(nodes)}{share_text(fallback_nodes, nodes)}。")
    ctx.details.extend(
        f"- {role} 的睁眼替代节点为 {ctx.mask(count)} / {ctx.mask(total)}{share_text(count, total)}。"
        for role, total, count in fallback_by_era
    )
    ctx.details.append("- 睁眼替代仅用于该窗内无 RASS 且无有创通气或持续镇静镇痛输注的节点。缺失结束时间的在位记录保留为支持证据。")
    ctx.details.extend(f"- `{status}` 节点 {ctx.mask(count)} 个。" for status, count in statuses)
    ctx.details.append("- 依据已确认决定，卧床医嘱未纳入可观测活动条件。")
    ctx.details.extend(f"- 已确认未纳入的活动条件包括{condition}。" for condition in rules["other_conditions_omitted"])


if __name__ == "__main__":
    raise SystemExit(run_step(Path(__file__).name, "2.2 时间网格与可观测活动条件", action))

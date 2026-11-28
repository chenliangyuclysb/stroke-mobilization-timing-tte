"""Construct local baseline and node-start covariates without outcome fields."""

from argparse import ArgumentParser
from importlib import import_module
from itertools import product
from math import isfinite
from pathlib import Path
from time import monotonic

from task03_common import StepError, run_step, sql_identifier, sql_literal


raw_relation = import_module("02_0_extract_items").raw_relation
progress_heartbeat = import_module("01b_to_parquet").progress_heartbeat
KEY = "subject_id, hadm_id, stay_id"
ANALYSIS_ROLES = ("primary", "replication")
BASELINE_FIELDS = (
    "age_at_admission", "gender", "race_group", "insurance", "marital_status", "language",
    "admission_location", "careunit_group", "admission_to_t0_hours",
    "outside_hospital_transfer", "thrombolysis_in_hospital", "thrombolysis_outside", "thrombectomy",
    "gcs", "gcs_eye", "gcs_motor", "gcs_verbal", "gcs_verbal_ett", "limb_strength_min",
    "limb_strength_observed_count", "rass", "rass_eye_score", "rass_fallback_used",
    "cam_icu_positive", "cam_icu_status",
    "invasive_ventilation", "vasopressor", "map", "hr", "spo2", "rr", "fio2", "peep",
    "evd_in_place", "evd_state", "icp_monitored", "prior_invasive_ventilation",
    "prior_vasopressor", "prior_evd", "pt_consult", "ot_consult", "dnr_dni", "dnr_dni_status",
    "elixhauser_vw", "elixhauser_vw_sensitivity",
    "nihss", "premorbid_walk", "premorbid_adl", "premorbid_residence", "premorbid_function_severity", "ich_ivh",
    "ich_infratentorial", "ich_hematoma_ml",
)
TV_FIELDS = (
    "gcs", "gcs_eye", "gcs_motor", "gcs_verbal", "gcs_verbal_ett",
    "rass", "rass_eye_score", "rass_fallback_used", "map", "hr", "spo2", "rr", "fio2", "peep",
    "invasive_ventilation", "vasopressor", "evd_state", "stability_status",
)
TEXT_FIELDS = {
    "thrombolysis_outside", "nihss", "premorbid_walk", "premorbid_adl", "premorbid_residence",
    "premorbid_function_severity", "ich_ivh", "ich_infratentorial", "ich_hematoma_ml",
}
CAM_FEATURES = ("mental_change", "inattention", "altered_level", "disorganized_thinking")


def literals(values):
    return ", ".join(sql_literal(value) for value in values)


def codes(values):
    return ", ".join(str(int(value)) for value in sorted(set(values)))


def normalized_in(expression, values):
    values = [str(value).strip().lower() for value in values]
    return f"COALESCE(LOWER(TRIM({expression})) IN ({literals(values)}), FALSE)" if values else "FALSE"


def exact_binary(expression, mapping):
    yes, no = mapping["yes"], mapping["no"]
    if {str(value).strip().lower() for value in yes}.intersection(
        str(value).strip().lower() for value in no
    ):
        raise StepError("结构化二元取值映射存在重叠。")
    return (
        f"CASE WHEN {normalized_in(expression, yes)} THEN TRUE "
        f"WHEN {normalized_in(expression, no)} THEN FALSE END"
    )


def bind_sources(ctx, db, derived=(), parquet=()):
    for name in derived:
        ctx.bind_parquet(db, name, ctx.derived(name))
    for module, table in parquet:
        ctx.bind_parquet(db, table, ctx.parquet(module, table))


def candidate_thrombectomy(ctx, db):
    source = ctx.task.get("covariate_inventory", {})
    action = source.get("thrombectomy_action_regex")
    territory = source.get("thrombectomy_territory_regex")
    excluded = source.get("thrombectomy_exclude_regex")
    if not action or not territory or not excluded:
        raise StepError("缺少取栓 ICD 词典候选检索配置。")
    bind_sources(ctx, db, parquet=(("hosp", "d_icd_procedures"),))
    maximum = ctx.config["privacy"]["max_value_chars"]
    candidates = db.execute("""
        SELECT icd_version, icd_code, LEFT(long_title, ?)
        FROM d_icd_procedures
        WHERE regexp_matches(long_title, ?, 'i') AND regexp_matches(long_title, ?, 'i')
            AND NOT regexp_matches(long_title, ?, 'i')
        ORDER BY icd_version, icd_code
    """, [maximum, action, territory, excluded]).fetchall()
    ctx.write_csv(
        ctx.aggregate("thrombectomy_codes"),
        ("icd_version", "icd_code", "description", "status"),
        ((*row, "candidate") for row in candidates),
    )
    return len(candidates)


def inventory(ctx):
    settings = ctx.task.get("covariate_inventory", {})
    medication = settings.get("thrombolytic_item_regex")
    mobility = settings.get("mobility_measure_regex")
    if not medication or not mobility:
        raise StepError("缺少溶栓药或 AM-PAC 结构化条目候选的检索配置。")
    chart_ids = [
        *ctx.config["items"]["gcs"], *ctx.config["items"]["strength"],
        *ctx.config["items"]["cam_icu"], ctx.config["items"]["code_status"]["itemid"],
    ]
    icp_label = ctx.config["items"]["icp_numeric_label"]
    charts = codes(chart_ids)
    limit = ctx.config["privacy"]["max_value_chars"]
    threshold = ctx.config["privacy"]["min_cell"]
    with ctx.connect() as db:
        candidate_count = candidate_thrombectomy(ctx, db)
        bind_sources(ctx, db, parquet=(("icu", "d_items"), ("icu", "inputevents")))
        items = db.execute(f"""
            SELECT itemid, LEFT(label, ?), linksto, LEFT(param_type, ?), LEFT(unitname, ?)
            FROM d_items
            WHERE itemid IN ({charts}) OR LOWER(TRIM(label)) = LOWER(TRIM(?))
                OR (linksto = 'inputevents' AND regexp_matches(label, ?, 'i'))
                OR (linksto = 'chartevents' AND regexp_matches(label, ?, 'i'))
            ORDER BY itemid
        """, [limit, limit, limit, icp_label, medication, mobility]).fetchall()
        medication_ids = codes(itemid for itemid, _, linksto, _, _ in items if linksto == "inputevents")
        unit_rows = db.execute(f"""
            WITH frequencies AS (
                SELECT itemid, COALESCE(LEFT(TRIM(amountuom), ?), '(缺失)') AS unit, COUNT(*) AS n
                FROM inputevents WHERE itemid IN ({medication_ids})
                GROUP BY itemid, unit
            )
            SELECT itemid, CASE WHEN n < ? THEN ? ELSE unit END AS label, SUM(n)::BIGINT
            FROM frequencies GROUP BY itemid, label ORDER BY itemid, label
        """, [limit, threshold, f"其他(<{threshold})"]).fetchall() if medication_ids else []
    ctx.write_csv(
        ctx.aggregate("structural_items"),
        ("source", "itemid", "label", "linksto", "param_type", "unit", "n"),
        [("d_items", *row, "") for row in items]
        + [("inputevents_amountuom", itemid, "", "inputevents", "", unit, ctx.mask(n))
           for itemid, unit, n in unit_rows],
    )
    ctx.details.extend([
        f"已核对结构化条目及 AM-PAC 元数据，并汇总溶栓药候选条目的剂量单位。条目数 {ctx.mask(len(items))}。",
        f"已输出从本地 ICD 程序词典识别的取栓候选代码，数量 {ctx.mask(candidate_count)}。",
    ])


def confirmed_methods(ctx):
    settings = ctx.task.get("covariates") or {}
    needed = (
        "weekend_rule", "race_regex_groups", "strength_levels", "cam_components", "cam_lookback_hours",
        "dnr_chart", "dnr_poe", "consults", "thrombolysis", "thrombectomy",
        "elixhauser", "icp_monitoring_rule", "evd_presence_rule", "premorbid_levels",
    )
    pending = [key for key in needed if not settings.get(key)]
    if pending:
        raise StepError("待确认的结构化协变量配置为" + "、".join(pending) + "。")
    if settings["weekend_rule"] != "omit":
        raise StepError("当前结构化协变量仅支持省略真实星期不可恢复的周末变量。")
    if settings["icp_monitoring_rule"] != "record_in_vital_window":
        raise StepError("ICP 监测证据的已确认口径尚未配齐。")
    if settings["evd_presence_rule"] != "task02_combined_drain_state":
        raise StepError("需要确认 3.2 的引流在位变量是否沿用 TASK_02 的合并状态。")
    return settings


def scope_rows(ctx, db):
    bind_sources(ctx, db, derived=("cohort", "exposure", "grid", "chart_items", "note_features", "poe_code_status"))
    bind_sources(ctx, db, parquet=(
        ("hosp", "admissions"), ("hosp", "patients"), ("hosp", "poe"), ("hosp", "procedures_icd"),
        ("hosp", "diagnoses_icd"), ("hosp", "emar_detail"),
        ("icu", "d_items"), ("icu", "procedureevents"), ("icu", "inputevents"),
    ))
    db.execute(f"""
        CREATE TEMP TABLE covar_scope AS
        SELECT c.subject_id, c.hadm_id, c.stay_id, c.era_role, c.admission_era, c.stroke_type,
               c.admittime, c.intime AS icu_intime, x.t0, c.age_at_admission,
               c.admission_location, c.careunit_group, c.outside_hospital_transfer
        FROM cohort c JOIN exposure x USING ({KEY})
        WHERE x.t0 IS NOT NULL AND c.era_role IN ('primary', 'replication', 'sensitivity')
    """)
    count, stays = db.execute("""
        SELECT COUNT(*), COUNT(DISTINCT stay_id) FROM covar_scope
    """).fetchone()
    if not count or count != stays:
        raise StepError("结构化协变量的 t0 队列为空或住院标识不唯一。")
    horizons = [ctx.config["strategies"]["grace_hours_A"], *ctx.config["strategies"]["delay_window_candidates"]]
    if any(type(value) is not int or value <= 0 for value in horizons):
        raise StepError("时变协变量观察窗配置无效。")
    lookback = ctx.config["time_grid"]["lookback_hours"]
    if type(lookback) is not int or lookback <= 0:
        raise StepError("时变协变量生命体征回看窗配置无效。")
    db.execute(f"""
        CREATE TEMP TABLE covar_points AS
        SELECT s.subject_id, s.hadm_id, s.stay_id, s.era_role, s.admission_era, s.stroke_type,
               s.t0, g.node_time, g.node_time = s.t0 AS is_baseline,
               GREATEST(s.icu_intime, g.node_time - INTERVAL {lookback} HOUR) AS lookback_start,
               g.rass, CASE WHEN g.rass_fallback_used THEN g.rass_eye_score END AS rass_eye_score,
               g.rass_fallback_used, g.map, g.hr, g.spo2, g.rr, g.fio2, g.peep,
               g.pressor_in_use AS vasopressor, g.evd_state, g.stability_status
        FROM covar_scope s JOIN grid g ON g.subject_id = s.subject_id
              AND g.hadm_id = s.hadm_id AND g.stay_id = s.stay_id
        WHERE g.node_time >= s.t0 AND g.node_time < s.t0 + INTERVAL {max(horizons)} HOUR
          AND (s.era_role IN ({literals(ANALYSIS_ROLES)}) OR g.node_time = s.t0)
    """)
    baseline, duplicate_points = db.execute("""
        SELECT count(*) FILTER (WHERE is_baseline),
               count(*) - count(DISTINCT (stay_id, node_time))
        FROM covar_points
    """).fetchone()
    if baseline != count or duplicate_points:
        raise StepError("协变量评估节点未通过时间零点覆盖或唯一性核验。")


def neuro_rows(ctx, db, settings):
    eye, verbal, motor = (int(value) for value in ctx.config["items"]["gcs"])
    strength_ids = codes(ctx.config["items"]["strength"])
    ett = normalized_in("value", ctx.config["task_02"]["grid_rules"]["gcs_ett_values"])
    strengths = settings["strength_levels"]
    if any(type(level) is not int or not 0 <= level <= 5 for level in strengths.values()):
        raise StepError("肢体肌力映射必须使用已确认的 0–5 整数等级。")
    strength_cases = " ".join(
        f"WHEN {sql_literal(label.strip().lower())} THEN {score}" for label, score in strengths.items()
    )
    clauses, cam_rows, cam_ids = [], [], set()
    for feature in CAM_FEATURES:
        spec = settings["cam_components"].get(feature)
        if not spec or not spec.get("itemids"):
            raise StepError("CAM-ICU 缺少经确认的四个特征项映射。")
        item_ids = codes(spec["itemids"])
        clauses.append(f"WHEN itemid IN ({item_ids}) THEN {exact_binary('value', spec)}")
        cam_rows.extend(f"({int(itemid)}, {sql_literal(feature)})" for itemid in spec["itemids"])
        if cam_ids.intersection(spec["itemids"]):
            raise StepError("CAM-ICU 条目重复归入不同特征。")
        cam_ids.update(spec["itemids"])
    cam_lookback = settings["cam_lookback_hours"]
    if type(cam_lookback) is not int or cam_lookback <= 0:
        raise StepError("CAM-ICU 回看窗配置无效。")
    verified = db.execute(f"""
        SELECT COUNT(DISTINCT itemid) FROM d_items
        WHERE itemid IN ({codes(cam_ids)}) AND linksto = 'chartevents'
    """).fetchone()[0]
    if verified != len(cam_ids):
        raise StepError("CAM-ICU 扩充条目未通过本地词典核验。")
    existing = {row[0] for row in db.execute(f"""
        SELECT DISTINCT itemid FROM chart_items WHERE itemid IN ({codes(cam_ids)})
    """).fetchall()}
    columns = f"{KEY}, itemid, charttime, storetime, value, valuenum"
    db.execute(f"CREATE TEMP VIEW covar_chart_source AS SELECT {columns} FROM chart_items")
    supplemental = cam_ids - existing
    if supplemental:
        relation = raw_relation(ctx, "icu", "chartevents", columns.split(", "))
        seconds = ctx.config["task_01"]["conversion"]["heartbeat_seconds"]
        with progress_heartbeat(ctx, "3.2 补提 CAM-ICU 指定结构化条目", monotonic(), seconds):
            db.execute(f"""
                CREATE TEMP TABLE covar_cam_supplement AS
                SELECT {", ".join("e." + column for column in columns.split(", "))}
                FROM {relation} e JOIN covar_scope s USING ({KEY})
                WHERE e.itemid IN ({codes(supplemental)})
                  AND e.charttime BETWEEN GREATEST(s.icu_intime, s.t0 - INTERVAL {cam_lookback} HOUR) AND s.t0
            """)
        db.execute(f"""
            CREATE OR REPLACE TEMP VIEW covar_chart_source AS
            SELECT {columns} FROM chart_items UNION ALL SELECT {columns} FROM covar_cam_supplement
        """)
    icp = ctx.config["items"]["icp_numeric_label"]
    candidate_score = "COALESCE(e.valuenum, TRY_CAST(regexp_extract(TRIM(value), '^[0-9]+', 0) AS INTEGER))"
    db.execute(f"""
        CREATE TEMP TABLE covar_chart AS
        WITH cam_items(itemid, feature) AS (VALUES {", ".join(cam_rows)})
        SELECT e.stay_id, e.charttime, e.storetime, e.itemid, c.feature,
            CASE WHEN e.itemid = {verbal} AND {ett} THEN 0
                 WHEN {candidate_score} = trunc({candidate_score}) AND (
                        (e.itemid = {eye} AND {candidate_score} BETWEEN 1 AND 4)
                     OR (e.itemid = {verbal} AND {candidate_score} BETWEEN 1 AND 5)
                     OR (e.itemid = {motor} AND {candidate_score} BETWEEN 1 AND 6)
                 ) THEN {candidate_score} END AS numeric_value,
            CASE LOWER(TRIM(value)) {strength_cases} END AS strength_level,
            CASE {" ".join(clauses)} END AS cam_positive,
            d.label = {sql_literal(icp)} AND isfinite(e.valuenum) AS is_icp
        FROM covar_chart_source e JOIN covar_scope s USING ({KEY})
        JOIN d_items d USING (itemid)
        LEFT JOIN cam_items c USING (itemid)
        WHERE e.charttime BETWEEN s.icu_intime AND s.t0 + INTERVAL {
            max(ctx.config["strategies"]["delay_window_candidates"])
        } HOUR
          AND (e.itemid IN ({eye}, {verbal}, {motor}, {strength_ids})
               OR d.label = {sql_literal(icp)} OR c.feature IS NOT NULL)
    """)
    db.execute(f"""
        CREATE TEMP TABLE covar_gcs AS
        WITH components AS (
            SELECT stay_id, charttime, itemid, MIN(numeric_value) AS score
            FROM covar_chart
            WHERE itemid IN ({eye}, {verbal}, {motor})
            GROUP BY stay_id, charttime, itemid
            HAVING COUNT(numeric_value) = COUNT(*) AND MIN(numeric_value) = MAX(numeric_value)
        ),
        complete AS (
            SELECT stay_id, charttime,
                   MAX(score) FILTER (WHERE itemid = {eye}) AS eye,
                   MAX(score) FILTER (WHERE itemid = {verbal}) AS verbal,
                   MAX(score) FILTER (WHERE itemid = {motor}) AS motor
            FROM components
            GROUP BY stay_id, charttime HAVING COUNT(*) = 3
        )
        SELECT n.stay_id, n.node_time,
               arg_max(e.eye, e.charttime) AS gcs_eye,
               arg_max(e.motor, e.charttime) AS gcs_motor,
               NULLIF(arg_max(e.verbal, e.charttime), 0) AS gcs_verbal,
               arg_max(e.verbal, e.charttime) = 0 AS gcs_verbal_ett,
               gcs_eye + gcs_motor + gcs_verbal AS gcs
        FROM covar_points n LEFT JOIN complete e ON e.stay_id = n.stay_id AND e.charttime <= n.node_time
            AND (n.is_baseline OR e.charttime >= n.lookback_start)
            AND e.eye BETWEEN 1 AND 4 AND e.motor BETWEEN 1 AND 6 AND e.verbal BETWEEN 0 AND 5
        GROUP BY n.stay_id, n.node_time
    """)
    db.execute(f"""
        CREATE TEMP TABLE covar_neuro AS
        WITH strength_latest AS (
            SELECT s.stay_id, e.itemid,
                   arg_max(e.strength_level, (e.charttime, COALESCE(e.storetime, e.charttime), -e.strength_level)) AS level
            FROM covar_scope s JOIN covar_chart e ON e.stay_id = s.stay_id AND e.charttime <= s.t0
            WHERE e.strength_level IS NOT NULL AND e.itemid IN ({strength_ids})
            GROUP BY s.stay_id, e.itemid
        ),
        strength AS (
            SELECT stay_id, MIN(level) AS limb_strength_min, COUNT(level) AS limb_strength_observed_count
            FROM strength_latest GROUP BY stay_id
        ),
        cam_observations AS (
            SELECT s.stay_id, e.charttime,
                COUNT(DISTINCT e.feature) FILTER (WHERE e.cam_positive IS NOT NULL) AS n_features,
                MAX(e.cam_positive) FILTER (WHERE e.feature = 'mental_change')
                    AND MAX(e.cam_positive) FILTER (WHERE e.feature = 'inattention')
                    AND (MAX(e.cam_positive) FILTER (WHERE e.feature = 'altered_level')
                         OR MAX(e.cam_positive) FILTER (WHERE e.feature = 'disorganized_thinking')) AS positive
            FROM covar_scope s JOIN covar_chart e ON e.stay_id = s.stay_id AND e.charttime <= s.t0
            WHERE e.feature IS NOT NULL AND e.charttime >= s.t0 - INTERVAL {cam_lookback} HOUR
            GROUP BY s.stay_id, e.charttime
            HAVING n_features = COUNT(DISTINCT (e.feature, e.cam_positive))
                                FILTER (WHERE e.cam_positive IS NOT NULL)
        ),
        cam AS (
            SELECT stay_id, arg_max(positive, charttime) AS cam_icu_positive
            FROM cam_observations GROUP BY stay_id
        )
        SELECT p.stay_id, k.limb_strength_min, COALESCE(k.limb_strength_observed_count, 0) AS limb_strength_observed_count,
               c.cam_icu_positive, CASE WHEN c.cam_icu_positive THEN 'positive'
                   WHEN c.cam_icu_positive = FALSE THEN 'negative' ELSE 'not_assessed' END AS cam_icu_status,
               EXISTS (SELECT 1 FROM covar_chart e WHERE e.stay_id = p.stay_id
                       AND e.charttime BETWEEN p.lookback_start AND p.node_time
                       AND e.is_icp) AS icp_monitored
        FROM covar_points p LEFT JOIN strength k USING (stay_id) LEFT JOIN cam c USING (stay_id)
        WHERE p.is_baseline
    """)


def support_rows(ctx, db):
    grid_rules = ctx.config["task_02"]["grid_rules"]
    invasive = codes(grid_rules["rass_fallback"]["invasive_ventilation_itemids"])
    evd = codes([*ctx.config["items"]["evd_procedure"], *ctx.config["items"]["lumbar_drain_procedure"]])
    pressors = codes(itemid for drug in grid_rules["vasopressor_drugs"].values() for itemid in drug["itemids"])
    categories = normalized_in("e.ordercategorydescription", grid_rules["vasopressor_continuous_categories"])
    ignored = normalized_in("e.statusdescription", grid_rules["vasopressor_ignore_status"])
    db.execute(f"""
        CREATE TEMP TABLE covar_support AS
        SELECT n.stay_id, n.node_time,
               EXISTS (SELECT 1 FROM procedureevents e WHERE e.stay_id = n.stay_id
                       AND e.itemid IN ({invasive}) AND e.starttime <= n.node_time
                       AND (e.endtime IS NULL OR e.endtime > n.node_time)) AS invasive_ventilation
        FROM covar_points n
    """)
    db.execute(f"""
        CREATE TEMP TABLE covar_prior_support AS
        SELECT s.stay_id,
               EXISTS (SELECT 1 FROM procedureevents e WHERE e.stay_id = s.stay_id
                       AND e.itemid IN ({invasive}) AND e.starttime BETWEEN s.admittime AND s.t0)
                   AS prior_invasive_ventilation,
               EXISTS (SELECT 1 FROM inputevents e WHERE e.stay_id = s.stay_id
                       AND e.itemid IN ({pressors}) AND e.starttime BETWEEN s.admittime AND s.t0
                       AND {categories} AND NOT ({ignored}) AND e.endtime IS DISTINCT FROM e.starttime
                       AND e.rate IS DISTINCT FROM 0) AS prior_vasopressor,
               EXISTS (SELECT 1 FROM procedureevents e WHERE e.stay_id = s.stay_id
                       AND e.itemid IN ({evd}) AND e.starttime BETWEEN s.admittime AND s.t0)
                   AS prior_evd
        FROM covar_scope s
    """)


def process_rows(db, settings, ctx):
    consult = settings["consults"]
    if not all(consult.get(key) for key in ("order_type", "pt_subtypes", "ot_subtypes", "transaction_types")):
        raise StepError("PT/OT 会诊缺少已确认的结构化医嘱类型或交易类型。")
    pt = normalized_in("p.order_subtype", consult["pt_subtypes"])
    ot = normalized_in("p.order_subtype", consult["ot_subtypes"])
    category = normalized_in("p.order_type", [consult["order_type"]])
    transactions = normalized_in("p.transaction_type", consult["transaction_types"])
    chart_code = ctx.config["items"]["code_status"]["itemid"]
    chart_dnr = exact_binary("e.value", settings["dnr_chart"])
    poe_dnr = exact_binary("p.field_value", settings["dnr_poe"])
    db.execute(f"""
        CREATE TEMP TABLE covar_process AS
        WITH consults AS (
            SELECT s.stay_id, BOOL_OR({pt}) AS pt, BOOL_OR({ot}) AS ot
            FROM covar_scope s JOIN poe p USING (subject_id, hadm_id)
            WHERE p.ordertime BETWEEN s.admittime AND s.t0 AND {category} AND {transactions}
            GROUP BY s.stay_id
        ),
        code_events AS (
            SELECT s.stay_id, e.charttime AS changed_at, {chart_dnr} AS is_limited
            FROM covar_scope s JOIN chart_items e USING ({KEY})
            WHERE e.itemid = {int(chart_code)} AND e.charttime BETWEEN s.admittime AND s.t0
            UNION ALL
            SELECT s.stay_id, p.ordertime, {poe_dnr}
            FROM covar_scope s JOIN poe_code_status p USING (subject_id, hadm_id)
            WHERE p.ordertime BETWEEN s.admittime AND s.t0
        ),
        code_states AS (
            SELECT stay_id, changed_at,
                   CASE WHEN MIN(is_limited) = MAX(is_limited) THEN MIN(is_limited) END AS is_limited
            FROM code_events GROUP BY stay_id, changed_at
        ),
        latest AS (
            SELECT stay_id, arg_max_null(is_limited, changed_at) AS dnr_dni
            FROM code_states GROUP BY stay_id
        )
        SELECT s.stay_id, COALESCE(c.pt, FALSE) AS pt_consult,
               COALESCE(c.ot, FALSE) AS ot_consult, d.dnr_dni,
               CASE WHEN d.stay_id IS NULL THEN 'not_recorded'
                    WHEN d.dnr_dni IS TRUE THEN 'dnr_dni'
                    WHEN d.dnr_dni IS FALSE THEN 'full_code' ELSE 'unclassified' END AS dnr_dni_status
        FROM covar_scope s LEFT JOIN consults c USING (stay_id) LEFT JOIN latest d USING (stay_id)
    """)


def drug_dose(value, unit, conversion):
    if not conversion or any(
        type(factor) not in (float, int) or not isfinite(factor) or factor <= 0
        for factor in conversion.values()
    ):
        raise StepError("溶栓剂量的毫克换算配置无效。")
    factors = " ".join(
        f"WHEN {sql_literal(label.strip().lower())} THEN {factor}" for label, factor in conversion.items()
    )
    return f"TRY_CAST({value} AS DOUBLE) * CASE LOWER(TRIM({unit})) {factors} END"


def icd_selector(version_field, code_field, specs):
    normalized = f"REPLACE(UPPER(TRIM({code_field})), '.', '')"
    groups = []
    for version in (9, 10):
        items = [str(entry["icd_code"]).strip().upper().replace(".", "")
                 for entry in specs if entry["icd_version"] == version]
        if items:
            groups.append(f"({version_field} = {version} AND {normalized} IN ({literals(items)}))")
    if not groups:
        raise StepError("本地结构化治疗分析缺少批准的 ICD 码配置。")
    return "(" + " OR ".join(groups) + ")"


def thrombolysis_reports(ctx, db, spec):
    threshold = ctx.config["privacy"]["min_cell"]
    rows = db.execute("""
        WITH grouped AS (
            SELECT COALESCE(status_code, '(其他)') AS value, COUNT(*) AS n
            FROM covar_emar_drugs GROUP BY value
        )
        SELECT CASE WHEN n < ? THEN ? ELSE value END AS display_value, SUM(n)::BIGINT
        FROM grouped GROUP BY display_value ORDER BY display_value
    """, [threshold, f"其他(<{threshold})"]).fetchall()
    allowed = {value.lower().strip() for value in spec["emar_admin_values"]}
    ctx.write_csv(
        ctx.aggregate("emar_administration_values"), ("coded_event", "qualifying_administration", "n"),
        ((label, label.lower() in allowed if not label.startswith(("其他", "(")) else "",
          ctx.mask(count)) for label, count in rows),
    )
    flags = (
        "thrombolysis_in_hospital", "thrombolysis_emar", "thrombolysis_pyxis", "thrombolysis_icd",
        "thrombolysis_icd_same_day", "thrombolysis_icd_later", "thrombolysis_icd_only_same_day",
        "thrombolysis_pharmacy_unconfirmed", "thrombolysis_dose_missing",
        "thrombolysis_outside", "thrombolysis_outside_icd", "thrombolysis_outside_note",
    )
    counts = db.execute(f"""
        SELECT s.era_role, {", ".join(f"COUNT(*) FILTER (WHERE evidence.{flag})" for flag in flags)}
        FROM covar_thrombolysis evidence JOIN covar_scope s USING (stay_id)
        GROUP BY s.era_role ORDER BY s.era_role
    """).fetchall()
    overlaps = db.execute("""
        SELECT s.era_role, evidence.thrombolysis_emar, evidence.thrombolysis_pyxis,
               evidence.thrombolysis_icd, COUNT(*)
        FROM covar_thrombolysis evidence JOIN covar_scope s USING (stay_id)
        GROUP BY ALL ORDER BY ALL
    """).fetchall()
    outside = db.execute("""
        SELECT s.era_role, evidence.thrombolysis_outside_icd,
               evidence.thrombolysis_outside_note, COUNT(*)
        FROM covar_thrombolysis evidence JOIN covar_scope s USING (stay_id)
        GROUP BY ALL ORDER BY ALL
    """).fetchall()
    inpatient_counts = {tuple(row[:-1]): row[-1] for row in overlaps}
    external_counts = {tuple(row[:-1]): row[-1] for row in outside}
    formatted = []
    for role, *source_counts in counts:
        formatted.extend((role, flag, ctx.mask(count)) for flag, count in zip(flags, source_counts))
        for emar, pyxis, icd in product((0, 1), repeat=3):
            if emar or pyxis or icd:
                label = f"inpatient_emar_{emar}_pyxis_{pyxis}_icd_{icd}"
                formatted.append((role, label, ctx.mask(inpatient_counts.get((role, emar, pyxis, icd), 0))))
        for icd, note in product((0, 1), repeat=2):
            if icd or note:
                label = f"outside_icd_{icd}_note_{note}"
                formatted.append((role, label, ctx.mask(external_counts.get((role, icd, note), 0))))
    ctx.write_csv(ctx.aggregate("thrombolysis_sources"), ("era_role", "source_or_combination", "n"),
                  formatted)


def thrombolysis_rows(ctx, db, settings):
    spec = settings["thrombolysis"]
    required = (
        "medication_regex", "cathflo_regex", "unit_to_mg", "minimum_exclusive_dose_mg",
        "emar_not_given_yes_values", "emar_admin_values", "emar_status_values", "dose_spec_regex",
        "in_hospital_icd_codes", "external_icd_codes", "icd_timing_rule", "pharmacy_only_rule",
    )
    if any(key not in spec or spec[key] is None for key in required):
        raise StepError("本院溶栓缺少已确认的用药、剂量或 ICD 时序口径。")
    if (
        spec["pharmacy_only_rule"] != "unconfirmed"
        or spec["icd_timing_rule"] != "timed_evidence_priority_include_same_day"
    ):
        raise StepError("仅药房记录和 ICD 日期的处理与研究者决定不一致。")
    minimum = spec["minimum_exclusive_dose_mg"]
    if type(minimum) not in (int, float) or not isfinite(minimum) or minimum < 0:
        raise StepError("溶栓的剂量阈值配置无效。")
    dictionary = {value.strip().lower(): value.strip() for value in spec["emar_status_values"]}
    if not spec["emar_admin_values"] or not {
        value.strip().lower() for value in spec["emar_admin_values"]
    } <= dictionary.keys():
        raise StepError("已给药类 eMAR 事件必须来自核对的封闭取值字典。")
    label_cases = " ".join(
        f"WHEN {sql_literal(key)} THEN {sql_literal(label)}" for key, label in dictionary.items()
    )
    event_states = f"CASE LOWER(TRIM(e.event_txt)) {label_cases} END"
    bind_sources(ctx, db, parquet=(("ed", "pyxis"), ("ed", "edstays")))
    emar = raw_relation(ctx, "hosp", "emar",
        ["subject_id", "hadm_id", "emar_id", "emar_seq", "charttime", "medication", "event_txt"])
    pharmacy = raw_relation(ctx, "hosp", "pharmacy", ["subject_id", "hadm_id", "entertime", "medication"])
    includes = sql_literal(spec["medication_regex"])
    excludes = sql_literal(spec["cathflo_regex"])
    strength_pattern = spec["dose_spec_regex"]
    strength = sql_literal(strength_pattern)
    concentration = sql_literal(
        f"(?:{strength_pattern})"
        r"\s*(?:/|per\s+)\s*(?:[0-9]+(?:\.[0-9]+)?\s*)?(?:ml|l|cc|kg|h|hr|min|hours?|minutes?)\b"
    )

    def strength_mg(expression):
        quantity = f"regexp_replace({expression}, {concentration}, '', 'gi')"
        amount = f"NULLIF(regexp_extract({quantity}, {strength}, 1, 'i'), '')"
        unit = f"NULLIF(regexp_extract({quantity}, {strength}, 2, 'i'), '')"
        return drug_dose(amount, unit, spec["unit_to_mg"])

    emar_dose = drug_dose("d.dose_given", "d.dose_given_unit", spec["unit_to_mg"])
    mar_strength = strength_mg("e.medication")
    pyx_strength = strength_mg("p.name")
    pharm_strength = strength_mg("p.medication")
    skipped = normalized_in("d.complete_dose_not_given", spec["emar_not_given_yes_values"])
    administered = normalized_in("e.status_code", spec["emar_admin_values"])
    inpatient = icd_selector("p.icd_version", "p.icd_code", spec["in_hospital_icd_codes"])
    external = icd_selector("d.icd_version", "d.icd_code", spec["external_icd_codes"])
    db.execute(f"""
        CREATE TEMP TABLE covar_emar_drugs AS
        SELECT s.stay_id, e.subject_id, e.emar_id, e.emar_seq, e.charttime,
               {mar_strength} AS specification_mg, {event_states} AS status_code
        FROM {emar} e JOIN covar_scope s USING (subject_id, hadm_id)
        WHERE regexp_matches(e.medication, {includes}, 'i')
          AND NOT regexp_matches(e.medication, {excludes}, 'i')
    """)
    db.execute(f"""
        CREATE TEMP TABLE covar_thrombolysis AS
        WITH emar_admin AS (
            SELECT * FROM covar_emar_drugs e
            WHERE {administered} AND charttime IS NOT NULL
              AND (specification_mg IS NULL OR specification_mg > {minimum})
        ),
        emar_ordinals AS (
            SELECT e.subject_id, e.emar_id, e.emar_seq, NULLIF(TRIM(d.parent_field_ordinal), '') AS ordinal,
                   CASE WHEN COUNT(DISTINCT {emar_dose}) <= 1
                        THEN MAX({emar_dose}) FILTER (WHERE isfinite({emar_dose}) AND {emar_dose} >= 0)
                   END AS mg
            FROM emar_admin e JOIN emar_detail d USING (subject_id, emar_id, emar_seq)
            WHERE NOT ({skipped})
            GROUP BY e.subject_id, e.emar_id, e.emar_seq, ordinal
        ),
        emar_doses AS (
            SELECT subject_id, emar_id, emar_seq, COALESCE(
                       MAX(mg) FILTER (WHERE ordinal IS NULL),
                       CASE WHEN COUNT(*) FILTER (WHERE ordinal IS NOT NULL)
                                      = COUNT(mg) FILTER (WHERE ordinal IS NOT NULL)
                                 OR SUM(mg) FILTER (WHERE ordinal IS NOT NULL) > {minimum}
                            THEN SUM(mg) FILTER (WHERE ordinal IS NOT NULL) END
                   ) AS mg
            FROM emar_ordinals GROUP BY subject_id, emar_id, emar_seq
        ),
        timed_emar AS (
            SELECT e.stay_id, BOOL_OR(e.charttime <= s.t0) AS before_t0,
                   BOOL_OR(d.mg IS NOT NULL AND e.charttime <= s.t0) AS dose_known
            FROM emar_admin e LEFT JOIN emar_doses d USING (subject_id, emar_id, emar_seq)
            JOIN covar_scope s ON s.stay_id = e.stay_id
            WHERE d.mg IS NULL OR d.mg > {minimum}
            GROUP BY e.stay_id
        ),
        timed_pyxis AS (
            SELECT s.stay_id, BOOL_OR(p.charttime <= s.t0) AS before_t0
            FROM pyxis p JOIN edstays ed ON p.stay_id = ed.stay_id AND p.subject_id = ed.subject_id
            JOIN covar_scope s ON s.subject_id = ed.subject_id AND s.hadm_id = ed.hadm_id
            WHERE p.charttime IS NOT NULL AND regexp_matches(p.name, {includes}, 'i')
              AND NOT regexp_matches(p.name, {excludes}, 'i')
              AND ({pyx_strength} IS NULL OR {pyx_strength} > {minimum})
            GROUP BY s.stay_id
        ),
        procedure_codes AS (
            SELECT s.stay_id,
                   BOOL_OR(TRY_CAST(p.chartdate AS DATE) <= CAST(s.t0 AS DATE)) AS before_t0,
                   BOOL_OR(TRY_CAST(p.chartdate AS DATE) = CAST(s.t0 AS DATE)) AS same_day,
                   BOOL_OR(TRY_CAST(p.chartdate AS DATE) > CAST(s.t0 AS DATE)) AS later_date
            FROM covar_scope s JOIN procedures_icd p USING (subject_id, hadm_id)
            WHERE {inpatient} GROUP BY s.stay_id
        ),
        external_codes AS (
            SELECT DISTINCT s.stay_id FROM covar_scope s JOIN diagnoses_icd d USING (subject_id, hadm_id)
            WHERE {external}
        ),
        pharmacy_codes AS (
            SELECT DISTINCT s.stay_id FROM {pharmacy} p JOIN covar_scope s USING (subject_id, hadm_id)
            WHERE TRY_CAST(p.entertime AS TIMESTAMP) <= s.t0
              AND regexp_matches(p.medication, {includes}, 'i') AND NOT regexp_matches(p.medication, {excludes}, 'i')
              AND ({pharm_strength} IS NULL OR {pharm_strength} > {minimum})
        )
        SELECT s.stay_id,
               COALESCE(e.before_t0, FALSE) AS thrombolysis_emar,
               COALESCE(y.before_t0, FALSE) AS thrombolysis_pyxis,
               COALESCE(c.before_t0, FALSE) AS thrombolysis_icd,
               COALESCE(c.same_day, FALSE) AS thrombolysis_icd_same_day,
               COALESCE(c.later_date, FALSE) AS thrombolysis_icd_later,
               e.stay_id IS NULL AND y.stay_id IS NULL AND thrombolysis_icd_same_day
                   AS thrombolysis_icd_only_same_day,
               CASE WHEN e.stay_id IS NOT NULL OR y.stay_id IS NOT NULL
                    THEN thrombolysis_emar OR thrombolysis_pyxis ELSE thrombolysis_icd END
                   AS thrombolysis_in_hospital,
               NOT thrombolysis_in_hospital AND p.stay_id IS NOT NULL
                    AND e.stay_id IS NULL AND y.stay_id IS NULL AS thrombolysis_pharmacy_unconfirmed,
               thrombolysis_in_hospital AND NOT COALESCE(e.dose_known, FALSE) AS thrombolysis_dose_missing,
               b.stay_id IS NOT NULL AS thrombolysis_outside_icd,
               COALESCE(txt.outside_thrombolysis, FALSE) AS thrombolysis_outside_note,
               thrombolysis_outside_icd OR thrombolysis_outside_note AS thrombolysis_outside
        FROM covar_scope s LEFT JOIN timed_emar e USING (stay_id) LEFT JOIN timed_pyxis y USING (stay_id)
        LEFT JOIN procedure_codes c USING (stay_id) LEFT JOIN external_codes b USING (stay_id)
        LEFT JOIN pharmacy_codes p USING (stay_id)
        LEFT JOIN note_features txt ON txt.stay_id = s.stay_id AND txt.subject_id = s.subject_id
                                   AND txt.hadm_id = s.hadm_id AND s.era_role <> 'replication'
    """)
    thrombolysis_reports(ctx, db, spec)


def thrombectomy_rows(ctx, db, settings):
    spec = settings["thrombectomy"]
    if not spec.get("icd9_codes") or not spec.get("icd10_regex") or spec.get("same_day_rule") != "include":
        raise StepError("取栓代码与日期口径配置不完整。")
    terms = literals(str(code).replace(".", "") for code in spec["icd9_codes"])
    pattern = sql_literal(spec["icd10_regex"])
    match = f"""((p.icd_version = 9 AND normalized IN ({terms})) OR
                 (p.icd_version = 10 AND regexp_full_match(normalized, {pattern})))"""
    bind_sources(ctx, db, parquet=(("hosp", "d_icd_procedures"),))
    db.execute(f"""
        CREATE TEMP TABLE covar_thrombectomy_events AS
        WITH procedures AS (
            SELECT subject_id, hadm_id, icd_version, icd_code, TRY_CAST(chartdate AS DATE) AS chartdate,
                   REPLACE(UPPER(TRIM(icd_code)), '.', '') AS normalized
            FROM procedures_icd
        )
        SELECT s.stay_id, s.era_role, p.icd_version, p.icd_code,
               CASE WHEN p.chartdate < CAST(s.t0 AS DATE) THEN 'before'
                    WHEN p.chartdate = CAST(s.t0 AS DATE) THEN 'same_day'
                    WHEN p.chartdate > CAST(s.t0 AS DATE) THEN 'later'
                    ELSE 'unknown' END AS timing
        FROM covar_scope s JOIN procedures p USING (subject_id, hadm_id)
        WHERE {match}
    """)
    rows = db.execute("""
        SELECT e.era_role, e.icd_version, e.icd_code, LEFT(d.long_title, ?) AS description, e.timing,
               COUNT(DISTINCT e.stay_id) AS n
        FROM covar_thrombectomy_events e LEFT JOIN d_icd_procedures d USING (icd_version, icd_code)
        GROUP BY ALL ORDER BY ALL
    """, [ctx.config["privacy"]["max_value_chars"]]).fetchall()
    ctx.write_csv(ctx.aggregate("thrombectomy_codes"),
        ("era_role", "icd_version", "icd_code", "description", "timing", "patients"),
        ((*row[:-1], ctx.mask(row[-1])) for row in rows))
    db.execute("""
        CREATE TEMP TABLE covar_thrombectomy AS
        SELECT s.stay_id, CASE WHEN BOOL_OR(e.timing IN ('before', 'same_day')) THEN TRUE
                               WHEN BOOL_OR(e.timing = 'unknown') THEN NULL ELSE FALSE END AS thrombectomy,
               COALESCE(BOOL_OR(e.timing = 'same_day'), FALSE) AS thrombectomy_same_day,
               COALESCE(BOOL_OR(e.timing = 'later'), FALSE) AS thrombectomy_later
        FROM covar_scope s LEFT JOIN covar_thrombectomy_events e USING (stay_id) GROUP BY s.stay_id
    """)
    timing_counts = db.execute("""
        SELECT s.era_role, COUNT(*) FILTER (WHERE thrombectomy_same_day),
               COUNT(*) FILTER (WHERE thrombectomy_later)
        FROM covar_thrombectomy JOIN covar_scope s USING (stay_id)
        GROUP BY s.era_role ORDER BY s.era_role
    """).fetchall()
    ctx.details.extend(
        f"{role} 年代组取栓与 t0 同日者 {ctx.mask(same_day)} 人，有较晚操作日期者 {ctx.mask(later)} 人。"
        for role, same_day, later in timing_counts
    )


def elixhauser_rows(ctx, db, settings):
    spec = settings["elixhauser"]
    if spec.get("diagnosis_scope") != "index_admission" or not spec.get("mapping_csv"):
        raise StepError("Elixhauser 的编码资源和本次住院诊断口径尚未确认。")
    mapping = (ctx.paths["root"] / spec["mapping_csv"]).resolve()
    if not mapping.is_relative_to(ctx.paths["root"]) or not mapping.is_file():
        raise StepError("缺少项目中的已核对 Elixhauser 编码表。")
    weights = spec.get("weights") or {}
    hierarchy = spec.get("hierarchy")
    excluded = spec.get("excluded_categories")
    sensitivity_excluded = spec.get("sensitivity_excluded_categories")
    if not weights or not isinstance(hierarchy, dict) or not all(
        isinstance(value, list) and value for value in (excluded, sensitivity_excluded)
    ):
        raise StepError("Elixhauser 的权重、类别层级或排除规则不完整。")
    db.execute("""
        CREATE TEMP TABLE elix_map AS
        SELECT icd_version, UPPER(TRIM(prefix)) AS prefix, category
        FROM read_csv(?, header=true, auto_detect=false,
             columns={'icd_version':'INTEGER', 'prefix':'VARCHAR', 'category':'VARCHAR'})
    """, [str(mapping)])
    versions, categories, invalid = db.execute("""
        SELECT COUNT(DISTINCT icd_version), COUNT(DISTINCT category),
               COUNT(*) FILTER (WHERE icd_version NOT IN (9, 10) OR icd_version IS NULL
                    OR prefix IS NULL OR NOT regexp_full_match(prefix, '[A-Z0-9]+'))
        FROM elix_map
    """).fetchone()
    mapped_categories = {row[0] for row in db.execute("SELECT DISTINCT category FROM elix_map").fetchall()}
    if (
        versions != 2 or not categories or invalid
        or set(weights) != mapped_categories or not set(sensitivity_excluded) <= set(excluded) <= mapped_categories
        or any(type(weight) is not int for weight in weights.values())
        or any(weak not in weights or strong not in weights for weak, strong in hierarchy.items())
    ):
        raise StepError("Elixhauser 编码表或 van Walraven 类别权重未通过完整性核验。")
    weighted = ", ".join(f"({sql_literal(name)}, {weight})" for name, weight in weights.items())
    hierarchy_filter = " AND ".join(
        f"NOT (m.category = {sql_literal(weak)} AND EXISTS "
        f"(SELECT 1 FROM matches p WHERE p.stay_id = m.stay_id AND p.category = {sql_literal(strong)}))"
        for weak, strong in hierarchy.items()
    ) or "TRUE"
    full_filter = f"m.category NOT IN ({literals(excluded)})"
    sensitivity_filter = f"m.category NOT IN ({literals(sensitivity_excluded)})"
    db.execute(f"""
        CREATE TEMP TABLE covar_elixhauser AS
        WITH weights(category, points) AS (VALUES {weighted}),
        diagnoses AS (
            SELECT s.stay_id, d.icd_version, REPLACE(UPPER(TRIM(d.icd_code)), '.', '') AS code
            FROM covar_scope s JOIN diagnoses_icd d USING (subject_id, hadm_id)
        ),
        matches AS (
            SELECT DISTINCT d.stay_id, m.category FROM diagnoses d
            JOIN elix_map m ON d.icd_version = m.icd_version AND starts_with(d.code, m.prefix)
        ),
        scores AS (
            SELECT m.stay_id, SUM(w.points) FILTER (WHERE {full_filter})::INTEGER AS main_score,
                   SUM(w.points) FILTER (WHERE {sensitivity_filter})::INTEGER AS sensitivity_score
            FROM matches m JOIN weights w USING (category)
            WHERE {hierarchy_filter} GROUP BY m.stay_id
        )
        SELECT s.stay_id, CASE WHEN EXISTS (SELECT 1 FROM diagnoses d WHERE d.stay_id = s.stay_id)
                               THEN COALESCE(x.main_score, 0) END AS elixhauser_vw,
               CASE WHEN EXISTS (SELECT 1 FROM diagnoses d WHERE d.stay_id = s.stay_id)
                    THEN COALESCE(x.sensitivity_score, 0) END AS elixhauser_vw_sensitivity
        FROM covar_scope s LEFT JOIN scores x USING (stay_id)
    """)


def make_features(db, settings):
    race_groups = settings["race_regex_groups"]
    if not isinstance(race_groups, dict) or any(not pattern for pattern in race_groups.values()):
        raise StepError("种族大类缺少确认的类别与匹配规则。")
    group_cases = " ".join(
        f"WHEN regexp_matches(a.race, {sql_literal(pattern)}, 'i') THEN {sql_literal(group)}"
        for group, pattern in race_groups.items()
    )
    severity_cases = []
    for source in ("walk", "adl"):
        levels = settings["premorbid_levels"].get(source)
        if not levels or set(levels.values()) != {0, 1, 2}:
            raise StepError("病前功能有序等级的步行或日常生活映射无效。")
        clauses = " ".join(f"WHEN {sql_literal(label)} THEN {level}" for label, level in levels.items())
        severity_cases.append(f"CASE txt.premorbid_{source} {clauses} END")
    severity = f"GREATEST({', '.join(severity_cases)})"
    db.execute(f"""
        CREATE TEMP TABLE covariate_nodes AS
        SELECT p.subject_id, p.hadm_id, p.stay_id, p.era_role, p.admission_era, p.stroke_type,
               p.t0, p.node_time, p.is_baseline,
               g.gcs, g.gcs_eye, g.gcs_motor, g.gcs_verbal, g.gcs_verbal_ett,
               p.rass, p.rass_eye_score, p.rass_fallback_used, p.map, p.hr, p.spo2, p.rr, p.fio2, p.peep,
               r.invasive_ventilation, p.vasopressor, p.evd_state, p.stability_status
        FROM covar_points p JOIN covar_gcs g USING (stay_id, node_time)
        JOIN covar_support r USING (stay_id, node_time)
    """)
    db.execute(f"""
        CREATE TEMP TABLE baseline_local AS
        SELECT s.subject_id, s.hadm_id, s.stay_id, s.era_role, s.admission_era, s.stroke_type, s.t0,
               s.age_at_admission, NULLIF(TRIM(p.gender), '') AS gender,
               CASE {group_cases} ELSE 'unknown' END AS race_group, NULLIF(TRIM(a.insurance), '') AS insurance,
               NULLIF(TRIM(a.marital_status), '') AS marital_status, NULLIF(TRIM(a.language), '') AS language,
               s.admission_location, s.careunit_group,
               DATE_DIFF('microsecond', s.admittime, s.t0) / 3600000000.0 AS admission_to_t0_hours,
               s.outside_hospital_transfer, the.thrombolysis_in_hospital,
               the.thrombolysis_outside, ect.thrombectomy, ect.thrombectomy_same_day, ect.thrombectomy_later,
               the.thrombolysis_emar, the.thrombolysis_icd, the.thrombolysis_pyxis,
               the.thrombolysis_icd_same_day, the.thrombolysis_icd_only_same_day,
               the.thrombolysis_icd_later, the.thrombolysis_dose_missing,
               the.thrombolysis_pharmacy_unconfirmed, the.thrombolysis_outside_icd,
               the.thrombolysis_outside_note,
               n.gcs, n.gcs_eye, n.gcs_motor, n.gcs_verbal, n.gcs_verbal_ett, neuro.limb_strength_min,
               neuro.limb_strength_observed_count, n.rass, n.rass_eye_score, n.rass_fallback_used,
               neuro.cam_icu_positive, neuro.cam_icu_status,
               n.invasive_ventilation, n.vasopressor, n.map, n.hr, n.spo2, n.rr, n.fio2, n.peep,
               CASE WHEN n.evd_state IN ('none', 'removed') THEN FALSE
                    WHEN n.evd_state IN ('open', 'clamped', 'unknown') THEN TRUE END AS evd_in_place,
               n.evd_state, neuro.icp_monitored,
               h.prior_invasive_ventilation, h.prior_vasopressor, h.prior_evd,
               proc.pt_consult, proc.ot_consult, proc.dnr_dni, proc.dnr_dni_status,
               ex.elixhauser_vw, ex.elixhauser_vw_sensitivity,
               txt.nihss, txt.nihss IS NULL AS nihss_missing,
               txt.premorbid_walk, txt.premorbid_adl, txt.premorbid_residence, txt.premorbid_dependency,
               {severity} AS premorbid_function_severity,
               premorbid_function_severity IS NULL AS premorbid_function_missing,
               txt.in_hospital_stroke_keyword, txt.has_discharge_note,
               txt.ich_ivh, txt.ich_infratentorial, txt.ich_hematoma_volume_ml AS ich_hematoma_ml
        FROM covar_scope s JOIN covariate_nodes n USING ({KEY})
        JOIN admissions a USING (subject_id, hadm_id) JOIN patients p USING (subject_id)
        LEFT JOIN note_features txt ON s.subject_id = txt.subject_id AND s.hadm_id = txt.hadm_id
                                   AND s.stay_id = txt.stay_id AND s.era_role <> 'replication'
        JOIN covar_neuro neuro ON neuro.stay_id = s.stay_id
        JOIN covar_prior_support h ON h.stay_id = s.stay_id
        JOIN covar_process proc ON proc.stay_id = s.stay_id
        JOIN covar_thrombolysis the ON the.stay_id = s.stay_id
        JOIN covar_thrombectomy ect ON ect.stay_id = s.stay_id
        JOIN covar_elixhauser ex ON ex.stay_id = s.stay_id
        WHERE n.is_baseline
    """)
    db.execute(f"""
        CREATE TEMP TABLE tv_local AS
        SELECT {KEY}, era_role, admission_era, stroke_type, t0, node_time, {", ".join(TV_FIELDS)}
        FROM covariate_nodes WHERE era_role IN ({literals(ANALYSIS_ROLES)})
    """)


def missingness_rows(ctx, db, scope, table, fields):
    unavailable = {
        field: f"({sql_identifier(field)} IS NULL OR {sql_identifier(field)} = 'undocumented')"
        if field in ("premorbid_walk", "premorbid_adl", "premorbid_residence")
        else f"{sql_identifier(field)} IS NULL"
        for field in fields
    }
    unavailable["gcs_observed_or_ett"] = "gcs_eye IS NULL OR gcs_motor IS NULL OR (gcs_verbal IS NULL AND NOT COALESCE(gcs_verbal_ett, FALSE))"
    unavailable["rass_or_eye"] = "rass IS NULL AND rass_eye_score IS NULL"
    stats = ", ".join(f"COUNT(*) FILTER (WHERE ({rule}))" for rule in unavailable.values())
    grouped = db.execute(f"""
        SELECT stroke_type, era_role, COUNT(*) AS n, {stats}
        FROM {sql_identifier(table)} GROUP BY stroke_type, era_role ORDER BY stroke_type, era_role
    """).fetchall()
    threshold = ctx.config["privacy"]["min_cell"]
    for stroke_type, era_role, total, *counts in grouped:
        for field, missing in zip(unavailable, counts):
            excluded = ((era_role == "replication" and field in TEXT_FIELDS and field != "thrombolysis_outside")
                        or (stroke_type != "ich" and field.startswith("ich_")))
            if excluded:
                yield (scope, stroke_type, era_role, field, "不适用", "", "", "")
            else:
                hidden = missing < threshold or total - missing < threshold
                displayed = "已遮盖" if missing >= threshold and total - missing < threshold else ctx.mask(missing)
                yield (scope, stroke_type, era_role, field, "已计算", ctx.mask(total),
                       displayed, "已遮盖" if hidden else f"{100 * missing / total:.2f}%")


def action(ctx):
    settings = confirmed_methods(ctx)
    with ctx.connect() as db:
        scope_rows(ctx, db)
        neuro_rows(ctx, db, settings)
        support_rows(ctx, db)
        process_rows(db, settings, ctx)
        seconds = ctx.config["task_01"]["conversion"]["heartbeat_seconds"]
        with progress_heartbeat(ctx, "3.2 结构化溶栓来源核对", monotonic(), seconds):
            thrombolysis_rows(ctx, db, settings)
        thrombectomy_rows(ctx, db, settings)
        elixhauser_rows(ctx, db, settings)
        make_features(db, settings)
        scope_count, baseline_count, baseline_unique, tv_count, tv_unique = db.execute("""
            SELECT (SELECT COUNT(*) FROM covar_scope),
                   (SELECT COUNT(*) FROM baseline_local),
                   (SELECT COUNT(DISTINCT stay_id) FROM baseline_local),
                   (SELECT COUNT(*) FROM tv_local),
                   (SELECT COUNT(DISTINCT (stay_id, node_time)) FROM tv_local)
        """).fetchone()
        if scope_count != baseline_count or baseline_count != baseline_unique or tv_count != tv_unique:
            raise StepError("结构化基线或逐节点协变量未通过行数和唯一性核验。")
        rows = list(missingness_rows(ctx, db, "baseline", "baseline_local", BASELINE_FIELDS))
        rows.extend(missingness_rows(ctx, db, "time_varying", "tv_local", TV_FIELDS))
        ctx.copy_parquet(db, "SELECT * FROM baseline_local", ctx.derived("baseline_covariates"))
        ctx.copy_parquet(db, "SELECT * FROM tv_local", ctx.derived("tv_covariates"))
    ctx.write_csv(ctx.aggregate("covariate_missingness"),
                  ("scope", "stroke_type", "era_role", "variable", "status", "total", "missing", "missing_pct"), rows)
    ctx.details.extend([
        f"形成基线协变量 {ctx.mask(baseline_count)} 例及逐节点时变协变量 {ctx.mask(tv_count)} 行。",
        "时变协变量取各节点开始时的记录，覆盖宽限期与暂缓窗口。节点状态使用可观测活动条件。",
        "日期平移使真实星期无法恢复，已移除周末协变量。",
        "本院溶栓优先采用 eMAR 或急诊 Pyxis 时间，单有程序 ICD 时按日期处理。结构化来源与给药剂量缺失分别汇总。",
        "Elixhauser 使用本次住院完整 ICD 编码。档案不提供各诊断编码发生时间，部分诊断可能形成于住院病程。",
    ])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-only", action="store_true")
    if parser.parse_args().inventory_only:
        return run_step(Path(__file__).name, "3.2 候选结构化来源核对", inventory)
    return run_step(Path(__file__).name, "3.2 结构化协变量", action)


if __name__ == "__main__":
    raise SystemExit(main())

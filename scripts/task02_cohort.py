"""Shared local cohort construction for TASK_02 aggregate audits and persistence."""

import re

from task02_common import StepError, sql_literal


ELIGIBLE_ERA_ROLES = ("primary", "replication", "sensitivity")
ERA_ROLE_LABELS = {
    "primary": "主分析",
    "replication": "时间外重复",
    "sensitivity": "敏感性分析",
    "excluded": "方案排除",
}

FLOW = (
    ("admissions", "全部住院", "TRUE"),
    ("adult", "达到成人年龄标准", "adult_eligible"),
    ("principal_stroke", "主诊断为缺血性卒中或脑出血", "stroke_type IS NOT NULL"),
    ("exclude_sah", "排除 SAH", "NOT has_sah"),
    ("exclude_trauma", "排除外伤性颅内损伤", "NOT has_trauma"),
    ("exclude_tumor", "排除脑肿瘤", "NOT has_tumor"),
    ("first_icu", "按已确认口径选择首次 ICU", "stay_id IS NOT NULL"),
    ("icu_within_window", "在规定时间内进入 ICU", "icu_in_window"),
    ("careunit", "首个护理单元符合纳入规则", "careunit_group IS NOT NULL"),
    ("admission_source", "排除指定入院来源", "NOT excluded_admission_source"),
    (
        "era", "纳入主分析、时间外重复及敏感性分析年代",
        "era_role IN (" + ", ".join(map(sql_literal, ELIGIBLE_ERA_ROLES)) + ")",
    ),
)

COHORT_COLUMNS = """
    subject_id, hadm_id, stay_id, stroke_type, age_at_admission,
    approx_admission_year, admission_era, era_role, first_careunit, last_careunit,
    careunit_group, admittime, dischtime, deathtime, intime, outtime,
    admission_type, admission_location, outside_hospital_transfer, periprocedural_review,
    hospital_onset_flag
"""


def value_matches(expression, values):
    if not values:
        return "FALSE"
    literals = ", ".join(sql_literal(value.strip().upper()) for value in values)
    return f"COALESCE(UPPER(TRIM({expression})) IN ({literals}), FALSE)"


def icd_matches(settings):
    conditions = []
    for version, key in ((9, "icd9_prefix"), (10, "icd10_prefix")):
        normalized = [str(prefix).strip().upper().replace(".", "") for prefix in settings[key]]
        if any(re.fullmatch(r"[A-Z0-9]+", prefix) is None for prefix in normalized):
            raise StepError("卒中 ICD 前缀配置无效。")
        if normalized:
            code = "REPLACE(UPPER(TRIM(icd_code)), '.', '')"
            starts = " OR ".join(
                f"STARTS_WITH({code}, {sql_literal(prefix)})" for prefix in normalized
            )
            conditions.append(f"(icd_version = {version} AND ({starts}))")
    return "(" + " OR ".join(conditions) + ")" if conditions else "FALSE"


def validated_settings(config):
    cohort = config["cohort"]
    constraints = {
        "first_icu_scope": {"first_observed", "first_in_eligible_admission"},
        "age_rule": {"anchor_age", "age_at_admission"},
        "sah_scope": {"any_diagnosis", "principal_only"},
        "hospital_onset_flag_rule": {"structural"},
    }
    missing = [key for key, choices in constraints.items() if cohort.get(key) not in choices]
    exceptions = cohort.get("icd_exclusion_exceptions", {})
    code_lists = {
        "icd_trauma": cohort.get("icd_trauma"),
        "icd_tumor": cohort.get("icd_tumor"),
        "icd_exclusion_exceptions.trauma": exceptions.get("trauma"),
    }
    missing.extend(
        key for key, value in code_lists.items()
        if not isinstance(value, dict) or {"icd9_prefix", "icd10_prefix"}.difference(value)
    )
    if not cohort.get("hospital_onset_admission_types"):
        missing.append("hospital_onset_admission_types")
    if missing:
        raise StepError(f"队列方法学配置有待研究者确认（{', '.join(missing)}）。")
    return cohort


def bind_cohort_sources(ctx, db):
    for module, table in (
        ("hosp", "admissions"), ("hosp", "patients"),
        ("hosp", "diagnoses_icd"), ("icu", "icustays"),
    ):
        ctx.bind_parquet(db, table, ctx.parquet(module, table))
    ctx.bind_parquet(db, "admission_eras", ctx.derived("admission_eras"))


def cumulative_filters():
    predicates = []
    for key, label, condition in FLOW:
        predicates.append(f"({condition})")
        yield key, label, " AND ".join(predicates)


def make_cohort(ctx, db):
    """Create temporary local cohort and eligibility views without fetching records."""
    settings = validated_settings(ctx.config)
    bind_cohort_sources(ctx, db)
    configured_eras = set(included_eras(ctx.config)) | {
        (era, "excluded") for era in ctx.config["eras"]["excluded"]
    }
    derived_eras = db.execute("""
        SELECT DISTINCT admission_era, era_role FROM admission_eras WHERE era_role IS NOT NULL
    """).fetchall()
    if not configured_eras.issuperset(derived_eras):
        raise StepError("本地住院年代角色与配置不一致，请先刷新住院年代文件。")

    principal_seq = int(settings["principal_dx_seq_num"])
    sah = icd_matches(settings["icd_sah_exclude"])
    if settings["sah_scope"] == "principal_only":
        sah = f"(seq_num = {principal_seq} AND {sah})"
    ischemic = icd_matches(settings["icd_ischemic"])
    hemorrhage = icd_matches(settings["icd_ich"])
    trauma = icd_matches(settings["icd_trauma"])
    trauma_exception = icd_matches(settings["icd_exclusion_exceptions"]["trauma"])
    tumor = icd_matches(settings["icd_tumor"])
    db.execute(f"""
        CREATE TEMP TABLE stroke_diagnosis_flags AS
        SELECT subject_id, hadm_id,
            BOOL_OR(seq_num = {principal_seq} AND {ischemic}) AS has_ischemic,
            BOOL_OR(seq_num = {principal_seq} AND {hemorrhage}) AS has_ich,
            BOOL_OR({sah}) AS has_sah,
            BOOL_OR(({trauma}) AND NOT ({trauma_exception})) AS has_trauma,
            BOOL_OR({tumor}) AS has_tumor
        FROM diagnoses_icd
        GROUP BY subject_id, hadm_id
    """)
    conflicting = db.execute("""
        SELECT COUNT(*) FROM stroke_diagnosis_flags WHERE has_ischemic AND has_ich
    """).fetchone()[0]
    if conflicting:
        raise StepError(f"同一住院存在冲突的卒中主诊断（{ctx.mask(conflicting)}）。")

    icu_partition = "subject_id" if settings["first_icu_scope"] == "first_observed" else (
        "subject_id, hadm_id"
    )
    age = "p.anchor_age"
    if settings["age_rule"] == "age_at_admission":
        age += " + YEAR(a.admittime) - p.anchor_year"
    flags = settings["flag_admission_locations"]
    excluded = value_matches("a.admission_location", settings["exclude_admission_locations"])
    transfer = value_matches("a.admission_location", flags["outside_hospital_transfer"])
    periop = value_matches("a.admission_location", flags["periprocedural_review"])
    likely_in_hospital = value_matches("a.admission_type", settings["hospital_onset_admission_types"])
    true_icu = value_matches("i.first_careunit", settings["careunits_true_icu"])
    intermediate = value_matches("i.first_careunit", settings["careunits_intermediate"])
    icu_hours = int(settings["icu_within_hours_of_admission"])
    minimum_age = int(settings["min_age"])

    db.execute(f"""
        CREATE TEMP TABLE cohort_eligibility AS
        WITH first_icu AS (
            SELECT subject_id, hadm_id, stay_id, intime, outtime, first_careunit, last_careunit
            FROM icustays
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY {icu_partition} ORDER BY intime NULLS LAST, stay_id
            ) = 1
        )
        SELECT a.subject_id, a.hadm_id, i.stay_id,
               CASE WHEN d.has_ischemic THEN 'ischemic' WHEN d.has_ich THEN 'ich' END AS stroke_type,
               CAST({age} AS INTEGER) AS age_at_admission,
               COALESCE(age_at_admission >= {minimum_age}, FALSE) AS adult_eligible,
               e.approx_admission_year, e.admission_era, e.era_role,
               i.first_careunit, i.last_careunit,
               CASE WHEN {true_icu} THEN 'true_icu'
                    WHEN {intermediate} THEN LOWER(REPLACE(TRIM(i.first_careunit), ' ', '_'))
               END AS careunit_group,
               a.admittime, a.dischtime, a.deathtime, i.intime, i.outtime,
               a.admission_type, a.admission_location,
               COALESCE(i.intime >= a.admittime
                        AND i.intime <= a.admittime + INTERVAL {icu_hours} HOUR, FALSE) AS icu_in_window,
               {excluded} AS excluded_admission_source,
               {transfer} AS outside_hospital_transfer,
               {periop} AS periprocedural_review,
               ({likely_in_hospital} OR {periop}) AS hospital_onset_flag,
               COALESCE(d.has_sah, FALSE) AS has_sah,
               COALESCE(d.has_trauma, FALSE) AS has_trauma,
               COALESCE(d.has_tumor, FALSE) AS has_tumor
        FROM admissions a
        LEFT JOIN patients p USING (subject_id)
        LEFT JOIN admission_eras e USING (subject_id, hadm_id)
        LEFT JOIN stroke_diagnosis_flags d USING (subject_id, hadm_id)
        LEFT JOIN first_icu i USING (subject_id, hadm_id)
    """)
    admission_count, eligibility_count, duplicate_count = db.execute("""
        SELECT (SELECT COUNT(*) FROM admissions),
               COUNT(*), COUNT(*) - COUNT(DISTINCT hadm_id)
        FROM cohort_eligibility
    """).fetchone()
    if admission_count != eligibility_count or duplicate_count:
        raise StepError("队列输入的住院键未通过完整性和唯一性校验。")

    filters = list(cumulative_filters())
    db.execute(f"""
        CREATE TEMP TABLE cohort_final AS
        SELECT {COHORT_COLUMNS}
        FROM cohort_eligibility
        WHERE {filters[-1][2]}
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY subject_id ORDER BY admittime, intime, hadm_id, stay_id
        ) = 1
    """)
    count, patients, admissions, stays = db.execute("""
        SELECT COUNT(*), COUNT(DISTINCT subject_id), COUNT(DISTINCT hadm_id), COUNT(DISTINCT stay_id)
        FROM cohort_final
    """).fetchone()
    if not count or len({count, patients, admissions, stays}) != 1:
        raise StepError("入选队列为空，或住院、ICU 及患者键未通过唯一性校验。")
    return count


def write_flow(ctx, db, cohort_count):
    filters = list(cumulative_filters())
    expressions = ", ".join(
        f"COUNT(*) FILTER (WHERE {condition}), COUNT(DISTINCT subject_id) FILTER (WHERE {condition})"
        for _, _, condition in filters
    )
    counts = db.execute(f"SELECT {expressions} FROM cohort_eligibility").fetchone()
    stage_counts = list(zip(counts[::2], counts[1::2]))
    stage_counts.append((cohort_count, cohort_count))
    descriptions = [(key, label) for key, label, _ in filters] + [
        ("one_per_patient", "每人保留一次符合条件的住院"),
    ]
    rows = []
    previous = None
    for (key, label), (admissions, patients) in zip(descriptions, stage_counts):
        admissions_excluded = previous[0] - admissions if previous else None
        patients_excluded = previous[1] - patients if previous else None
        rows.append((
            key, label, ctx.mask(admissions), ctx.mask(patients),
            ctx.mask(admissions_excluded) if previous else "",
            ctx.mask(patients_excluded) if previous else "",
        ))
        previous = (admissions, patients)
    ctx.write_csv(
        ctx.aggregate("flow"),
        ("step", "description", "admissions_remaining", "patients_remaining",
         "admissions_excluded", "patients_excluded"),
        rows,
    )
    era_breakdown(ctx, db)


def outcome_rows(ctx, db):
    definition = ctx.config["outcome_definition"]
    classifications = ("adverse", "favorable", "unknown")
    levels = [value.strip().upper() for name in classifications for value in definition[name]]
    if len(levels) != len(set(levels)):
        raise StepError("出院去向分类配置存在重复取值。")
    clauses = {name: value_matches("a.discharge_location", definition[name]) for name in classifications}
    results = db.execute(f"""
        SELECT CASE WHEN a.hospital_expire_flag = 1 OR {clauses['adverse']} THEN 'adverse'
                    WHEN {clauses['favorable']} THEN 'favorable'
                    WHEN a.discharge_location IS NULL OR {clauses['unknown']} THEN 'unknown'
               END AS disposition, COUNT(*) AS n
        FROM cohort_final c
        JOIN admissions a USING (subject_id, hadm_id)
        GROUP BY disposition
    """).fetchall()
    counts = dict(results)
    if None in counts:
        raise StepError(f"队列总体出院去向有未配置的分类（{ctx.mask(counts[None])}）。")
    return [(name, ctx.mask(counts.get(name, 0))) for name in classifications]


def percentage(ctx, numerator, denominator):
    threshold = ctx.config["privacy"]["min_cell"]
    if denominator < threshold or numerator < threshold:
        return f"<{threshold}"
    return f"{100 * numerator / denominator:.2f}%"


def cohort_aggregates(ctx, *, include_outcomes=True):
    with ctx.connect() as db:
        cohort_count = make_cohort(ctx, db)
        for table in ("discharge", "radiology"):
            ctx.bind_parquet(db, f"note_{table}", ctx.parquet("note", table))
        composition = db.execute("""
            SELECT careunit_group, stroke_type, admission_era, era_role, COUNT(*) AS n
            FROM cohort_final
            GROUP BY careunit_group, stroke_type, admission_era, era_role
            ORDER BY admission_era, careunit_group, stroke_type
        """).fetchall()
        notes = db.execute("""
            WITH linked AS (
                SELECT admission_era, era_role,
                       EXISTS (SELECT 1 FROM note_discharge n WHERE n.hadm_id = c.hadm_id
                               AND n.subject_id = c.subject_id) AS has_discharge,
                       EXISTS (SELECT 1 FROM note_radiology n WHERE n.hadm_id = c.hadm_id
                               AND n.subject_id = c.subject_id) AS has_radiology
                FROM cohort_final c
            )
            SELECT admission_era, era_role, COUNT(*) AS n,
                   COUNT(*) FILTER (WHERE has_discharge),
                   COUNT(*) FILTER (WHERE has_radiology)
            FROM linked
            GROUP BY admission_era, era_role
            ORDER BY admission_era
        """).fetchall()
        flags = db.execute("""
            SELECT admission_era, era_role, COUNT(*) FILTER (WHERE outside_hospital_transfer),
                   COUNT(*) FILTER (WHERE periprocedural_review),
                   COUNT(*) FILTER (WHERE hospital_onset_flag)
            FROM cohort_final
            GROUP BY admission_era, era_role
        """).fetchall()
        outcomes = outcome_rows(ctx, db) if include_outcomes else None
        era_breakdown(ctx, db)

    ctx.write_csv(
        ctx.aggregate("cohort_counts"),
        ("careunit_group", "stroke_type", "admission_era", "era_role", "n"),
        composition_rows(ctx, composition),
    )
    note_counts = {(era, role): (n, discharge, radiology) for era, role, n, discharge, radiology in notes}
    ctx.write_csv(
        ctx.aggregate("note_coverage"),
        ("admission_era", "era_role", "n", "discharge_n", "discharge_pct", "radiology_n", "radiology_pct"),
        (
            (era, role, ctx.mask(total), ctx.mask(discharge), percentage(ctx, discharge, total),
             ctx.mask(radiology), percentage(ctx, radiology, total))
            for era, role in included_eras(ctx.config)
            for total, discharge, radiology in [note_counts.get((era, role), (0, 0, 0))]
        ),
    )
    if outcomes is not None:
        ctx.write_csv(ctx.aggregate("outcome_totals"), ("disposition", "n"), outcomes)
    flag_counts = {(era, role): tuple(values) for era, role, *values in flags}
    flag_names = ("outside_hospital_transfer", "periprocedural_review", "hospital_onset_flag")
    ctx.write_csv(
        ctx.aggregate("admission_flags"), ("flag", "admission_era", "era_role", "patients"),
        (
            (flag, era, role, ctx.mask(n))
            for era, role in included_eras(ctx.config)
            for flag, n in zip(
                flag_names, flag_counts.get((era, role), (0, 0, 0))
            )
        ),
    )
    ctx.details.extend([
        f"队列盘点覆盖 {ctx.mask(cohort_count)} 人，已输出首个护理单元、卒中类型及年代构成。",
        "出院小结与影像报告覆盖按年代统计。",
        "已分别汇总外院转入、围手术期入院来源和可能院内或围手术期卒中的结构化标记。",
    ])
    if include_outcomes:
        ctx.details.append("出院去向仅按三类输出全队列总体计数。")
    else:
        ctx.details.append("本轮刷新限于队列与设计诊断，保持结局盲态。")


def included_eras(config):
    return sorted(
        (era, role) for role in ELIGIBLE_ERA_ROLES for era in config["eras"][role]
    )


def era_breakdown(ctx, db):
    counts = dict(db.execute("SELECT era_role, COUNT(*) FROM cohort_final GROUP BY era_role").fetchall())
    breakdown = "、".join(
        f"{ERA_ROLE_LABELS[role]} {ctx.mask(counts.get(role, 0))} 人"
        for role in ELIGIBLE_ERA_ROLES
    )
    ctx.details.append(f"入选患者按年代角色分列为{breakdown}。")


def composition_rows(ctx, observed):
    counts = {tuple(row[:-1]): row[-1] for row in observed}
    groups = ["true_icu"] + [
        unit.strip().lower().replace(" ", "_")
        for unit in ctx.config["cohort"]["careunits_intermediate"]
    ]
    for era, role in included_eras(ctx.config):
        for group in groups:
            for stroke in ("ischemic", "ich"):
                key = (group, stroke, era, role)
                yield (*key, ctx.mask(counts.get(key, 0)))

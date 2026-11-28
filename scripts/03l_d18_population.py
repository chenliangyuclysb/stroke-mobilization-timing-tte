"""Rebuild the design population under D18 and the D21 withdrawal of text exclusions."""

import csv
from fractions import Fraction
from importlib import import_module
from pathlib import Path

from task03_common import StepError, run_step, sql_identifier


ROLES = ("primary", "replication")
DESCRIPTORS = ("stroke_type", "gender", "careunit_group", "invasive_ventilation")
NUMERIC_DESCRIPTORS = ("age_at_admission", "gcs_motor", "limb_strength_min", "elixhauser_vw")
EXCLUSION_REASONS = (
    "invasive_ventilation", "low_motor_score", "both", "insufficient_baseline",
)
IDENTIFIERS = "subject_id, hadm_id, stay_id"


def settings(ctx):
    rules = ctx.task["eligibility"].get("d18") or {}
    if (
        rules.get("require_no_invasive_ventilation") is not True
        or rules.get("min_gcs_motor") != 5
        or rules.get("withdraw_text_premorbid_exclusion") is not True
        or ctx.task["eligibility"].get("exclude_in_hospital_keyword_phase1") is not True
    ):
        raise StepError("D18、D21 与阶段一院内卒中排除规则尚未配齐。")
    return rules


def d7_decisions(ctx, db):
    minimum = Fraction(str(ctx.task["eligibility"]["evd_known_status_min"]))
    if not 0 <= minimum <= 1:
        raise StepError("D7 判定阈值无效。")
    counts = db.execute("""
        SELECT era_role, COUNT(*) FILTER (WHERE present_nodes > 0), COUNT(*) FILTER (
            WHERE present_nodes > 0 AND known_nodes = present_nodes
        )
        FROM candidate_population
        WHERE era_role IN ('primary', 'replication') GROUP BY era_role
    """).fetchall()
    decisions = {}
    for role, participants, known in counts:
        if not 0 <= known <= participants:
            raise StepError("D7 引流汇总未通过分母核验。")
        if not participants:
            decisions[role] = "no_at_risk"
        else:
            decisions[role] = "retain" if Fraction(known, participants) >= minimum else "exclude"
    if set(decisions) != set(ROLES):
        raise StepError("无法复核主分析和时间外重复年代的 D7 判定。")

    published = ctx.aggregate("drainage_coverage")
    if not published.is_file():
        raise StepError("缺少纠正后的 D7 引流判定汇总。")
    with published.open(encoding="utf-8-sig", newline="") as stream:
        recorded = [
            (row["era_role"], row["decision"])
            for row in csv.DictReader(stream)
            if row["denominator_definition"] == "index_cohort"
            and row["metric"] == "all_present_nodes_known"
        ]
    if len(recorded) != len(ROLES) or dict(recorded) != decisions:
        raise StepError("复核的 D7 判定与已有纠正汇总不一致。")
    return decisions


def build_population(ctx, db, rules, decisions):
    ctx.bind_parquet(db, "d18_baseline", ctx.derived("baseline_covariates_d21"))
    db.execute("CREATE TEMP TABLE d18_drainage_rules(era_role VARCHAR, exclude_drainage BOOLEAN)")
    db.executemany(
        "INSERT INTO d18_drainage_rules VALUES (?, ?)",
        [(role, decision == "exclude") for role, decision in decisions.items()],
    )
    db.execute(f"""
        CREATE TEMP TABLE population_d18_rows AS
        SELECT p.*, b.gender, b.careunit_group, b.invasive_ventilation, b.gcs_motor,
               b.age_at_admission, b.limb_strength_min, b.elixhauser_vw,
               b.stay_id IS NOT NULL AND b.t0 IS NOT DISTINCT FROM p.t0
                  AND b.stroke_type IS NOT DISTINCT FROM p.stroke_type
                  AND b.era_role IS NOT DISTINCT FROM p.era_role AS baseline_matches,
               CASE
                   WHEN p.era_role NOT IN ('primary', 'replication') THEN 'sensitivity_index'
                   WHEN p.era_role = 'primary' AND p.onset_keyword THEN 'in_hospital_stroke_keyword'
                   WHEN d.exclude_drainage AND p.present_nodes > 0 THEN 'drainage_excluded'
                   WHEN b.invasive_ventilation IS FALSE AND b.gcs_motor >= {rules['min_gcs_motor']}
                       THEN 'included'
                   ELSE 'd18_excluded'
               END AS population_status,
               CASE
                   WHEN b.invasive_ventilation IS TRUE AND b.gcs_motor < {rules['min_gcs_motor']} THEN 'both'
                   WHEN b.invasive_ventilation IS TRUE THEN 'invasive_ventilation'
                   WHEN b.gcs_motor < {rules['min_gcs_motor']} THEN 'low_motor_score'
                   WHEN b.invasive_ventilation IS NULL OR b.gcs_motor IS NULL THEN 'insufficient_baseline'
               END AS d18_exclusion_reason
        FROM candidate_population p LEFT JOIN d18_drainage_rules d USING (era_role)
        LEFT JOIN d18_baseline b ON b.subject_id = p.subject_id AND b.hadm_id = p.hadm_id
                                  AND b.stay_id = p.stay_id
        WHERE p.t0 IS NOT NULL
    """)
    malformed = db.execute("""
        SELECT COUNT(*) - COUNT(DISTINCT stay_id), COUNT(*) FILTER (
            WHERE era_role IN ('primary', 'replication') AND NOT baseline_matches
        ), COUNT(*) FILTER (WHERE population_status = 'd18_excluded' AND d18_exclusion_reason IS NULL)
        FROM population_d18_rows
    """).fetchone()
    if any(malformed):
        raise StepError("D18 的索引键、t0 基线或排除依据未通过完整性核验。")


def counts_for_flow(ctx, db, decisions):
    counts = {
        (role, status): (n, restored)
        for role, status, n, restored in db.execute("""
            SELECT era_role, population_status, COUNT(*), COUNT(*) FILTER (WHERE dependency)
            FROM population_d18_rows GROUP BY era_role, population_status
        """).fetchall()
    }
    rows = []
    for role in (*ROLES, "sensitivity"):
        initial = sum(n for (group, _), (n, _) in counts.items() if role == group)
        rows.append((role, "index_t0", ctx.mask(initial), "", "", "已核验"))
        if role == "sensitivity":
            continue
        remaining = initial
        steps = []
        if role == "primary":
            restored = sum(value for (group, _), (_, value) in counts.items() if role == group)
            rows.append((
                role, "withdraw_premorbid_text_exclusion", ctx.mask(remaining), "",
                ctx.mask(restored), "已撤销",
            ))
            steps.append(("in_hospital_stroke_keyword", "in_hospital_stroke_keyword", "阶段一暂定"))
        steps.extend((
            ("drainage_excluded", "drainage_excluded", decisions[role]),
            ("d18_no_invasive_gcs_motor", "d18_excluded", "已执行"),
        ))
        for step, state, description in steps:
            removed = counts.get((role, state), (0, 0))[0]
            remaining -= removed
            rows.append((role, step, ctx.mask(remaining), ctx.mask(removed), "", description))
        if remaining != counts.get((role, "included"), (0, 0))[0]:
            raise StepError("D18 流程计数与最终人群不一致。")
    return rows, counts


def category_frequency(ctx, n, denominator):
    threshold = ctx.config["privacy"]["min_cell"]
    if n < threshold or denominator < threshold:
        return ctx.mask(n), ctx.mask(denominator), "已遮盖"
    if denominator - n < threshold:
        return "已遮盖", ctx.mask(denominator), "已遮盖"
    return ctx.mask(n), ctx.mask(denominator), f"{n / denominator:.2%}"


def excluded_descriptions(ctx, db):
    db.execute("""
        CREATE TEMP VIEW baseline_excluded_d18 AS
        SELECT era_role, stroke_type, gender, careunit_group, invasive_ventilation,
               age_at_admission, gcs_motor, limb_strength_min, elixhauser_vw, d18_exclusion_reason
        FROM population_d18_rows WHERE population_status = 'd18_excluded'
    """)
    totals = dict(db.execute("""
        SELECT era_role, COUNT(*) FROM baseline_excluded_d18 GROUP BY era_role
    """).fetchall())
    for role in ROLES:
        yield (role, "total", "excluded_d18", "", ctx.mask(totals.get(role, 0)), "", "", "", "", "")
    raw_reasons = {
        (role, label): n for role, label, n in db.execute("""
            SELECT era_role, d18_exclusion_reason, COUNT(*)
            FROM baseline_excluded_d18 GROUP BY era_role, d18_exclusion_reason
        """).fetchall()
    }
    for role in ROLES:
        for reason in EXCLUSION_REASONS:
            n, denom, rate = category_frequency(ctx, raw_reasons.get((role, reason), 0), totals.get(role, 0))
            yield (role, "reason", "d18_exclusion_reason", reason, n, denom, rate, "", "", "")
    threshold = ctx.config["privacy"]["min_cell"]
    max_chars = ctx.config["privacy"]["max_value_chars"]
    for variable in DESCRIPTORS:
        identifier = sql_identifier(variable)
        categories = db.execute(f"""
            WITH levels AS (
                SELECT era_role, coalesce(left(nullif(trim({identifier}::VARCHAR), ''), ?), '(缺失)')
                    AS category, COUNT(*) AS n
                FROM baseline_excluded_d18 GROUP BY ALL
            )
            SELECT era_role, CASE WHEN n < ? THEN ? ELSE category END AS label,
                   SUM(n)::BIGINT
            FROM levels GROUP BY era_role, label ORDER BY era_role, label
        """, [max_chars, threshold, f"其他(<{threshold})"]).fetchall()
        for role, label, count in categories:
            n, denom, rate = category_frequency(ctx, count, totals[role])
            yield (role, "categorical", variable, label, n, denom, rate, "", "", "")
    for variable in NUMERIC_DESCRIPTORS:
        identifier = sql_identifier(variable)
        numeric = db.execute(f"""
            SELECT era_role, COUNT({identifier}), quantile_cont({identifier}, 0.25),
                   median({identifier}), quantile_cont({identifier}, 0.75)
            FROM baseline_excluded_d18 GROUP BY era_role ORDER BY era_role
        """).fetchall()
        for role, observed, q1, median, q3 in numeric:
            numerator, denominator, proportion = category_frequency(ctx, observed, totals[role])
            quantiles = tuple(f"{value:.2f}" for value in (q1, median, q3)) if observed >= threshold else ("",) * 3
            yield (role, "numeric", variable, "observed", numerator, denominator, proportion, *quantiles)


def prepare_population(ctx, db):
    rules = settings(ctx)
    if not ctx.derived("baseline_covariates_d21").is_file():
        raise StepError("缺少 D21 的结构化基线协变量文件。")
    population = import_module("03f_population")
    for name in ("cohort", "exposure", "note_features"):
        ctx.bind_parquet(db, name, ctx.derived(name))
    population.drainage_nodes(ctx, db, normalize_status_ties=True)
    population.people_rows(db)
    decisions = d7_decisions(ctx, db)
    build_population(ctx, db, rules, decisions)
    return rules, decisions


def review_candidate_view(ctx, db):
    """Expose otherwise eligible primary D18 candidates before D3 adjudication."""
    rules, _ = prepare_population(ctx, db)
    db.execute(f"""
        CREATE TEMP TABLE d22_review_candidates AS
        SELECT {IDENTIFIERS}
        FROM population_d18_rows p JOIN d18_drainage_rules d USING (era_role)
        WHERE p.era_role = 'primary' AND p.baseline_matches
          AND (NOT d.exclude_drainage OR p.present_nodes = 0)
          AND p.invasive_ventilation IS FALSE AND p.gcs_motor >= {rules['min_gcs_motor']}
    """)
    ctx.bind_parquet(db, "d22_comparison_population", ctx.derived("analysis_population_d18"))
    mismatch, = db.execute(f"""
        WITH pre_d3_clear AS (
            SELECT {IDENTIFIERS}
            FROM d22_review_candidates JOIN candidate_population USING ({IDENTIFIERS})
            WHERE NOT onset_keyword
        ), finalized AS (
            SELECT {IDENTIFIERS}
            FROM d22_comparison_population WHERE era_role = 'primary'
        )
        SELECT count(*) FROM (
            (SELECT * FROM pre_d3_clear EXCEPT SELECT * FROM finalized)
            UNION ALL
            (SELECT * FROM finalized EXCEPT SELECT * FROM pre_d3_clear)
        )
    """).fetchone()
    if mismatch:
        raise StepError("D22 候选范围应用 D3 后与 D18 的主分析人群不一致。")


def action(ctx):
    with ctx.connect() as db:
        rules, decisions = prepare_population(ctx, db)
        flow_rows, counts = counts_for_flow(ctx, db, decisions)
        excluded_rows = list(excluded_descriptions(ctx, db))
        actual = ctx.copy_parquet(db, f"""
            SELECT {IDENTIFIERS}, stroke_type, era_role, t0,
                   present_nodes > 0 AS d7_drainage_present,
                   known_nodes < present_nodes AS d7_drainage_unknown
            FROM population_d18_rows WHERE population_status = 'included'
        """, ctx.derived("analysis_population_d18"))
        if actual != sum(counts.get((role, "included"), (0, 0))[0] for role in ROLES):
            raise StepError("D18 人群文件的记录数与流程不一致。")
    ctx.write_csv(
        ctx.aggregate("flow_d18"),
        ("era_role", "step", "patients_remaining", "patients_excluded", "patients_restored", "status"),
        flow_rows,
    )
    ctx.write_csv(
        ctx.aggregate("excluded_d18"),
        ("era_role", "section", "variable", "level", "n", "denominator", "proportion", "q1", "median", "q3"),
        excluded_rows,
    )
    ctx.details.extend([
        "D21 撤销以文本病前依赖排除患者。主分析仍暂按 D3 排除院内发病关键词阳性，两个年代仍应用已纠正的 D7。",
        f"D18 保留 t0 时明确无有创通气、GCS 运动分至少 {rules['min_gcs_motor']} 分者。证据不足的病例单列。",
        "排除描述限于基线，保持结局盲态。",
    ])
    for role in ROLES:
        included = counts.get((role, "included"), (0, 0))[0]
        excluded = counts.get((role, "d18_excluded"), (0, 0))[0]
        ctx.details.append(f"{role} 年代组最终纳入 {ctx.mask(included)} 人，D18 新排除 {ctx.mask(excluded)} 人。")


if __name__ == "__main__":
    raise SystemExit(run_step(Path(__file__).name, "D18 目标人群与后续流程", action))

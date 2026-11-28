"""Reconstruct first recorded out-of-bed activity in the local ICU observation window."""

from pathlib import Path

from task02_cohort import ELIGIBLE_ERA_ROLES, ERA_ROLE_LABELS, included_eras
from task02_common import StepError, run_step, sql_identifier


EXPOSURE_COUNT_CLASSES = (
    "within_early_horizon",
    "between_horizons",
    "late_no_oob_complete",
    "late_no_oob_gaps",
    "early_exit_or_death_without_oob",
    "later_exit_or_death_without_oob",
)
BRANCHES = (
    ("标准判定", "is_t0", "exposure_local", "exposure", "exposure_counts"),
    ("严格 RASS 判定", "is_t0_strict", "exposure_local_strict", "exposure_strict", "exposure_counts_strict"),
)


def confirmed_timing(ctx):
    timing = ctx.task.get("exposure_timing") or {}
    approved_boundaries = {
        "activity_at_t0": "exclude",
        "activity_at_end": "mobilization_first",
        "early_boundary": "preceding",
        "late_boundary": "preceding",
    }
    different = [key for key, value in approved_boundaries.items() if timing.get(key) != value]
    if different:
        raise StepError(f"离床时间分类配置与已确认口径不一致（{', '.join(different)}）。")
    early = timing.get("early_hours")
    late = timing.get("late_hours")
    block = ctx.config["time_grid"]["block_hours"]
    if (
        any(type(value) is not int for value in (early, late, block))
        or not 0 < early < late or not 0 < block <= late or late % block
    ):
        raise StepError("离床时间窗或 JH-HLM 分段时长配置无效。")
    return timing


def verify_t0(ctx, db):
    invalid = db.execute("""
        SELECT COUNT(*)
        FROM exposure_t0 g
        LEFT JOIN cohort c USING (subject_id, hadm_id, stay_id)
        WHERE c.stay_id IS NULL OR g.t0_count <> 1 OR g.t0 IS NULL
           OR g.observation_end IS NULL
           OR g.t0 < c.intime OR g.t0 > g.observation_end
           OR g.observation_end IS DISTINCT FROM LEAST(c.outtime, c.deathtime, c.dischtime)
    """).fetchone()[0]
    if invalid:
        raise StepError(f"时间零点与队列观察边界的本地核验未通过（{ctx.mask(invalid)}）。")


def build_exposure(ctx, db, timing, t0_column="is_t0", output_table="exposure_local"):
    definition = ctx.config["exposure"]
    itemids = definition["jhhlm_itemids"]
    minimum = definition["jhhlm_oob_min"]
    valid_range = definition.get("jhhlm_valid_range")
    if (
        not isinstance(valid_range, list) or len(valid_range) != 2
        or any(type(level) is not int for level in valid_range)
    ):
        raise StepError("JH-HLM 有效等级范围配置无效。")
    lowest, highest = valid_range
    if (
        not itemids or any(type(itemid) is not int or itemid <= 0 for itemid in itemids)
        or definition["mobility_goal_itemid"] in itemids or type(minimum) is not int
        or not 0 < lowest < minimum <= highest
    ):
        raise StepError("JH-HLM 离床条目或阈值配置无效。")
    selected_ids = ", ".join(map(str, itemids))
    block_hours = ctx.config["time_grid"]["block_hours"]
    block_count = timing["late_hours"] // block_hours
    block_microseconds = block_hours * 60 * 60 * 1_000_000

    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE exposure_t0 AS
        SELECT subject_id, hadm_id, stay_id, MIN(node_time) AS t0,
               MIN(observation_end) AS observation_end, COUNT(*) AS t0_count
        FROM activity_grid
        WHERE {sql_identifier(t0_column)}
        GROUP BY subject_id, hadm_id, stay_id
    """)
    verify_t0(ctx, db)
    db.execute(f"""
        CREATE TEMP TABLE {sql_identifier(output_table)} AS
        WITH grid_flags AS (
            SELECT subject_id, hadm_id, stay_id, BOOL_OR(evd_unknown_any_node) AS evd_unknown_any_node
            FROM activity_grid
            GROUP BY subject_id, hadm_id, stay_id
        ),
        index_stays AS (
            SELECT c.subject_id, c.hadm_id, c.stay_id, c.stroke_type, c.admission_era, c.era_role,
                   g.t0, c.outtime AS icu_outtime, c.deathtime, g.observation_end,
                   g.t0 + INTERVAL {timing['early_hours']} HOUR AS early_horizon,
                   g.t0 + INTERVAL {timing['late_hours']} HOUR AS late_horizon,
                   COALESCE(f.evd_unknown_any_node, FALSE) AS evd_unknown_any_node
            FROM cohort c
            LEFT JOIN exposure_t0 g USING (subject_id, hadm_id, stay_id)
            LEFT JOIN grid_flags f USING (subject_id, hadm_id, stay_id)
        ),
        jhhlm AS (
            SELECT i.subject_id, i.hadm_id, i.stay_id, i.t0, i.late_horizon, e.charttime,
                   TRY_CAST(REGEXP_EXTRACT(TRIM(e.value), '^([0-9]+)', 1) AS INTEGER) AS level
            FROM index_stays i
            JOIN chart_items e USING (subject_id, hadm_id, stay_id)
            WHERE e.itemid IN ({selected_ids})
              AND e.charttime > i.t0
              AND (e.charttime < i.observation_end OR
                   (e.charttime = i.observation_end AND e.charttime = i.icu_outtime))
        ),
        mobilization AS (
            SELECT subject_id, hadm_id, stay_id,
                   MIN(charttime) FILTER (WHERE level >= {minimum}) AS first_oob_time,
                   COUNT(DISTINCT (DATE_DIFF('microsecond', t0, charttime) - 1) // {block_microseconds})
                       FILTER (WHERE charttime <= late_horizon) AS valid_jhhlm_blocks
            FROM jhhlm
            WHERE level BETWEEN {lowest} AND {highest}
            GROUP BY subject_id, hadm_id, stay_id
        ),
        classified AS (
            SELECT i.*, m.first_oob_time,
                   COALESCE(m.valid_jhhlm_blocks, 0) AS valid_jhhlm_blocks,
                   CASE WHEN t0 IS NULL THEN 'no_t0'
                        WHEN first_oob_time <= early_horizon THEN 'within_early_horizon'
                        WHEN first_oob_time <= late_horizon THEN 'between_horizons'
                        WHEN observation_end >= late_horizon AND valid_jhhlm_blocks = {block_count}
                             THEN 'late_no_oob_complete'
                        WHEN observation_end >= late_horizon THEN 'late_no_oob_gaps'
                        WHEN observation_end <= early_horizon THEN 'early_exit_or_death_without_oob'
                        ELSE 'later_exit_or_death_without_oob'
                   END AS exposure_class
            FROM index_stays i
            LEFT JOIN mobilization m USING (subject_id, hadm_id, stay_id)
        )
        SELECT subject_id, hadm_id, stay_id, stroke_type, admission_era, era_role,
               t0, first_oob_time, icu_outtime, deathtime, observation_end, valid_jhhlm_blocks,
               evd_unknown_any_node, exposure_class,
               CASE WHEN exposure_class = 'within_early_horizon' THEN 'within_24h'
                    WHEN exposure_class = 'early_exit_or_death_without_oob'
                         THEN 'icu_exit_or_death_within_24h'
                    WHEN exposure_class IN ('between_horizons', 'late_no_oob_complete',
                         'late_no_oob_gaps', 'later_exit_or_death_without_oob')
                         THEN 'later_or_not_mobilized'
               END AS review_stratum
        FROM classified
    """)


def exposure_counts(ctx, db, timing, output_table="exposure_local"):
    early, late = timing["early_hours"], timing["late_hours"]
    labels = dict(zip(EXPOSURE_COUNT_CLASSES, (
        f"{early} h 内离床",
        f"{early}–{late} h 离床",
        f"≥{late} h 未离床且记录完整",
        f"≥{late} h 未离床但有记录缺口",
        f"{early} h 内转出或死亡且未离床",
        f"{early}–{late} h 转出或死亡且未离床",
    )))
    placeholders = ", ".join("?" for _ in EXPOSURE_COUNT_CLASSES)
    counts = db.execute(
        f"""
        SELECT stroke_type, admission_era, era_role, exposure_class, COUNT(*) AS n
        FROM {sql_identifier(output_table)}
        WHERE exposure_class IN ({placeholders})
        GROUP BY stroke_type, admission_era, era_role, exposure_class
        """,
        list(EXPOSURE_COUNT_CLASSES),
    ).fetchall()
    values = {tuple(row[:-1]): row[-1] for row in counts}
    for era, role in included_eras(ctx.config):
        for stroke in ("ischemic", "ich"):
            for category in EXPOSURE_COUNT_CLASSES:
                key = (stroke, era, role, category)
                yield (*key, labels[category], ctx.mask(values.get(key, 0)))


def action(ctx):
    timing = confirmed_timing(ctx)
    reports = {}
    with ctx.connect() as db:
        for key, name in (("cohort", "cohort"), ("grid", "activity_grid"), ("chart_items", "chart_items")):
            ctx.bind_parquet(db, name, ctx.derived(key))
        for name, t0_flag, table, _, aggregate_key in BRANCHES:
            build_exposure(ctx, db, timing, t0_flag, table)
            cohort_size, exposure_size, patients, admissions, stays = db.execute(f"""
                SELECT (SELECT COUNT(*) FROM cohort), COUNT(*), COUNT(DISTINCT subject_id),
                       COUNT(DISTINCT hadm_id), COUNT(DISTINCT stay_id)
                FROM {sql_identifier(table)}
            """).fetchone()
            if len({cohort_size, exposure_size, patients, admissions, stays}) != 1 or not cohort_size:
                raise StepError(f"{name}的离床记录与队列的本地行数或唯一性校验失败。")
            reports[aggregate_key] = list(exposure_counts(ctx, db, timing, table))
        inconsistent = db.execute("""
            SELECT COUNT(*)
            FROM exposure_local_strict s JOIN exposure_local d USING (subject_id, hadm_id, stay_id)
            WHERE s.t0 IS NOT NULL AND (d.t0 IS NULL OR s.t0 < d.t0)
        """).fetchone()[0]
        if inconsistent:
            raise StepError(f"严格 RASS 的时间零点未通过子集及时间顺序核验（{ctx.mask(inconsistent)}）。")

        for name, _, table, derived_key, _ in BRANCHES:
            ctx.copy_parquet(db, f"SELECT * FROM {sql_identifier(table)}", ctx.derived(derived_key))
            counts = dict(db.execute(f"""
                SELECT era_role, COUNT(t0) FROM {sql_identifier(table)} GROUP BY era_role
            """).fetchall())
            displayed = "、".join(
                f"{ERA_ROLE_LABELS[role]} {ctx.mask(counts.get(role, 0))} 人"
                for role in ELIGIBLE_ERA_ROLES
            )
            ctx.details.append(f"{name}的时间零点按年代角色分列为{displayed}。")
    for aggregate_key, counts in reports.items():
        ctx.write_csv(
            ctx.aggregate(aggregate_key),
            ("stroke_type", "admission_era", "era_role", "exposure_class", "description", "patients"),
            counts,
        )
    ctx.details.extend([
        "分别按标准及严格 RASS 的时间零点提取首次 ICU 离床。与 ICU 转出同刻的离床仍计入。",
        "已核验严格 RASS 的时间零点均存在对应的标准时间零点，且未提前。",
        f"离床时间恰为 {timing['late_hours']} 小时计入第二个窗口。同刻观察结束且无离床归入达到该时长的类别。",
        "随访达到规定时长且无离床记录者，依据各右闭时间段是否均有有效 JH-HLM 记录区分记录完整与缺口。",
        "随访较早结束且无离床记录者按转出或死亡合并分类。汇总仅显示合并类别。",
    ])


if __name__ == "__main__":
    raise SystemExit(run_step(Path(__file__).name, "2.3 离床暴露", action))

"""Local structured inputs for D29 safety endpoint adjudication."""

from dataclasses import dataclass

import pandas as pd

from task03_common import StepError, sql_literal
from task04_d29_endpoints import _binary_results, _effect_table, _register_population


SAFETY_NAMES = {
    "gcs_decline": "ICU 内记录到的 GCS 下降至少 2 分",
    "new_ventilation": "ICU 内新启用有创机械通气",
    "new_pressors": "ICU 内新启用或重启升压药",
    "death": "72 小时内死亡（含院外）",
}


@dataclass(frozen=True)
class SafetyInputs:
    """Internal patient-level facts. Never log, display or serialize these frames."""

    patients: pd.DataFrame
    icu_spells: pd.DataFrame
    gcs: pd.DataFrame
    ventilation: pd.DataFrame
    pressors: pd.DataFrame
    hospital_deaths: pd.DataFrame


def _sql_values(values):
    return ", ".join(sql_literal(value) for value in values)


def _normalized_in(expression, values):
    if not values:
        return "FALSE"
    return f"COALESCE(lower(trim({expression})) IN ({_sql_values(v.strip().lower() for v in values)}), FALSE)"


def _prepare_scope(ctx, db, baseline, hours):
    _register_population(ctx, db, baseline)
    ctx.bind_parquet(db, "safety_stays", ctx.parquet("icu", "icustays"))
    db.execute(f"""
        CREATE TEMP VIEW safety_case AS
        SELECT position, subject_id, hadm_id, stay_id AS index_stay_id, t0,
               t0 + INTERVAL {hours} HOUR AS window_end, admittime, dischtime, deathtime, dod, death_flag
        FROM d29_index
    """)
    db.execute("""
        CREATE TEMP TABLE safety_icu AS
        SELECT c.position, s.stay_id, s.subject_id, s.hadm_id,
               s.stay_id = c.index_stay_id AS index_stay, s.intime, s.outtime, c.t0, c.window_end
        FROM safety_case c JOIN safety_stays s USING (subject_id)
        WHERE (s.stay_id = c.index_stay_id AND s.hadm_id = c.hadm_id)
           OR (s.intime <= c.window_end AND s.outtime > c.t0 AND s.stay_id <> c.index_stay_id)
    """)
    checks, = db.execute("""
        SELECT count(*) FILTER (WHERE index_stay AND intime <= t0 AND outtime >= t0),
               count(*) - count(DISTINCT (position, stay_id)),
               count(*) FILTER (WHERE intime IS NULL OR outtime IS NULL OR outtime <= intime)
        FROM safety_icu
    """).fetchall()
    valid_index, duplicate_spells, invalid_boundaries = checks
    if valid_index != len(baseline) or duplicate_spells or invalid_boundaries:
        raise StepError("D29 安全性结局的 ICU 时段与锁定的基线不一致。")


def _gcs_records(ctx, db, baseline, rules, decline):
    columns = ("gcs_eye", "gcs_motor", "gcs_verbal", "gcs_verbal_ett")
    absent = set(columns).difference(baseline.columns)
    if absent:
        raise StepError("D29 安全性结局缺少已确认的基线 GCS 组分。")
    baseline_gcs = baseline.loc[:, list(columns)].reset_index(drop=True).rename_axis("position").reset_index()
    db.register("safety_gcs_at_t0", baseline_gcs)
    ctx.bind_parquet(db, "safety_charts", ctx.derived("chart_items"))
    eye, verbal, motor = (int(itemid) for itemid in ctx.config["items"]["gcs"])
    ett = _normalized_in("e.value", rules["gcs_ett_values"])
    value = "coalesce(e.valuenum, try_cast(regexp_extract(trim(e.value), '^[0-9]+', 0) AS INTEGER))"
    return db.execute(f"""
        WITH parsed AS (
            SELECT i.position, i.stay_id, i.index_stay, e.charttime, e.itemid,
                   CASE WHEN e.itemid = {verbal} AND {ett} THEN 0
                        WHEN {value} = trunc({value}) AND (
                          (e.itemid = {eye} AND {value} BETWEEN 1 AND 4)
                       OR (e.itemid = {verbal} AND {value} BETWEEN 1 AND 5)
                       OR (e.itemid = {motor} AND {value} BETWEEN 1 AND 6)) THEN {value} END AS score
            FROM safety_charts e JOIN safety_icu i USING (subject_id, hadm_id, stay_id)
            WHERE e.itemid IN ({eye}, {verbal}, {motor}) AND e.charttime > i.t0
              AND e.charttime BETWEEN i.intime AND least(i.outtime, i.window_end)
        ), components AS (
            SELECT position, stay_id, index_stay, charttime, itemid,
                   CASE WHEN count(score) = count(*) AND min(score) = max(score) THEN min(score) END AS score
            FROM parsed GROUP BY ALL
        ), assessments AS (
            SELECT position, stay_id, index_stay, charttime,
                   max(score) FILTER (WHERE itemid = {eye}) AS eye,
                   max(score) FILTER (WHERE itemid = {verbal}) AS verbal,
                   max(score) FILTER (WHERE itemid = {motor}) AS motor
            FROM components GROUP BY ALL
        ), comparable AS (
            SELECT a.*, CASE
                WHEN a.eye IS NULL OR a.motor IS NULL OR a.verbal IS NULL THEN NULL
                WHEN b.gcs_verbal_ett OR a.verbal = 0 THEN b.gcs_eye + b.gcs_motor - a.eye - a.motor
                ELSE b.gcs_eye + b.gcs_motor + b.gcs_verbal - a.eye - a.motor - a.verbal END AS score_drop
            FROM assessments a JOIN safety_gcs_at_t0 b USING (position)
        )
        SELECT position, stay_id, index_stay, charttime, score_drop, score_drop >= {decline} AS decline
        FROM comparable ORDER BY position, charttime, stay_id
    """).fetchdf()


def _intervention_records(ctx, db, rules, ventilation_itemid, *, pressors):
    if pressors:
        table = "inputevents"
        mappings = tuple((int(itemid), drug) for drug, spec in rules["vasopressor_drugs"].items()
                         for itemid in spec["itemids"])
        continuous = _normalized_in("e.ordercategorydescription", rules["vasopressor_continuous_categories"])
        ignored = _normalized_in("e.statusdescription", rules["vasopressor_ignore_status"])
        valid = (f"AND {continuous} AND NOT ({ignored}) AND (e.rate IS NULL OR (isfinite(e.rate) AND e.rate > 0)) "
                 "AND e.endtime IS DISTINCT FROM e.starttime")
        rate_known = "isfinite(e.rate) AND e.rate > 0"
    else:
        table = "procedureevents"
        mappings = ((ventilation_itemid, "invasive_ventilation"),)
        valid = ""
        rate_known = "TRUE"
    if not mappings or len({item for item, _ in mappings}) != len(mappings):
        raise StepError("D29 安全性结局缺少唯一的结构化治疗条目映射。")
    values = ", ".join(f"({item}, {sql_literal(drug)})" for item, drug in mappings)
    ctx.bind_parquet(db, "safety_therapy", ctx.parquet("icu", table))
    return db.execute(f"""
        WITH items(itemid, therapy) AS (VALUES {values})
        SELECT i.position, i.stay_id, i.index_stay, m.therapy, e.starttime, e.endtime,
               i.outtime AS stay_end, e.starttime > i.t0 AS starts_after_t0,
               coalesce({rate_known}, FALSE) AS recorded_positive_rate
        FROM safety_therapy e JOIN safety_icu i USING (subject_id, hadm_id, stay_id)
        JOIN items m USING (itemid)
        WHERE e.starttime IS NOT NULL AND e.starttime <= least(i.window_end, i.outtime)
          AND e.starttime >= i.intime {valid}
        ORDER BY i.position, e.starttime, i.stay_id, m.therapy, e.endtime
    """).fetchdf()


def _hospital_death_records(db, options):
    death_code = sql_literal(options["secondary_components"]["hospital_death"])
    return db.execute(f"""
        SELECT c.position, a.admittime, a.dischtime, a.deathtime
        FROM safety_case c JOIN d29_admissions a USING (subject_id)
        WHERE (a.deathtime IS NOT NULL OR a.hospital_expire_flag = 1
               OR upper(trim(a.discharge_location)) = {death_code})
          AND a.admittime < CAST(c.window_end AS DATE) + INTERVAL 1 DAY
          AND (a.dischtime >= CAST(c.t0 AS DATE) OR a.dischtime IS NULL OR a.deathtime >= CAST(c.t0 AS DATE))
        ORDER BY c.position, a.admittime
    """).fetchdf()


def safety_inputs(ctx, baseline):
    """Gather observations for both index and subsequent ICU stays without assigning outcomes."""
    options = ctx.config["task_04"]["d29"]["endpoints"]
    rules = ctx.config["task_02"]["grid_rules"]
    hours, decline = options["safety_hours"], options["gcs_drop"]
    ventilation_id = options.get("safety_ventilation_itemid")
    if (hours != 72 or decline != 2 or ventilation_id != 225792
            or ventilation_id not in rules["rass_fallback"]["invasive_ventilation_itemids"]):
        raise StepError("D30 安全性结局的观察时长、GCS 阈值或通气条目配置不一致。")
    with ctx.connect() as db:
        _prepare_scope(ctx, db, baseline, hours)
        patients = db.execute("""
            SELECT position, index_stay_id, t0, window_end, admittime, dischtime, deathtime, dod, death_flag
            FROM safety_case ORDER BY position
        """).fetchdf()
        icu_spells = db.execute("""
            SELECT position, stay_id, index_stay, intime, outtime
            FROM safety_icu ORDER BY position, intime, stay_id
        """).fetchdf()
        gcs = _gcs_records(ctx, db, baseline, rules, decline)
        ventilation = _intervention_records(ctx, db, rules, ventilation_id, pressors=False)
        pressors = _intervention_records(ctx, db, rules, ventilation_id, pressors=True)
        hospital_deaths = _hospital_death_records(db, options)
    return SafetyInputs(patients, icu_spells, gcs, ventilation, pressors, hospital_deaths)


def _mortality(case, records):
    times = records["deathtime"].dropna()
    if not times.empty:
        exact = times.min()
        if exact < case.t0:
            raise StepError("D30 院内死亡时刻早于基线。")
        return int(case.t0 < exact <= case.window_end), exact
    if not records.empty:
        return pd.NA, None
    if pd.isna(case.dod):
        return 0, None
    date = pd.Timestamp(case.dod).normalize()
    if date < case.t0.normalize():
        raise StepError("D30 院外死亡日期早于基线日期。")
    return int(date <= case.window_end.normalize()), None


def _observed_hours(spells, start, end):
    """Measure the union of the portions of ICU stays in the safety window."""
    elapsed = pd.Timedelta(0)
    previous_end = start
    for spell in spells.itertuples(index=False):
        entry, exit_ = max(start, spell.intime), min(end, spell.outtime)
        if exit_ > max(entry, previous_end):
            elapsed += exit_ - max(entry, previous_end)
        previous_end = max(previous_end, exit_)
    return elapsed / pd.Timedelta(hours=1)


def _new_pressors(records, start, end, gap):
    """Find an observed start of a drug or a restart after a verified gap."""
    uncertain = False
    for _, therapy in records.groupby("therapy", sort=False):
        possible_end = confirmed_end = None
        for onset, tied in therapy.groupby("starttime", sort=True):
            if onset > end:
                break
            if onset > start and (possible_end is None or onset > possible_end + gap):
                return 1
            if onset > start and (confirmed_end is None or onset > confirmed_end + gap):
                uncertain = True
            valid = tied.loc[tied["endtime"] > onset, "endtime"]
            known = valid.max() if len(valid) else None
            latest = known if known is not None else tied["stay_end"].max()
            possible_end = latest if possible_end is None else max(possible_end, latest)
            if known is not None:
                confirmed_end = known if confirmed_end is None else max(confirmed_end, known)
    return pd.NA if uncertain else 0


def classify_safety(facts, baseline, *, gap_minutes):
    """Apply the D30 safety definitions to structured observations in memory."""
    gap = pd.Timedelta(minutes=gap_minutes)
    collections = {
        name: {position: subset for position, subset in getattr(facts, name).groupby("position", sort=False)}
        for name in ("icu_spells", "gcs", "ventilation", "pressors", "hospital_deaths")
    }
    empty = {name: getattr(facts, name).iloc[0:0] for name in collections}
    rows, hours = [], []
    for case in facts.patients.itertuples(index=False):
        records = {key: groups.get(case.position, empty[key]) for key, groups in collections.items()}
        death, exact = _mortality(case, records["hospital_deaths"])
        end = min(exact, case.window_end) if exact is not None else case.window_end
        duration = _observed_hours(records["icu_spells"], case.t0, end)
        gcs = records["gcs"]
        gcs = gcs.loc[(gcs["charttime"] <= end) & gcs["decline"].notna(), "decline"]
        decline = int(gcs.any()) if len(gcs) or duration == 0 else pd.NA
        ventilation = records["ventilation"]
        new_ventilation = int((ventilation["starts_after_t0"] & ventilation["starttime"].le(end)).any())
        new_pressor = _new_pressors(records["pressors"], case.t0, end, gap)
        rows.append((decline, new_ventilation, new_pressor, death))
        hours.append(duration)
    if len(rows) != len(baseline):
        raise StepError("D30 安全性结局与已锁定的基线人数不一致。")
    outcomes = pd.DataFrame(rows, columns=tuple(SAFETY_NAMES), index=baseline.index, dtype="Float64")
    return outcomes, pd.Series(hours, index=baseline.index, dtype=float)


def safety(ctx, baseline, weights):
    """Fit D30 safety outcomes and return aggregate Markdown and result rows."""
    gap = ctx.d29["endpoints"].get("safety_pressor_gap_minutes")
    if gap != 30:
        raise StepError("D30 升压药间隔配置尚未确认。")
    outcomes, hours = classify_safety(safety_inputs(ctx, baseline), baseline, gap_minutes=gap)
    minimum = ctx.config["privacy"]["min_cell"]
    lines = ["| 策略 | ICU 观察小时数中位数 |", "|---|---:|"]
    for arm in ("A", "B"):
        sample = hours.reindex(weights[arm].index).dropna()
        median = f"{sample.median():.2f}" if len(sample) >= minimum else f"<{minimum}"
        lines.append(f"| {arm} | {median} |")
    lines.extend([
        "", "从 t0 后至 72 小时（含末时点）统计索引及再次入住 ICU 的结构化记录。"
        "观察小时为窗内 ICU 时段并集并在确切院内死亡时截止。非 ICU 时间不计入观察小时，"
        "不另记为未知或计入非死亡事件。ICU 有观察但缺少可比 GCS 时，该项未知。",
        "同一时刻 GCS 三项完整方可比较。基线或复测记录插管时，使用睁眼与运动分。"
        "有创通气使用指定的 225792 记录。升压药按药种，新增药种或停药超过 30 分钟后重启均计入。"
        "缺少结束记录且无法确认重启间隔时，该项未知。",
        "死亡独立于 ICU 时段判断。院内死亡采用确切时间，缺少时间时判为未知。"
        "院外死亡按记录日期判定，含 t0 后 72 小时所在日。",
    ])
    table, rows = _binary_results(ctx, baseline, weights, outcomes, SAFETY_NAMES)
    lines.extend(["", *table, "", *_effect_table(rows)])
    return lines, rows

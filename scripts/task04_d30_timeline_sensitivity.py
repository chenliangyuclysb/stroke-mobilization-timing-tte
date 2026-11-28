"""D30 time-zero and mobilization sensitivity branches using isolated local relations."""

from dataclasses import replace
from fractions import Fraction
from importlib import import_module
from time import monotonic

import pandas as pd

from task03_common import StepError, sql_identifier, sql_literal
from task04_d29_sensitivity import LABELS, SensitivityResult, evaluate
from task04_endpoint import _disposition_groups
from task04_weights import EXTRA_FIELDS, ROLE, design


KEYS = "subject_id, hadm_id, stay_id"
grid_builder = import_module("02b_time_grid")
exposure_builder = import_module("02c_exposure")
covariate_builder = import_module("03b_covariates")
population_builder = import_module("03f_population")
proxy_builder = import_module("03k_d21_covariates")


class _LocalInputs:
    """Reuse existing builders with connection-local sources and no report writes."""

    def __init__(self, ctx, relations=None, *, task02=False, mobility_threshold=None):
        self._ctx = ctx
        self._relations = {} if relations is None else relations
        self.details = []
        self.task = ctx.config["task_02"] if task02 else ctx.task
        self.config = ctx.config
        if mobility_threshold is not None:
            self.config = self.config | {"exposure": self.config["exposure"] | {"jhhlm_oob_min": mobility_threshold}}

    def __getattr__(self, key):
        return getattr(self._ctx, key)

    def bind_parquet(self, db, view, path):
        table = self._relations.get(view)
        if table is None:
            self._ctx.bind_parquet(db, view, path)
        else:
            _bind_view(db, view, table)

    def write_csv(self, *_args, **_kwargs):
        # The clinical builders have side effects for TASK_03 audit tables.
        # Retain their local checks and leave the original reports intact.
        pass


def _bind_view(db, view, source):
    db.execute(f"CREATE OR REPLACE TEMP VIEW {sql_identifier(view)} AS SELECT * FROM {sql_identifier(source)}")


def _charted_levels(ctx):
    item = ctx.config["exposure"]
    ids = item["jhhlm_itemids"]
    limits = item["jhhlm_valid_range"]
    if (not ids or any(type(value) is not int or value <= 0 for value in ids)
            or item["mobility_goal_itemid"] in ids or len(limits) != 2
            or any(type(value) is not int for value in limits) or not 0 < limits[0] < limits[1]):
        raise StepError("D30 的实际 JH-HLM 条目或有效等级配置无效。")
    return ", ".join(map(str, ids)), limits


def _threshold_grid(ctx, db, threshold):
    """Run the original mobility criterion at a new JH-HLM threshold."""
    task = _LocalInputs(ctx, task02=True, mobility_threshold=threshold)
    rules = grid_builder.require_rules(task)
    ids, (lowest, highest) = _charted_levels(task)
    if type(threshold) is not int or not lowest < threshold <= highest:
        raise StepError("D30 的重新判定离床等级无效。")
    db.execute(f"""
        CREATE TEMP TABLE grid_nodes AS
        SELECT g.stay_id, g.node_time, g.block_end, g.observation_end, c.admittime, c.intime
        FROM d30_grid_source g JOIN cohort c USING ({KEYS})
    """)
    # A bounded copy of the JH-HLM rows is the mobility portion of 02b's grid_chart.
    db.execute(f"""
        CREATE TEMP TABLE grid_chart AS
        WITH measures AS (
            SELECT e.stay_id, e.charttime, 'jhhlm' AS role,
                   try_cast(regexp_extract(trim(e.value), '^[0-9]+', 0) AS INTEGER) AS numeric_value
            FROM chart_items e JOIN cohort c USING ({KEYS})
            WHERE e.itemid IN ({ids}) AND e.charttime >= c.admittime
              AND (e.charttime < least(c.outtime, c.dischtime, c.deathtime)
                   OR (e.charttime = least(c.outtime, c.dischtime, c.deathtime) AND e.charttime = c.outtime))
        )
        SELECT * REPLACE (CASE WHEN numeric_value BETWEEN {lowest} AND {highest} THEN numeric_value END AS numeric_value)
        FROM measures
    """)
    grid_builder.mobilization_measures(task, db, rules)
    db.execute(f"""
        CREATE TEMP TABLE d30_grid AS
        WITH recalculated AS (
            SELECT g.* REPLACE (m.prior_mobilization AS prior_mobilization,
                                m.activity_measurements AS activity_measurements,
                                m.block_mobilized AS block_mobilized),
                   min(g.node_time) FILTER (WHERE NOT m.prior_mobilization AND g.stability_status = 'eligible')
                       OVER (PARTITION BY g.stay_id) AS variant_t0
            FROM d30_grid_source g JOIN cohort c USING ({KEYS})
            JOIN grid_activity m ON m.stay_id = g.stay_id AND m.node_time = g.node_time
        )
        SELECT * EXCLUDE (variant_t0) REPLACE (
            coalesce(node_time = variant_t0, FALSE) AS is_t0,
            CASE WHEN block_mobilized THEN 'mobilized'
                 WHEN stability_status = 'not_eligible' THEN 'not_eligible'
                 WHEN stability_status = 'unknown' OR activity_measurements = 0 THEN 'unknown_activity'
                 ELSE 'eligible_not_mobilized' END AS node_status
        ) FROM recalculated
    """)
    # The drainage builder creates its own clinical node and chart tables.
    db.execute("DROP TABLE grid_nodes")
    db.execute("DROP TABLE grid_chart")
    return task


def _prepare_variant_time(ctx, db, key):
    ctx.bind_parquet(db, "d30_cohort_source", ctx.derived("cohort"))
    ctx.bind_parquet(db, "d30_grid_source", ctx.derived("grid"))
    ctx.bind_parquet(db, "chart_items", ctx.derived("chart_items"))
    db.execute(f"CREATE TEMP VIEW d30_cohort AS SELECT * FROM d30_cohort_source WHERE era_role = {sql_literal(ROLE)}")
    _bind_view(db, "cohort", "d30_cohort")
    if key == "S4":
        task = _LocalInputs(ctx, task02=True)
        db.execute(f"""
            CREATE TEMP VIEW d30_grid AS
            SELECT g.* REPLACE (is_t0_strict AS is_t0, stability_status_strict AS stability_status,
                                node_status_strict AS node_status, FALSE AS rass_fallback_used,
                                CAST(NULL AS DOUBLE) AS rass_eye_score)
            FROM d30_grid_source g JOIN cohort c USING ({KEYS})
        """)
    else:
        threshold = ctx.d29["sensitivity"]["oob_thresholds"][key]
        task = _threshold_grid(ctx, db, threshold)

    _bind_view(db, "activity_grid", "d30_grid")
    timing = exposure_builder.confirmed_timing(task)
    exposure_builder.build_exposure(task, db, timing, output_table="d30_exposure")
    _bind_view(db, "exposure", "d30_exposure")


def _variant_covariates(ctx, db):
    inputs = _LocalInputs(ctx, {"cohort": "d30_cohort", "exposure": "d30_exposure", "grid": "d30_grid"})
    methods = covariate_builder.confirmed_methods(inputs)
    covariate_builder.scope_rows(inputs, db)
    population = db.execute("SELECT count(*) FROM covar_scope").fetchone()[0]
    covariate_builder.neuro_rows(inputs, db, methods)
    covariate_builder.support_rows(inputs, db)
    covariate_builder.process_rows(db, methods, inputs)
    seconds = inputs.config["task_01"]["conversion"]["heartbeat_seconds"]
    with covariate_builder.progress_heartbeat(inputs, "D30 重建结构化溶栓协变量", monotonic(), seconds):
        covariate_builder.thrombolysis_rows(inputs, db, methods)
    covariate_builder.thrombectomy_rows(inputs, db, methods)
    covariate_builder.elixhauser_rows(inputs, db, methods)
    covariate_builder.make_features(db, methods)
    baseline, unique, tv, tv_unique = db.execute("""
        SELECT (SELECT count(*) FROM baseline_local), (SELECT count(DISTINCT stay_id) FROM baseline_local),
               (SELECT count(*) FROM tv_local), (SELECT count(DISTINCT (stay_id, node_time)) FROM tv_local)
    """).fetchone()
    if baseline != population or baseline != unique or tv != tv_unique:
        raise StepError("D30 重建的基线和时变协变量未能通过本地键校验。")
    prior = _LocalInputs(ctx, {"cohort": "d30_cohort", "baseline_covariates": "baseline_local"})
    days, labels, dementia = proxy_builder.confirmed_settings(prior)
    source, _, candidates = proxy_builder.verify_index_and_prior_keys(prior, db, days)
    proxy_builder.prior_support(db, source, candidates, labels)
    proxy_builder.add_dementia(prior, db, dementia)
    db.execute("""
        CREATE TEMP VIEW d30_baseline AS
        SELECT b.*, CASE WHEN p.hadm_id IS NULL THEN FALSE ELSE p.prior_support_discharge END AS prior_support_discharge,
               coalesce(d.charlson_dementia, FALSE) AS charlson_dementia
        FROM baseline_local b LEFT JOIN d21_prior_support p USING (subject_id, hadm_id)
        LEFT JOIN d21_dementia d USING (subject_id, hadm_id)
    """)


def _variant_population(ctx, db):
    ctx.bind_parquet(db, "note_features", ctx.derived("note_features"))
    ctx.bind_parquet(db, "d30_adjudications", ctx.derived("note_adjudications"))
    population_builder.drainage_nodes(ctx, db, normalize_status_ties=True)
    population_builder.people_rows(db)
    present, known, reviewed, reviewed_unique = db.execute("""
        SELECT count(*) FILTER (WHERE present_nodes > 0),
               count(*) FILTER (WHERE present_nodes > 0 AND known_nodes = present_nodes),
               (SELECT count(*) FROM d30_adjudications),
               (SELECT count(DISTINCT (subject_id, hadm_id, stay_id)) FROM d30_adjudications)
        FROM candidate_population WHERE era_role = ?
    """, [ROLE]).fetchone()
    eligibility = ctx.task["eligibility"]
    threshold = Fraction(str(eligibility["evd_known_status_min"]))
    if not 0 <= known <= present or not 0 <= threshold <= 1 or reviewed != reviewed_unique:
        raise StepError("D30 的 D7 范围或 D25 复核键无效。")
    exclude_drainage = bool(present and Fraction(known, present) < threshold)
    d18 = eligibility["d18"]
    if d18["require_no_invasive_ventilation"] is not True or type(d18["min_gcs_motor"]) is not int:
        raise StepError("D30 的 D18 资格配置无效。")
    db.execute(f"""
        CREATE TEMP TABLE d30_population AS
        SELECT p.subject_id, p.hadm_id, p.stay_id, p.era_role, p.stroke_type, p.t0
        FROM candidate_population p JOIN d30_baseline b USING ({KEYS}, t0)
        LEFT JOIN d30_adjudications a USING ({KEYS})
        WHERE p.era_role = ? AND p.t0 IS NOT NULL
          AND (NOT ? OR p.present_nodes = 0)
          AND b.invasive_ventilation IS FALSE AND b.gcs_motor >= ?
          AND CASE WHEN a.stay_id IS NULL THEN NOT p.onset_keyword
                   ELSE a.reviewed_in_hospital_stroke IS DISTINCT FROM TRUE END
    """, [ROLE, exclude_drainage, d18["min_gcs_motor"]])


def _reassigned_outcomes(ctx, db, baseline):
    groups = _disposition_groups(ctx.config)
    ctx.bind_parquet(db, "d30_endpoint_admissions", ctx.parquet("hosp", "admissions"))
    db.execute(f"""
        CREATE TEMP TABLE d30_outcomes AS
        WITH joined AS (
            SELECT p.stay_id, p.subject_id, p.hadm_id, a.hadm_id IS NOT NULL AS matched,
                   a.hospital_expire_flag AS death_flag, nullif(upper(trim(a.discharge_location)), '') AS location
            FROM d30_population p LEFT JOIN d30_endpoint_admissions a USING (subject_id, hadm_id)
        )
        SELECT stay_id, subject_id, hadm_id, matched,
               death_flag IS NOT NULL AND death_flag NOT IN (0, 1) AS bad_death_flag,
               CASE WHEN death_flag = 1 OR location IN ({groups['adverse']}) THEN 1
                    WHEN location IN ({groups['favorable']}) THEN 0
                    WHEN location IS NULL OR location IN ({groups['unknown']}) THEN NULL
                    ELSE -1 END AS outcome
        FROM joined
    """)
    count, stays, persons, admissions, matches, invalid = db.execute("""
        SELECT count(*), count(DISTINCT stay_id), count(DISTINCT subject_id), count(DISTINCT hadm_id),
               count(*) FILTER (WHERE matched), count(*) FILTER (WHERE bad_death_flag OR outcome = -1)
        FROM d30_outcomes
    """).fetchone()
    if invalid or any(value != len(baseline) for value in (count, stays, persons, admissions, matches)):
        raise StepError("D30 修改后的资格人群与锁定定义的主结局无法一一对应。")
    values = db.execute("SELECT stay_id, outcome FROM d30_outcomes ORDER BY stay_id").fetchdf().set_index("stay_id")
    if not values.index.equals(baseline.index):
        raise StepError("D30 重新判定的主结局索引与该分析基线不一致。")
    return values["outcome"].astype("Float64")


def _design_inputs(ctx, db, settings, *, revised):
    sources = ctx.task["design_restricted"]
    relations = {"ccw_population": "d30_population", "ccw_grid": "d30_grid",
                 "ccw_baseline": "d30_baseline", "ccw_tv": "tv_local"} if revised else {}
    bindings = _LocalInputs(ctx, relations)
    grace, block, delays = design.horizons(bindings)
    delay = settings["main_hours"]
    if block != settings["block_hours"] or delay not in delays:
        raise StepError("D30 的临床时间窗与锁定权重模型不一致。")
    design.setup_design(bindings, db, grace, delay, block, d15=True, roles=(ROLE,),
                        exposure_relation="d30_exposure", sources={
                            "analysis_population": ctx.task["design_final"]["population_key"],
                            "grid": sources["grid_key"], "baseline_covariates": sources["baseline_key"],
                            "tv_covariates": sources["tv_key"],
                        })
    frame, risk = design.role_data(db, ROLE, settings, supplemental_fields=EXTRA_FIELDS,
                                   baseline_spec=design.restricted_baseline_spec())
    design.restricted_covariates(frame, ROLE, sources["minimum_motor"])
    return frame, risk


def _empty_population(key, main_size):
    return SensitivityResult(key, LABELS[key], "未评估（无人符合资格）", "未拟合", (0, 0, 0, 0),
                             unavailable="不可估计（无人符合资格）", retained_counts=(0, 0),
                             population_counts=(0, 0, main_size))


def _rebuilt_analysis(ctx, key, baseline, settings, supplement, fit_binary):
    with ctx.connect() as db:
        _prepare_variant_time(ctx, db, key)
        has_time_zero, = db.execute("SELECT EXISTS (SELECT 1 FROM d30_exposure WHERE t0 IS NOT NULL)").fetchone()
        if not has_time_zero:
            return _empty_population(key, len(baseline))
        _variant_covariates(ctx, db)
        _variant_population(ctx, db)
        patients, = db.execute("SELECT count(*) FROM d30_population").fetchone()
        if not patients:
            return _empty_population(key, len(baseline))
        revised, revised_risk = _design_inputs(ctx, db, settings, revised=True)
        revised_outcome = _reassigned_outcomes(ctx, db, revised)
    shared = len(revised.index.intersection(baseline.index))
    result = evaluate(ctx, fit_binary, key, LABELS[key], revised, revised_risk, revised_outcome, settings, supplement)
    return replace(result, population_counts=(shared, len(revised) - shared, len(baseline) - shared))


def _previous_mobility(ctx, db):
    floor = ctx.d29["sensitivity"]["s12_minute_floor"]
    if type(floor) is not int or floor <= 0:
        raise StepError("S12 首次活动时间的最小延后分钟数配置无效。")
    ids, (lowest, highest) = _charted_levels(ctx)
    sources = ctx.task["design_restricted"]
    ctx.bind_parquet(db, "d30_main_exposure", ctx.derived(sources["exposure_key"]))
    ctx.bind_parquet(db, "d30_population", ctx.derived(ctx.task["design_final"]["population_key"]))
    ctx.bind_parquet(db, "d30_chart", ctx.derived("chart_items"))
    db.execute(f"""
        CREATE TEMP TABLE d30_exposure AS
        WITH earlier AS (
            SELECT p.stay_id, max(h.charttime) AS previous_record
            FROM d30_population p JOIN d30_main_exposure e USING ({KEYS}, t0)
            JOIN d30_chart h USING ({KEYS})
            WHERE h.itemid IN ({ids}) AND h.charttime < e.first_oob_time
              AND try_cast(regexp_extract(trim(h.value), '^[0-9]+', 0) AS INTEGER) BETWEEN {lowest} AND {highest}
            GROUP BY p.stay_id
        )
        SELECT e.* REPLACE (CASE WHEN e.first_oob_time IS NOT NULL
            THEN greatest(e.t0 + INTERVAL {floor} MINUTE, x.previous_record) END AS first_oob_time)
        FROM d30_population p JOIN d30_main_exposure e USING ({KEYS}, t0)
        LEFT JOIN earlier x USING (stay_id)
    """)
    out_of_range, = db.execute("""
        SELECT count(*) FROM d30_exposure WHERE first_oob_time IS NOT NULL
          AND (first_oob_time <= t0 OR first_oob_time > observation_end)
    """).fetchone()
    if out_of_range:
        raise StepError("S12 的时间零后最早离床时刻晚于实际观察终点，需确认边界口径。")


def s4(ctx, baseline, _risk, _outcome, _weights, settings, supplement, fit_binary):
    return _rebuilt_analysis(ctx, "S4", baseline, settings, supplement, fit_binary)


def s10(ctx, baseline, _risk, _outcome, _weights, settings, supplement, fit_binary):
    return _rebuilt_analysis(ctx, "S10", baseline, settings, supplement, fit_binary)


def s11(ctx, baseline, _risk, _outcome, _weights, settings, supplement, fit_binary):
    return _rebuilt_analysis(ctx, "S11", baseline, settings, supplement, fit_binary)


def s12(ctx, baseline, _risk, outcome, _weights, settings, supplement, fit_binary):
    with ctx.connect() as db:
        _previous_mobility(ctx, db)
        revised, revised_risk = _design_inputs(ctx, db, settings, revised=False)
    if not (revised.index.equals(baseline.index) and revised["t0"].equals(baseline["t0"])):
        raise StepError("S12 的时间调整改变了锁定分析人群或时间零。")
    return evaluate(ctx, fit_binary, "S12", LABELS["S12"], revised, revised_risk, outcome, settings, supplement)

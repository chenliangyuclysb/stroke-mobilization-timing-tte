"""Fit and audit the pre-specified clone-censor-weight design without outcomes."""

import argparse
import csv
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import qr
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning

from task03_common import StepError, run_step, sql_identifier, sql_literal


BASE_NUMERIC = (
    "age_at_admission", "gcs", "gcs_eye", "gcs_motor", "gcs_verbal", "rass", "rass_eye_score",
    "map", "hr", "spo2", "rr", "fio2", "peep", "limb_strength_min", "elixhauser_vw",
)
BASE_CATEGORICAL = (
    "stroke_type", "gender", "race_group", "insurance", "marital_status", "language", "admission_location",
    "careunit_group", "admission_to_t0_hours", "gcs_verbal_ett", "rass_fallback_used", "cam_icu_positive", "icp_monitored",
    "invasive_ventilation", "vasopressor", "evd_in_place", "evd_state", "pt_consult", "ot_consult", "dnr_dni",
    "thrombolysis_in_hospital", "thrombolysis_outside", "thrombectomy", "outside_hospital_transfer",
)
TEXT_NUMERIC = ("nihss", "ich_hematoma_ml")
TEXT_CATEGORICAL = (
    "nihss_missing", "premorbid_function_severity", "premorbid_residence",
    "premorbid_function_missing", "ich_ivh", "ich_infratentorial",
)
TV_NUMERIC = ("gcs", "gcs_eye", "gcs_motor", "gcs_verbal", "rass", "rass_eye_score", "map", "hr", "spo2", "fio2", "peep")
TV_CATEGORICAL = (
    "gcs_verbal_ett", "rass_fallback_used", "invasive_ventilation", "vasopressor", "evd_state", "stability_status",
)


class ModelFailure(Exception):
    """An identified model failure represented by a fixed safe message."""

    def __init__(self, message, *, failure_type="unclassified"):
        super().__init__(message)
        self.failure_type = failure_type


def confirmed_settings(ctx):
    settings = ctx.task["design"]
    supported = {
        "a_weight_method": {"second_block_retention_logistic"},
        "b_hazard_link": {"cloglog"},
        "stabilization_numerator": {"time_only"},
        "partial_12h": {"log_exposure_offset"},
        "diagnostic_time": {"strategy_end"},
        "numeric_missing": {"median_indicator"},
        "categorical_missing": {"explicit_level"},
        "truncation_scope": {"within_arm"},
    }
    pending = [key for key, choices in supported.items() if settings.get(key) not in choices]
    if pending:
        raise StepError(f"3.6 删失权重与诊断口径需研究者确认（{', '.join(pending)}）。")
    if type(settings.get("overlap_bins")) is not int or settings["overlap_bins"] < 2:
        raise StepError("3.6 倾向评分重叠图的分箱数配置无效。")
    if settings.get("admission_to_t0_hours_categories") != [24, 36, 48] or (
        settings.get("fio2_without_invasive"), settings.get("peep_without_invasive")
    ) != (0.21, 0):
        raise StepError("3.6 入院至时间零点分组或无有创通气时的填充值与 D14 不一致。")
    return settings | {
        "weight_quantiles": [value / 100 for value in settings["truncation_percentiles"]],
        "propensity_groups": settings["positivity_quantiles"],
        "ess_ratio_min": settings["ess_min_ratio"],
    }


def horizons(ctx):
    settings = ctx.config["strategies"]
    grace, block = settings["grace_hours_A"], ctx.config["time_grid"]["block_hours"]
    delays = tuple(sorted(set(settings["delay_window_candidates"])))
    if (
        not delays or any(type(value) is not int or value < 1 for value in (grace, block, *delays))
        or any(value % block for value in (grace, *delays)) or min(delays) < grace or grace != 2 * block
    ):
        raise StepError("3.6 策略时长与离散观察时段设置不一致。")
    return grace, block, delays


def setup_design(ctx, db, grace, maximum_delay, block, *, d15=False, sources=None, roles=("primary", "replication"),
                 exposure_relation=None):
    sources = {} if sources is None else sources
    if not roles or set(roles).difference({"primary", "replication"}):
        raise StepError("设计诊断的年代角色配置无效。")
    era_roles = ", ".join(sql_literal(role) for role in roles)
    for key, view in (("analysis_population", "ccw_population"), ("grid", "ccw_grid"),
                      ("chart_items", "ccw_chart"),
                      ("baseline_covariates", "ccw_baseline"), ("tv_covariates", "ccw_tv")):
        ctx.bind_parquet(db, view, ctx.derived(sources.get(key, key)))
    if exposure_relation is None:
        observed = ctx.derived(sources.get("exposure", "exposure"))
        if not observed.is_file():
            raise StepError("3.6 缺少经校验的离床暴露输入。")
        exposure_relation = f"read_parquet({sql_literal(observed)})"
    else:
        exposure_relation = sql_identifier(exposure_relation)
    settings = ctx.task["design"]
    node_statuses = ", ".join(sql_literal(value) for value in settings["allowed_reason_node_statuses"])
    if not node_statuses:
        raise StepError("3.6 未配置策略 A 允许的节点状态。")
    terminal = "observation_end = icu_outtime OR observation_end = deathtime" if settings["allow_terminal_reason"] else "FALSE"
    db.execute(f"""
        CREATE TEMP VIEW ccw_source_exposure AS
        SELECT subject_id, hadm_id, stay_id, t0, observation_end, first_oob_time,
               CASE WHEN {terminal} THEN observation_end END AS allowable_stop
        FROM {exposure_relation}
    """)
    code = ctx.config["items"]["code_status"]
    cmo_value = sql_literal(code["cmo_value"].strip().lower())
    exception_field = "stability_status" if d15 else "node_status"
    db.execute(f"""
        CREATE TEMP TABLE ccw_events AS
        WITH strategy_windows AS (
            SELECT p.subject_id, p.hadm_id, p.stay_id, p.era_role, p.t0, x.observation_end,
                   x.first_oob_time, p.t0 + INTERVAL {grace} HOUR AS a_end,
                   x.allowable_stop
            FROM ccw_population p JOIN ccw_source_exposure x USING (subject_id, hadm_id, stay_id)
            WHERE p.era_role IN ({era_roles}) AND p.t0 = x.t0
        ), node_exception AS (
            SELECT s.stay_id, min(g.node_time) FILTER (WHERE g.{exception_field} IN ({node_statuses})) AS exception_time,
                   min(g.node_time) FILTER (WHERE g.node_status IN ({node_statuses})) AS original_exception_time
            FROM strategy_windows s JOIN ccw_grid g USING (subject_id, hadm_id, stay_id)
            WHERE g.node_time BETWEEN s.t0 AND s.a_end
            GROUP BY s.stay_id
        ), comfort_exception AS (
            SELECT s.stay_id, min(c.charttime) AS exception_time
            FROM strategy_windows s JOIN ccw_chart c USING (subject_id, hadm_id, stay_id)
            WHERE {str(settings['allow_comfort_measures']).upper()}
              AND c.itemid = {int(code['itemid'])} AND lower(trim(c.value)) = {cmo_value}
              AND c.charttime BETWEEN s.t0 AND least(s.a_end, s.observation_end)
            GROUP BY s.stay_id
        )
        SELECT s.subject_id, s.hadm_id, s.stay_id, s.era_role, s.t0, s.observation_end,
               s.first_oob_time, s.a_end,
               least(n.exception_time, c.exception_time,
                     CASE WHEN s.allowable_stop <= s.a_end THEN s.allowable_stop END) AS a_exception_time,
               least(n.original_exception_time, c.exception_time,
                     CASE WHEN s.allowable_stop <= s.a_end THEN s.allowable_stop END) AS a_exception_time_original
        FROM strategy_windows s LEFT JOIN node_exception n USING (stay_id)
        LEFT JOIN comfort_exception c USING (stay_id)
    """)
    size, expected, duplicate, invalid = db.execute(f"""
        SELECT count(*), (SELECT count(*) FROM ccw_population WHERE era_role IN ({era_roles})),
               count(*) - count(DISTINCT stay_id),
               count(*) FILTER (WHERE t0 IS NULL OR observation_end IS NULL OR observation_end <= t0
                 OR first_oob_time <= t0 OR first_oob_time > observation_end)
        FROM ccw_events
    """).fetchone()
    if size != expected or duplicate or invalid or not size:
        raise StepError("3.6 人群、时间零点或策略观察边界核验未通过。")
    tv_columns = ", ".join(f"t.{sql_identifier(key)} AS {sql_identifier('tv_' + key)}" for key in (*TV_NUMERIC, *TV_CATEGORICAL))
    db.execute(f"""
        CREATE TEMP TABLE ccw_risk AS
        SELECT e.subject_id, e.hadm_id, e.stay_id, e.era_role, t.node_time,
               date_diff('microseconds', e.t0, t.node_time) AS micros_after_t0,
               least(t.node_time + INTERVAL {block} HOUR, e.observation_end) AS interval_end,
               coalesce(e.first_oob_time <= interval_end, FALSE) AS starts_oob,
               {tv_columns}
        FROM ccw_events e JOIN ccw_tv t USING (subject_id, hadm_id, stay_id)
        WHERE t.node_time >= e.t0 AND t.node_time < e.t0 + INTERVAL {maximum_delay} HOUR
          AND t.t0 = e.t0
          AND t.node_time < e.observation_end
          AND (e.first_oob_time IS NULL OR t.node_time < e.first_oob_time)
    """)
    risk_size, initial, bad_spacing, duplicate = db.execute("""
        SELECT count(*), count(*) FILTER (WHERE micros_after_t0 = 0),
               count(*) FILTER (WHERE micros_after_t0 % ? <> 0 OR interval_end <= node_time),
               count(*) - count(DISTINCT (stay_id, node_time))
        FROM ccw_risk
    """, [block * 3_600_000_000]).fetchone()
    if not risk_size or initial != size or bad_spacing or duplicate:
        raise StepError("3.6 起始节点或离散风险时段核验未通过。")
    incomplete, = db.execute(f"""
        WITH expected AS (
            SELECT stay_id, date_diff('microseconds', t0,
                least(observation_end, first_oob_time, t0 + INTERVAL {maximum_delay} HOUR)) AS observed_us
            FROM ccw_events
        ), counted AS (SELECT stay_id, count(*) AS intervals FROM ccw_risk GROUP BY stay_id)
        SELECT count(*) FROM expected e LEFT JOIN counted n USING (stay_id)
        WHERE n.intervals IS DISTINCT FROM 1 + ((e.observed_us - 1) // {block * 3_600_000_000})
    """).fetchone()
    if incomplete:
        raise StepError("3.6 离散风险集中有缺失时段。")


def clone_flags(events, delay):
    planned_a = events["a_end"]
    planned_b = events["t0"] + pd.Timedelta(hours=delay)
    oob = events["first_oob_time"]
    a_censor = planned_a.where(~(oob.le(planned_a) | events["a_exception_time"].le(planned_a)))
    b_censor = oob.where(oob.le(planned_b))
    return a_censor, b_censor


def adherence_table(ctx, db, delays, *, output_key="design_adherence"):
    rows = []
    primary = {}
    for delay in delays:
        counts = db.execute(f"""
            SELECT era_role,
                   count(*) FILTER (WHERE first_oob_time <= a_end OR a_exception_time <= a_end),
                   count(*) FILTER (WHERE first_oob_time IS NULL OR first_oob_time > t0 + INTERVAL {delay} HOUR)
            FROM ccw_events GROUP BY era_role ORDER BY era_role
        """).fetchall()
        for role, count_a, count_b in counts:
            rows.extend((role, delay, arm, ctx.mask(n)) for arm, n in (("A", count_a), ("B", count_b)))
            if role == "primary":
                primary[delay] = (count_a, count_b)
    ctx.write_csv(ctx.aggregate(output_key), ("era_role", "delay_hours", "arm", "retained"), rows)
    return primary


def covariate_names(role):
    if role == "primary":
        return (*BASE_NUMERIC, *TEXT_NUMERIC), (*BASE_CATEGORICAL, *TEXT_CATEGORICAL)
    return BASE_NUMERIC, BASE_CATEGORICAL


def role_data(db, role, settings, *, supplemental_fields=(), baseline_spec=None):
    numeric, categorical = baseline_spec or covariate_names(role)
    fields = ", ".join(f"b.{sql_identifier(key)}" for key in (*numeric, *categorical, *supplemental_fields))
    baseline = db.execute(f"""
        SELECT e.stay_id, e.t0, e.observation_end, e.first_oob_time, e.a_end, e.a_exception_time,
               e.a_exception_time_original, {fields}
        FROM ccw_events e JOIN ccw_baseline b USING (subject_id, hadm_id, stay_id)
        WHERE e.era_role = ? AND b.t0 = e.t0 ORDER BY e.stay_id
    """, [role]).fetchdf()
    expected, = db.execute("SELECT count(*) FROM ccw_events WHERE era_role = ?", [role]).fetchone()
    if len(baseline) != expected or baseline["stay_id"].duplicated().any():
        raise StepError("3.6 基线协变量与分析人群的本地键不一致。")
    tv_fields = ", ".join(sql_identifier("tv_" + name) for name in (*TV_NUMERIC, *TV_CATEGORICAL))
    risk = db.execute(f"""
        SELECT stay_id, node_time, micros_after_t0, interval_end, starts_oob, {tv_fields}
        FROM ccw_risk WHERE era_role = ? ORDER BY stay_id, node_time
    """, [role]).fetchdf()
    baseline = baseline.set_index("stay_id", verify_integrity=True)
    comparison = risk[["stay_id", "node_time"]].merge(baseline[["t0"]], left_on="stay_id", right_index=True)
    if len(comparison) != len(risk):
        raise StepError("3.6 风险时段与基线协变量的本地键不一致。")
    prepare_covariates(baseline, settings)
    prepare_covariates(risk, settings, "tv_")
    return baseline, risk


def numeric_covariate(values):
    number = pd.to_numeric(values, errors="coerce").astype(float)
    return number.mask(~np.isfinite(number))


def prepare_covariates(data, settings, prefix=""):
    not_ventilated = data[prefix + "invasive_ventilation"].eq(False).fillna(False)
    for variable, key in (("fio2", "fio2_without_invasive"), ("peep", "peep_without_invasive")):
        name = prefix + variable
        values = numeric_covariate(data[name])
        data[name] = values.mask(values.isna() & not_ventilated, float(settings[key]))
    if prefix:
        return
    split1, split2, lower_late = settings["admission_to_t0_hours_categories"]
    hours = numeric_covariate(data["admission_to_t0_hours"])
    category = pd.Series(pd.NA, index=data.index, dtype="string")
    category.loc[hours.eq(split1)] = str(split1)
    category.loc[hours.eq(split2)] = str(split2)
    category.loc[hours.ge(lower_late)] = f"at_least_{lower_late}"
    if (hours.notna() & category.isna()).any():
        raise StepError("3.6 入院至时间零点时长与已确认的分组不一致。")
    data["admission_to_t0_hours"] = category


def spline_term(values, knots):
    first, middle, last = knots
    lower = np.maximum(values - first, 0.0) ** 3 - np.maximum(values - last, 0.0) ** 3
    upper = np.maximum(values - middle, 0.0) ** 3 - np.maximum(values - last, 0.0) ** 3
    return (lower - upper * (last - first) / (last - middle)) / (last - first) ** 2


def spline_configuration(settings):
    knots = settings.get("spline_knot_quantiles")
    if (not isinstance(knots, list) or len(knots) != 3 or
            any(type(value) not in (float, int) or not 0 < value < 1 for value in knots)
            or knots != [0.1, 0.5, 0.9] or settings.get("spline_ties") != "linear"):
        raise StepError("3.6 一次预设样条调整需确认三处节点分位点及重合节点处理。")
    return knots


def model_matrix(data, numeric, categorical, spline_columns=(), knot_quantiles=None, *, interactions=()):
    columns = [np.ones(len(data))]
    stroke_group = data["stroke_type"].astype("string").eq("ich").fillna(False).to_numpy(dtype=float)
    for name in numeric:
        values = numeric_covariate(data[name])
        missing = values.isna().to_numpy(dtype=float)
        observed = values.dropna()
        if observed.empty:
            continue
        filled = values.fillna(observed.median()).to_numpy(dtype=float)
        scale = np.std(filled)
        if scale > 0:
            linear = (filled - np.mean(filled)) / scale
            columns.append(linear)
            if name in spline_columns:
                knots = np.quantile(observed, knot_quantiles)
                columns.append(linear * stroke_group)
                if len(set(knots)) == 3:
                    nonlinear = spline_term(filled, knots)
                    columns.extend((nonlinear, nonlinear * stroke_group))
        if missing.any():
            columns.append(missing)
    for name in categorical:
        values = data[name].astype("string").fillna("__missing__")
        dummies = pd.get_dummies(values, drop_first=True, dtype=float)
        columns.extend(dummies.to_numpy().T)
        if name in interactions:
            columns.extend(dummies.to_numpy().T * stroke_group)
    return np.column_stack(columns)


def binomial_predictions(matrix, event, *, offset=None, diagnostics=None, numerical=None):
    # Exact design aliases can be discarded without changing the column space.
    if diagnostics is not None:
        diagnostics.update(state="started", rows=len(event), events=int(np.sum(event)), design_columns=matrix.shape[1],
                           zero_columns=int(np.count_nonzero(~np.any(matrix, axis=0))))
    if len(np.unique(event)) != 2:
        raise ModelFailure("模型风险集中缺少两个水平或可用自由度。", failure_type="degenerate_response")
    _, upper, pivot = qr(matrix, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(upper))
    rank = int((diagonal > max(matrix.shape) * np.finfo(float).eps * diagonal[0]).sum())
    if diagnostics is not None:
        diagnostics["rank"] = rank
    if rank >= len(event):
        raise ModelFailure("模型风险集中缺少两个水平或可用自由度。", failure_type="insufficient_rank")
    reduced = matrix[:, np.sort(pivot[:rank])]
    link = sm.families.links.Logit() if offset is None else sm.families.links.CLogLog()
    family = sm.families.Binomial(link=link)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", PerfectSeparationWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            fit = sm.GLM(event, reduced, family=family, offset=offset).fit(**(numerical or {}))
    except (PerfectSeparationError, PerfectSeparationWarning):
        raise ModelFailure("二项回归无法稳定估计。", failure_type="separation") from None
    except (np.linalg.LinAlgError, ValueError):
        raise ModelFailure("二项回归无法稳定估计。", failure_type="numerical_error") from None
    linear_predictor = reduced @ fit.params
    if diagnostics is not None:
        diagnostics.update(converged=bool(fit.converged), iterations=int(fit.fit_history.get("iteration", 0)))
    if not fit.converged:
        raise ModelFailure("二项回归未收敛或给出不可用预测。", failure_type="non_convergence")
    if not np.isfinite(linear_predictor).all():
        raise ModelFailure("二项回归未收敛或给出不可用预测。", failure_type="non_finite_estimate")
    prediction = linear_predictor if offset is not None else link.inverse(linear_predictor)
    if offset is None and np.any((prediction <= 0) | (prediction >= 1)):
        raise ModelFailure("逻辑回归给出边界概率。", failure_type="boundary_probability")
    if diagnostics is not None:
        diagnostics["state"] = "completed"
    return prediction, matrix.shape[1] - rank


def cloglog_log_survival(linear_predictor, exposure):
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        log_survival = -np.exp(linear_predictor) * exposure
    if not np.isfinite(log_survival).all():
        raise ModelFailure("互补对数模型给出不可用时段风险。", failure_type="invalid_weight")
    return log_survival


def propensity_scores(baseline, role, settings, adjusted, *, baseline_spec=None, interactions=()):
    numeric, categorical = baseline_spec or covariate_names(role)
    knots = spline_configuration(settings) if adjusted else None
    basis = tuple(name for name in settings["spline_variables"] if name in numeric) if adjusted else ()
    early = baseline["first_oob_time"].le(baseline["a_end"]).to_numpy(dtype=bool)
    matrix = model_matrix(baseline, numeric, categorical, basis, knots, interactions=interactions)
    propensity, aliases = binomial_predictions(matrix, early)
    quantile = pd.qcut(propensity, q=settings["propensity_groups"], labels=False, duplicates="drop")
    count = []
    for k in range(settings["propensity_groups"]):
        group = np.asarray(quantile == k)
        count.append((k + 1, int(np.sum(group & early)), int(np.sum(group & ~early))))
    return propensity, early, count, aliases


def risk_matrix(baseline, observations, role, settings, adjusted, *, time_terms=(), baseline_spec=None, interactions=()):
    numeric, categorical = baseline_spec or covariate_names(role)
    observations = observations.merge(baseline[[*numeric, *categorical]], how="left", left_on="stay_id",
                                      right_index=True, validate="many_to_one")
    numeric += tuple("tv_" + name for name in TV_NUMERIC)
    categorical += (*("tv_" + name for name in TV_CATEGORICAL), *time_terms)
    knots = spline_configuration(settings) if adjusted else None
    variables = settings["spline_variables"]
    basis = tuple(name for name in (*variables, *("tv_" + name for name in variables)) if name in numeric) if adjusted else ()
    return model_matrix(observations, numeric, categorical, basis, knots, interactions=interactions)


def truncate_weights(raw, settings):
    if raw.empty or not np.isfinite(raw).all() or (raw <= 0).any():
        raise ModelFailure("策略风险集中缺少可估计的克隆权重。", failure_type="invalid_weight")
    limits = np.quantile(raw.to_numpy(), settings["weight_quantiles"])
    return raw, raw.clip(*limits)


def pooled_hazards(baseline, risk, role, delay, block, settings, adjusted, *, baseline_spec=None, interactions=(),
                   diagnostics=None, numerical=None):
    observations = risk.loc[risk["micros_after_t0"].lt(delay * 3_600_000_000)].copy()
    observations["block"] = observations["micros_after_t0"] // (block * 3_600_000_000)
    exposure_time = (observations["interval_end"] - observations["node_time"]).dt.total_seconds().to_numpy() / (block * 3600)
    if not np.all((exposure_time > 0) & (exposure_time <= 1)):
        raise StepError("3.6 实际风险时段长度超过相应的 12 小时边界或缺失。")
    offset = np.log(exposure_time)
    event = observations["starts_oob"].to_numpy(dtype=bool)
    matrix = risk_matrix(baseline, observations, role, settings, adjusted, time_terms=("block",),
                         baseline_spec=baseline_spec, interactions=interactions)
    denominator_trace = None if diagnostics is None else diagnostics.setdefault("b_denominator", {})
    numerator_trace = None if diagnostics is None else diagnostics.setdefault("b_numerator", {})
    numerical = numerical or {}
    denominator, aliases = binomial_predictions(matrix, event, offset=offset, diagnostics=denominator_trace,
                                                  numerical=numerical.get("b_denominator"))
    time_dummies = pd.get_dummies(observations["block"], drop_first=True, dtype=float).to_numpy()
    numerator, _ = binomial_predictions(np.column_stack((np.ones(len(observations)), time_dummies)), event, offset=offset,
                                        diagnostics=numerator_trace, numerical=numerical.get("b_numerator"))
    if numerator_trace is not None:
        numerator_trace["state"] = "forming_survival"
    numerator_log = cloglog_log_survival(numerator, exposure_time)
    if numerator_trace is not None:
        numerator_trace["state"] = "completed"
        denominator_trace["state"] = "forming_survival"
    denominator_log = cloglog_log_survival(denominator, exposure_time)
    if denominator_trace is not None:
        denominator_trace["state"] = "completed"
    log_ratios = numerator_log - denominator_log
    return observations.assign(log_survival_ratio=log_ratios), aliases


def strategy_b_weights(hazards, censor_time, settings):
    retained = censor_time.index[censor_time.isna()]
    paths = hazards.loc[hazards["stay_id"].isin(retained)]
    if paths["starts_oob"].any():
        raise StepError("3.6 暂缓窗口保留克隆与已识别离床事件不一致。")
    log_weights = paths.groupby("stay_id")["log_survival_ratio"].sum().reindex(retained)
    with np.errstate(over="ignore", under="ignore"):
        raw = np.exp(log_weights)
    return truncate_weights(raw, settings)


def strategy_a_risk(baseline, risk, block):
    censor, _ = clone_flags(baseline, block * 2)
    first_end = baseline["t0"] + pd.Timedelta(hours=block)
    first_met = baseline["first_oob_time"].le(first_end) | baseline["a_exception_time"].le(first_end)
    second_risk = ~first_met & baseline["observation_end"].gt(first_end)
    first_ids = baseline.index[first_met]
    risk_ids = baseline.index[second_risk]
    retained = censor.index[censor.isna()]
    second_met = censor.isna().reindex(risk_ids)
    if not retained.equals(baseline.index[first_met | (second_risk & censor.isna())]):
        raise StepError("3.6 策略 A 的两段执行分类未覆盖保留克隆。")
    observations = risk.loc[risk["micros_after_t0"].eq(block * 3_600_000_000)
                            & risk["stay_id"].isin(risk_ids)].copy()
    if set(observations["stay_id"]) != set(risk_ids) or observations["stay_id"].duplicated().any():
        raise StepError("3.6 策略 A 缺少第二段起始协变量。")
    event = observations["stay_id"].map(second_met).to_numpy(dtype=bool)
    return first_ids, retained, observations, event


def strategy_a_weights(baseline, risk, role, block, settings, adjusted):
    first_ids, retained, observations, event = strategy_a_risk(baseline, risk, block)
    weights = pd.Series(1.0, index=first_ids, dtype=float)
    aliases = 0
    if len(observations):
        den, aliases = binomial_predictions(risk_matrix(baseline, observations, role, settings, adjusted), event)
        num = float(event.mean())
        late = pd.Series(num / den[event], index=observations.loc[event, "stay_id"])
        weights = pd.concat((weights, late)).reindex(retained)
    return (*truncate_weights(weights, settings), aliases)


def ess(weights):
    values = np.asarray(weights, dtype=float)
    if not values.size:
        return None
    # Rescaling preserves Kish ESS and avoids powers of extreme untruncated weights.
    relative = values / values.max()
    return float(relative.sum() ** 2 / np.dot(relative, relative))


def moment(values, weights):
    weights = weights / weights.max()
    mean = np.average(values, weights=weights)
    variance = np.average((values - mean) ** 2, weights=weights)
    return mean, variance


def signed_smd(xa, wa, xb, wb):
    mean_a, variance_a = moment(xa, wa)
    mean_b, variance_b = moment(xb, wb)
    scale = ((variance_a + variance_b) / 2) ** 0.5
    if scale == 0:
        return 0.0 if mean_a == mean_b else float("inf")
    return abs(float((mean_a - mean_b) / scale))


def balance(baseline, role, weight_a, weight_b, *, supplemental_fields=(), baseline_spec=None):
    numeric, categorical = baseline_spec or covariate_names(role)
    categorical += supplemental_fields
    source_a = baseline.loc[weight_a.index]
    source_b = baseline.loc[weight_b.index]
    weights_a, weights_b = weight_a.to_numpy(), weight_b.to_numpy()
    diagnostics = []
    for name in numeric:
        xa, xb = numeric_covariate(source_a[name]), numeric_covariate(source_b[name])
        known_a, known_b = xa.notna().to_numpy(), xb.notna().to_numpy()
        missing = signed_smd(~known_a, weights_a, ~known_b, weights_b)
        if not known_a.any() and not known_b.any():
            diagnostics.append((name, None, False))
            continue
        observed = signed_smd(xa[known_a], weights_a[known_a], xb[known_b], weights_b[known_b]) if known_a.any() and known_b.any() else float("inf")
        diagnostics.append((name, max(observed, missing), True))
    for name in categorical:
        xa = source_a[name].astype("string").fillna("__missing__").to_numpy()
        xb = source_b[name].astype("string").fillna("__missing__").to_numpy()
        worst = max(signed_smd(xa == level, weights_a, xb == level, weights_b) for level in set(xa) | set(xb))
        diagnostics.append((name, worst, True))
    return diagnostics


def distribution(weights, quantiles):
    return tuple(float(statistic) for statistic in np.quantile(weights, [0, *quantiles[:1], .5, *quantiles[1:], 1]))


def metrics(baseline, risk, propensity, a_weights, role, delay, block, settings, adjusted, *, balance_fields=(),
            baseline_spec=None, interactions=()):
    weights_by_arm = {}
    if a_weights is not None:
        weights_by_arm["A"] = a_weights[:2]
    error = None
    try:
        hazard, _ = pooled_hazards(baseline, risk, role, delay, block, settings, adjusted,
                                   baseline_spec=baseline_spec, interactions=interactions)
        _, censor_b = clone_flags(baseline, delay)
        weights_by_arm["B"] = strategy_b_weights(hazard, censor_b, settings)
    except ModelFailure as failure:
        error = str(failure)
    diagnostic_ess = [(arm, len(clipped), ess(clipped)) for arm, (_, clipped) in weights_by_arm.items()]
    smd = []
    pass_ess = pass_smd = None
    if len(weights_by_arm) == 2:
        smd = balance(baseline, role, weights_by_arm["A"][1], weights_by_arm["B"][1],
                      supplemental_fields=balance_fields, baseline_spec=baseline_spec)
        pass_ess = all(effective / n >= settings["ess_ratio_min"] for _, n, effective in diagnostic_ess)
        pass_smd = all(value is not None and value < settings["smd_max"] for _, value, _ in smd)
    pass_positive = (all(early > 0 and not_early > 0 for _, early, not_early in propensity[2])
                     if propensity is not None else None)
    checks = (pass_positive, pass_ess, pass_smd)
    return {
        "ess": diagnostic_ess,
        "smd": smd,
        "weights": [(arm, stage, len(weights), *distribution(weights, settings["weight_quantiles"]))
                    for arm, pair in weights_by_arm.items() for stage, weights in zip(("before", "after"), pair)],
        "passed": all(checks),
        "checks": checks,
        "error": error,
    }


def inspect_role(baseline, risk, role, delays, block, settings):
    attempts = []
    for adjusted in (False, True):
        label = "prespecified_spline" if adjusted else "linear"
        attempt = {"label": label, "propensity": None, "metrics": {}, "errors": []}
        attempts.append(attempt)
        if adjusted:
            spline_configuration(settings)
        try:
            attempt["propensity"] = propensity_scores(baseline, role, settings, adjusted)
        except ModelFailure as error:
            attempt["errors"].append(f"倾向评分：{error}")
        a_weights = None
        try:
            a_weights = strategy_a_weights(baseline, risk, role, block, settings, adjusted)
        except ModelFailure as error:
            attempt["errors"].append(f"A 第二段保留模型：{error}")
        for delay in delays:
            diagnostics = metrics(baseline, risk, attempt["propensity"], a_weights,
                                  role, delay, block, settings, adjusted)
            attempt["metrics"][delay] = diagnostics
            if diagnostics["error"]:
                attempt["errors"].append(f"B-{delay} 小时：{diagnostics['error']}")
        if all(check["passed"] for check in attempt["metrics"].values()):
            break
    return attempts


def display_diagnostic(ctx, value, n):
    if n < ctx.config["privacy"]["min_cell"]:
        return "已抑制"
    if value is None:
        return "无法评估"
    return f"{value:.5f}" if np.isfinite(value) else "∞"


def diagnostic_tables(ctx, results, delays, grace, settings, *, supplemental=False, restricted=None, keys=None):
    if keys is None:
        if restricted is not None:
            keys = ("restricted_positivity", "restricted_ess", "restricted_smd", "restricted_weights")
        elif supplemental:
            keys = ("supplement_positivity", "supplement_ess", "supplement_smd", "supplement_weights")
        else:
            keys = ("design_overlap", "design_ess", "design_smd", "design_weights")
    overlap = []
    effective = []
    standardized = []
    weight_table = []
    for role, attempts in results.items():
        for attempt in attempts:
            label = attempt["label"]
            propensity = attempt["propensity"]
            for delay in delays:
                if propensity is not None:
                    for quintile, early, other in propensity[2]:
                        overlap.append((role, delay, label, quintile, ctx.mask(early), ctx.mask(other),
                                        "是" if min(early, other) > 0 else "否"))
                if delay not in attempt["metrics"]:
                    continue
                diagnostics = attempt["metrics"][delay]
                for arm, n, value in diagnostics["ess"]:
                    clock = grace if arm == "A" else delay
                    effective.append((role, delay, label, "strategy_end", clock, arm, ctx.mask(n),
                                      display_diagnostic(ctx, value, n), display_diagnostic(ctx, value / n, n),
                                      "通过" if value / n >= settings["ess_ratio_min"] else "未通过"))
                smaller = min((n for _, n, _ in diagnostics["ess"]), default=0)
                for variable, value, _ in diagnostics["smd"]:
                    if value is None:
                        criterion = "无法评估"
                    elif restricted is not None:
                        if value > restricted["gate_max_smd"]:
                            criterion = "超过停止阈值"
                        elif value > restricted["adjustment_smd"]:
                            criterion = "高于预设调整阈值"
                        else:
                            criterion = "通过"
                    else:
                        criterion = "通过" if value < settings["smd_max"] else "超标"
                    standardized.append((role, delay, label, variable, display_diagnostic(ctx, value, smaller),
                                         criterion))
                for arm, stage, n, *values in diagnostics["weights"]:
                    weight_table.append((role, delay, label, arm, stage, ctx.mask(n),
                                         *(display_diagnostic(ctx, value, n) for value in values)))
    ctx.write_csv(ctx.aggregate(keys[0]), (
        "era_role", "delay_hours", "model", "quintile", "early_oob", "without_recorded_early_oob", "both_present",
    ), overlap)
    ctx.write_csv(ctx.aggregate(keys[1]), (
        "era_role", "delay_hours", "model", "purpose", "hours_after_t0", "arm", "retained", "kish_ess", "ess_ratio", "criterion",
    ), effective)
    ctx.write_csv(ctx.aggregate(keys[2]),
                  ("era_role", "delay_hours", "model", "variable", "abs_smd", "criterion"), standardized)
    ctx.write_csv(ctx.aggregate(keys[3]), (
        "era_role", "delay_hours", "model", "arm", "stage", "retained", "min", "p01", "median", "p99", "max",
    ), weight_table)


def plot_overlap(ctx, role, delay, propensity, settings, *, supplemental=False, restricted=False, output_key=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    score, early = propensity[:2]
    edges = np.linspace(0.0, 1.0, settings["overlap_bins"] + 1)
    width = np.diff(edges)
    centers = edges[:-1] + width / 2
    threshold = ctx.config["privacy"]["min_cell"]
    directory = (ctx.paths["out_aggregate"] / settings["figures_directory"]).resolve()
    if not directory.is_relative_to(ctx.paths["out_aggregate"]):
        raise StepError("3.6 重叠图配置超出汇总目录。")
    directory.mkdir(parents=True, exist_ok=True)
    figure_key = output_key or ("restricted_positivity" if restricted else "supplement_positivity" if supplemental else "design_overlap")
    stem = ctx.aggregate(figure_key).stem
    output = directory / f"{stem}_{role}_b{delay}.png"
    fig, ax = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
    for index, (flags, label, color) in enumerate(((early, "Recorded early OOB", "#206879"),
                                                   (~early, "No recorded early OOB", "#B45D37"))):
        counts, _ = np.histogram(score[flags], bins=edges)
        visible = np.where(counts >= threshold, counts, np.nan)
        ax.bar(centers + (index - .5) * width * .42, visible, width=width * .4,
               color=color, label=label, align="center")
    ax.set(xlim=(-.01, 1.01), xlabel="Estimated propensity for early out-of-bed activity", ylabel="Patients per bin")
    ax.set_title(f"{role.title()} | A vs B-{delay} h", loc="left")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0, -0.26, f"Counts below {threshold} are suppressed.", transform=ax.transAxes, fontsize=9)
    try:
        fig.savefig(output, dpi=180)
    finally:
        plt.close(fig)
    return output.relative_to(ctx.paths["out_aggregate"]).as_posix()


def action(ctx):
    settings = confirmed_settings(ctx)
    grace, block, delays = horizons(ctx)
    results = {}
    with ctx.connect() as db:
        setup_design(ctx, db, grace, max(delays), block)
        primary_adherence = adherence_table(ctx, db, delays)
        for role in ("primary", "replication"):
            ctx.log_progress(f"3.6 {role} 开始拟合结局盲态的策略模型。")
            baseline, risk = role_data(db, role, settings)
            results[role] = inspect_role(baseline, risk, role, delays, block, settings)

    diagnostic_tables(ctx, results, delays, grace, settings)
    ctx.details.extend([
        "- A 的首个 12 小时段内离床或有 D4 允许理由者，截断前权重为 1。"
        "其余在 12 小时节点仍在风险集者，以第二段内离床或出现允许理由为响应。"
        "仅截距模型给出 $p^{N}$，基线加 12 小时节点协变量的 logistic 模型给出 $p^{D}$，"
        "执行策略者的稳定化权重为 $p^{N}/p^{D}$。"
        " [Maringe 等的克隆—删失—加权教程](https://doi.org/10.1093/ije/dyaa057)",
        "- B 的合并互补对数模型使用每段开始的协变量。"
        "偏置项为 $\\log(d_j/12)$，其中 $d_j$ 为受策略窗口和 ICU 观察终点限制的时段可观察小时数。"
        "首次离床使该段记为启动并停止后续风险行。其时间保留为人工删失点，该段长度取可观察时长。"
        "保留克隆的稳定化权重为 $\\prod_j(1-h_j^{N})/(1-h_j^{D})$，分子模型只含时段项。"
        "ICU 观察终止后冻结权重。",
        f"- 稳定化权重按每个比较和诊断时点在各组内用 P{settings['truncation_percentiles'][0]}–P{settings['truncation_percentiles'][1]} 截断。"
        "诊断使用各策略自己的窗口末最终权重。"
        "Kish 有效样本量为 $(\\sum w)^2 / \\sum w^2$。加权绝对 SMD 使用两组等权平均方差，"
        "分类变量取各水平最大值，数值变量同时检查观察值和缺失指示。",
        "- 预设调整沿用指定变量的 P10、P50、P90 三节点和卒中类型交互。节点重合时用线性项。"
        "入院至时间零点使用 24、36、至少 48 小时三类。数值缺失使用各模型估计样本的中位数和指示项，分类缺失单列。"
        "已明确无有创通气时，缺失 FiO₂ 和 PEEP 分别赋 0.21 和 0。",
        "- MIMIC-IV 日期平移不保留星期，模型省略周末变量。",
        "- 倾向评分诊断区分 24 小时内有离床记录和未见离床记录。重叠图只显示允许公开的分箱计数。",
    ])
    all_pass = True
    for role, attempts in results.items():
        for attempt in attempts:
            label = attempt["label"]
            ctx.details.extend(f"- {role} `{label}`：{error}" for error in attempt["errors"])
            for delay, diagnostics in attempt["metrics"].items():
                positivity, effective, balance_pass = diagnostics["checks"]
                words = ["无法评估" if passed is None else "通过" if passed else "未通过"
                         for passed in (positivity, effective, balance_pass)]
                failed_variables = [variable for variable, value, _ in diagnostics["smd"]
                                    if value is None or value >= settings["smd_max"]]
                more = f"。SMD 超标或不可评估字段 {', '.join(failed_variables)}" if failed_variables else ""
                ctx.details.append(f"- {role} A vs B-{delay} h `{label}` 的阳性、有效样本量和平衡依次为 {'、'.join(words)}{more}。")
        final = attempts[-1]
        all_pass &= len(final["metrics"]) == len(delays) and all(value["passed"] for value in final["metrics"].values())
        graph_attempt = next((attempt for attempt in reversed(attempts) if attempt["propensity"] is not None), None)
        if graph_attempt is not None:
            for delay in delays:
                graph = plot_overlap(ctx, role, delay, graph_attempt["propensity"], settings)
                ctx.details.append(f"- {role} B-{delay} h 倾向评分重叠图。 [{Path(graph).name}]({graph})")

    longest = max(delays)
    min_adherent = settings["delay_min_adherent_per_arm"]
    window = None
    if min(primary_adherence[longest]) < min_adherent:
        window = min(delays)
        ctx.details.append(f"- 4.2 的 {longest} 小时比较至少一组按方案人数低于 {min_adherent}。")
    else:
        selected = results["primary"][-1]["metrics"].get(longest)
        if selected is not None and len(selected["ess"]) == 2:
            enough = all(value / n >= settings["ess_ratio_min"] for _, n, value in selected["ess"])
            window = longest if enough else min(delays)
    if window is not None:
        ctx.details.append(f"- 按方案 4.2，主分析暂缓窗口为 {window} 小时。")
    else:
        ctx.details.append("- 方案 4.2 的长窗口有效样本量不可评估，暂缓窗口待定。")
    if not all_pass:
        raise StepError("3.6 诊断未全面通过，停止进一步模型调整。")


def verify_reference_b(ctx, results, reference_model):
    def read_reference(key, identity):
        path = ctx.aggregate(key)
        if not path.is_file():
            raise StepError("D15 缺少用于核验 B 模型沿用情况的原阶段汇总。")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["arm"] == "B" and row["model"] == reference_model]
        return {tuple(row[name] for name in identity): row for row in rows}

    old_ess = read_reference("design_ess", ("era_role", "delay_hours"))
    old_weights = read_reference("design_weights", ("era_role", "delay_hours", "stage"))
    verified = set()
    for role, attempts in results.items():
        for delay, metrics_row in attempts[0]["metrics"].items():
            identity = (role, str(delay))
            b_ess = next(((n, value) for arm, n, value in metrics_row["ess"] if arm == "B"), None)
            if b_ess is None or identity not in old_ess:
                raise StepError("D15 B 模型的参考权重核验缺项。")
            n, value = b_ess
            actual_ess = (ctx.mask(n), display_diagnostic(ctx, value, n), display_diagnostic(ctx, value / n, n))
            reference_ess = tuple(old_ess[identity][key] for key in ("retained", "kish_ess", "ess_ratio"))
            if actual_ess != reference_ess:
                raise StepError("D15 B 模型的有效样本量与原阶段结果不一致。")
            for arm, stage, n, *values in metrics_row["weights"]:
                if arm != "B":
                    continue
                old = old_weights.get((*identity, stage))
                actual = (ctx.mask(n), *(display_diagnostic(ctx, bound, n) for bound in values))
                columns = ("retained", "min", "p01", "median", "p99", "max")
                if old is None or actual != tuple(old[key] for key in columns):
                    raise StepError("D15 B 模型的权重分布与原阶段结果不一致。")
            verified.add(identity)
    if verified != set(old_ess):
        raise StepError("D15 B 模型核验未覆盖原阶段全部已确认比较。")


def firth_a_weights(first, retained, participants, response, numeric, categorical, settings, firth, *, interactions=(),
                    diagnostics=None):
    from task03_firth import fit_firth_logistic

    trace = None if diagnostics is None else diagnostics.setdefault("a_firth", {})
    if trace is not None:
        trace.update(state="started" if len(participants) else "not_needed", rows=len(participants),
                     events=int(np.sum(response)))
    raw = pd.Series(1.0, index=first, dtype=float)
    if len(participants):
        matrix = model_matrix(participants, numeric, categorical, interactions=interactions)
        probabilities = fit_firth_logistic(matrix, response, **firth, diagnostics=trace)
        if trace is not None:
            trace["state"] = "forming_weights"
        if not np.isfinite(probabilities).all() or (probabilities <= 0).any() or (probabilities >= 1).any():
            raise ModelFailure("Firth 模型给出不可用的保留概率。", failure_type="invalid_weight")
        late = pd.Series(float(response.mean()) / probabilities[response],
                         index=participants.loc[response, "stay_id"])
        raw = pd.concat((raw, late)).reindex(retained)
    if trace is not None:
        trace["state"] = "forming_weights"
        trace["retained"] = len(raw)
    output = (*truncate_weights(raw, settings), 0)
    if trace is not None:
        trace["state"] = "completed" if len(participants) else "not_needed"
    return output


def action_d15(ctx):
    from task03_d15 import (CORE_BASELINE, CORE_NUMERIC, CORE_TIME_VARYING, EXTRA_FIELDS, baseline_groups,
                            pool_categories, separation_rows, stratification_rows, support_variables)
    from task03_firth import FirthModelError

    settings = confirmed_settings(ctx)
    supplement = ctx.task["design_supplement"]
    reference_model = supplement["b_model"]
    if reference_model not in {"linear", "prespecified_spline"} or supplement["minimum_level_count"] < 1:
        raise StepError("D15 模型或分类水平合并的配置无效。")
    adjusted = reference_model == "prespecified_spline"
    grace, block, delays = horizons(ctx)
    results = {}
    separation, stratification = [], []

    with ctx.connect() as db:
        setup_design(ctx, db, grace, max(delays), block, d15=True)
        for role in ("primary", "replication"):
            ctx.log_progress(f"D15 {role} 开始核查第二段风险集并计算 Firth 稳定化权重。")
            baseline, risk = role_data(db, role, settings, supplemental_fields=EXTRA_FIELDS)
            categories = baseline_groups(baseline, supplement)
            stratification.extend(stratification_rows(ctx, role, categories))

            original = baseline.assign(a_exception_time=baseline["a_exception_time_original"])
            _, _, old_risk, old_event = strategy_a_risk(original, risk, block)
            _, original_categories = covariate_names(role)
            timerisk_categories = tuple("tv_" + name for name in TV_CATEGORICAL)
            old_group = old_risk.merge(baseline[list(original_categories)], left_on="stay_id", right_index=True,
                                       how="left", validate="one_to_one")
            separation.extend(separation_rows(ctx, role, old_group, (*original_categories, *timerisk_categories),
                                              old_event, "original_model"))

            first, retained, observations, response = strategy_a_risk(baseline, risk, block)
            unpooled, unexpected_nodes = support_variables(categories, observations, supplement)
            pooled = pool_categories(unpooled, supplement, settings["admission_to_t0_hours_categories"])
            d15_categories = (*CORE_BASELINE, *CORE_TIME_VARYING)
            separation.extend(separation_rows(ctx, role, unpooled, d15_categories, response, "d15_unpooled"))
            separation.extend(separation_rows(ctx, role, pooled, d15_categories, response, "d15_pooled"))
            changed = set(old_risk["stay_id"]).symmetric_difference(observations["stay_id"])
            ctx.details.append(f"- {role} 的历史第二段风险集有 {ctx.mask(len(old_risk))} 人，"
                               f"D15 风险集有 {ctx.mask(len(observations))} 人，成员差异 {ctx.mask(len(changed))} 人。")

            attempt = {"label": "d15_firth", "propensity": None, "metrics": {}, "errors": []}
            results[role] = [attempt]
            a_weights = None
            try:
                if unexpected_nodes:
                    raise ModelFailure("第二段风险集出现已确认分类之外的节点状态。")
                a_weights = firth_a_weights(first, retained, pooled, response, CORE_NUMERIC,
                                            d15_categories, settings, supplement["firth"])
            except (FirthModelError, ModelFailure) as error:
                attempt["errors"].append(f"A 第二段保留模型：{error}")
            try:
                attempt["propensity"] = propensity_scores(baseline, role, settings, adjusted)
            except ModelFailure as error:
                attempt["errors"].append(f"倾向评分：{error}")
            balance_fields = ("cam_icu_status", "dnr_dni_status")
            if role == "primary":
                balance_fields += ("premorbid_walk", "premorbid_adl")
            for delay in delays:
                attempt["metrics"][delay] = metrics(baseline, risk, attempt["propensity"], a_weights,
                                                    role, delay, block, settings, adjusted,
                                                    balance_fields=balance_fields)

    ctx.write_csv(ctx.aggregate("supplement_separation"), (
        "era_role", "representation", "covariate", "level", "risk_set", "responded", "not_responded", "pattern",
    ), separation)
    ctx.write_csv(ctx.aggregate("supplement_strata"), (
        "era_role", "covariate", "level", "patients", "recorded_early_oob", "without_recorded_early_oob",
    ), stratification)
    verify_reference_b(ctx, results, reference_model)
    diagnostic_tables(ctx, results, delays, grace, settings, supplemental=True)

    ctx.details.extend([
        "- D15 用评估时点的临床达标状态判定 D4。之后同一活动段的离床记录可以改变该段活动分类，"
        "评估节点的临床状态仍作为允许理由依据。原阶段结果与风险集诊断均保留。",
        "- A 仅在第二段风险集用指定核心变量拟合 Firth logistic，分子仍是同一风险集的经验保留比例。"
        "第一段已符合方案者的截断前权重为 1。A 和 B 继续分别作组内 P1–P99 截断。",
        "- 有序稀疏水平合并至相邻且人数较多的层。相邻层人数相同时用较低层。"
        "无序稀疏水平汇入其他。分离表同时列出原模型、合并前及合并后的分类汇总。",
        f"- B 和倾向评分沿用历史 `{reference_model}` 设定。B 的保留人数、有效样本量及权重分布与原汇总一致。"
        "SMD 继续检查全部基线协变量。",
    ])
    all_pass = True
    for role, (attempt,) in results.items():
        ctx.details.extend(f"- {role}：{error}" for error in attempt["errors"])
        for delay, result in attempt["metrics"].items():
            check_names = ["无法评估" if passed is None else "通过" if passed else "未通过" for passed in result["checks"]]
            violations = [var for var, value, _ in result["smd"] if value is None or value >= settings["smd_max"]]
            suffix = f"。SMD 超标或不可评估字段 {', '.join(violations)}" if violations else ""
            ctx.details.append(f"- {role} A vs B-{delay} h 的阳性、有效样本量及平衡依次为 {'、'.join(check_names)}{suffix}。")
            all_pass &= result["passed"]
            if attempt["propensity"] is not None:
                graph = plot_overlap(ctx, role, delay, attempt["propensity"], settings, supplemental=True)
                ctx.details.append(f"- {role} B-{delay} h 倾向评分重叠图。 [{Path(graph).name}]({graph})")
    if not all_pass:
        raise StepError("D15 设计诊断未全部通过，停止进一步模型调整。")


ICH_INTERACTIONS = ("ich_ivh", "ich_infratentorial")
D19_PROXIES = ("admission_location", "prior_support_discharge", "charlson_dementia")


def restricted_baseline_spec():
    numeric = tuple(name for name in BASE_NUMERIC if name != "limb_strength_min")
    categorical = (*BASE_CATEGORICAL, "limb_strength_min", *ICH_INTERACTIONS, *D19_PROXIES[1:])
    return numeric, categorical


def restricted_covariates(baseline, role, minimum_motor):
    motor = numeric_covariate(baseline["gcs_motor"])
    d18 = baseline["invasive_ventilation"].eq(False).fillna(False) & motor.ge(minimum_motor)
    if not d18.all():
        raise StepError("D19 人群存在不符合 D18 的基线记录。")
    types = baseline["stroke_type"].astype("string")
    if not types.isin(["ischemic", "ich"]).all():
        raise StepError("D19 人群包含无法处理的卒中类型。")
    for name in ICH_INTERACTIONS:
        values = baseline[name].astype("boolean") if role == "primary" else pd.Series(pd.NA, index=baseline.index, dtype="boolean")
        baseline[name] = values.mask(types.eq("ischemic"), False)
    strength = numeric_covariate(baseline["limb_strength_min"])
    if (strength.notna() & (~strength.between(0, 5) | strength.mod(1).ne(0))).any():
        raise StepError("D19 肌力等级超出经确认的 0–5 级范围。")
    baseline["limb_strength_min"] = strength.astype("Int64")


def restricted_a_weights(baseline, risk, block, settings, supplement, *, additional_categorical=(),
                         diagnostics=None, numerical=None):
    from task03_d15 import (CORE_BASELINE, CORE_NUMERIC, CORE_TIME_VARYING, baseline_groups,
                            pool_categories, support_variables)

    categories = baseline_groups(baseline, supplement)
    first, retained, observations, response = strategy_a_risk(baseline, risk, block)
    unpooled, unexpected_nodes = support_variables(categories, observations, supplement)
    if unexpected_nodes:
        raise ModelFailure("第二段风险集出现已确认分类之外的节点状态。", failure_type="unexpected_node_state")
    additions = ("limb_strength_min", *ICH_INTERACTIONS, *D19_PROXIES, *additional_categorical)
    pooled = pool_categories(unpooled, supplement, settings["admission_to_t0_hours_categories"])
    for field in additions:
        pooled[field] = pooled["stay_id"].map(baseline[field])
    categorical = (*tuple(name for name in CORE_BASELINE if name != "limb_strength_group"),
                   *CORE_TIME_VARYING, *additions)
    return firth_a_weights(first, retained, pooled, response, CORE_NUMERIC, categorical, settings,
                           supplement["firth"] | (numerical or {}).get("a_firth", {}), interactions=ICH_INTERACTIONS,
                           diagnostics=diagnostics)


def select_restricted_window(ctx, delays, adherence, primary, settings):
    longest = max(delays)
    threshold = settings["delay_min_adherent_per_arm"]
    if longest not in adherence:
        return None
    if min(adherence[longest]) < threshold:
        ctx.details.append(f"- {longest} 小时比较有组别的按方案人数不足 {threshold}。")
        return min(delays)
    ess_rows = primary["metrics"][longest]["ess"]
    if len(ess_rows) != 2:
        return None
    return longest if all(value / n >= settings["ess_ratio_min"] for _, n, value in ess_rows) else min(delays)


def action_d19(ctx):
    from task03_firth import FirthModelError

    settings = confirmed_settings(ctx)
    restricted = ctx.task["design_restricted"]
    supplement = ctx.task["design_supplement"]
    if (restricted["minimum_motor"] != 5 or restricted["b_model"] != "prespecified_spline"
            or (restricted["gate_max_smd"], restricted["adjustment_smd"]) != (0.20, 0.10)):
        raise StepError("D18–D21 的目标人群、模型或平衡阈值配置不一致。")
    sources = {
        "analysis_population": restricted["population_key"], "baseline_covariates": restricted["baseline_key"],
        "tv_covariates": restricted["tv_key"], "grid": restricted["grid_key"], "exposure": restricted["exposure_key"],
    }
    grace, block, delays = horizons(ctx)
    specification = restricted_baseline_spec()
    balance_fields = ("cam_icu_status", "dnr_dni_status")
    results = {}
    with ctx.connect() as db:
        setup_design(ctx, db, grace, max(delays), block, d15=True, sources=sources)
        validated = {}
        for role in ("primary", "replication"):
            baseline, risk = role_data(db, role, settings, baseline_spec=specification,
                                       supplemental_fields=("prior_invasive_ventilation", "prior_vasopressor",
                                                            "prior_evd", *balance_fields))
            restricted_covariates(baseline, role, restricted["minimum_motor"])
            validated[role] = baseline, risk
        adherence = adherence_table(ctx, db, delays, output_key="restricted_adherence")
        for role, (baseline, risk) in validated.items():
            ctx.log_progress(f"D19 {role} 开始在 D18 人群拟合预设权重模型。")
            attempt = {"label": "d19_prespecified", "propensity": None, "metrics": {}, "errors": []}
            results[role] = [attempt]
            try:
                attempt["propensity"] = propensity_scores(baseline, role, settings, True,
                                                           baseline_spec=specification, interactions=ICH_INTERACTIONS)
            except ModelFailure as error:
                attempt["errors"].append(f"倾向评分：{error}")
            a_weights = None
            try:
                a_weights = restricted_a_weights(baseline, risk, block, settings, supplement)
            except (ModelFailure, FirthModelError) as error:
                attempt["errors"].append(f"A 第二段保留模型：{error}")
            for delay in delays:
                result = metrics(baseline, risk, attempt["propensity"], a_weights, role, delay, block, settings,
                                 True, balance_fields=balance_fields, baseline_spec=specification,
                                 interactions=ICH_INTERACTIONS)
                attempt["metrics"][delay] = result
                if result["error"]:
                    attempt["errors"].append(f"B-{delay} 小时：{result['error']}")

    diagnostic_tables(ctx, results, delays, grace, settings, restricted=restricted)
    primary = results["primary"][0]
    selected_delay = select_restricted_window(ctx, delays, adherence, primary, settings)
    selected = primary["metrics"].get(selected_delay)
    adjustments = []
    if selected is not None and len(selected["ess"]) == 2:
        smaller = min(n for _, n, _ in selected["ess"])
        adjustments.extend((selected_delay, var, display_diagnostic(ctx, value, smaller))
                           for var, value, _ in selected["smd"]
                           if value is not None and value > restricted["adjustment_smd"])
    ctx.write_csv(ctx.aggregate("restricted_adjustment"), ("delay_hours", "variable", "abs_smd"), adjustments)
    ctx.details.extend([
        "- 目标人群限于 t0 时无有创通气且 GCS 运动分至少 5 分。保留原阶段与 D15 的报告和图。",
        "- A 延用 D15 第二段 Firth 模型，B 延用 D13–D14 的互补对数权重和预设样条。"
        "肌力 0–5 各级及缺失单独编码。两组都纳入入院来源、既往一年支持性出院去向和痴呆诊断。",
        "- 脑室出血及幕下部位均包含卒中类型交互。缺血性卒中赋零，脑出血未知单列。"
        "时间外重复没有影像文本，脑出血的两项状态均为未知。结构性相同模型列按可估计秩处理。",
        "- 本轮主模型与平衡诊断使用当前适用的基线变量。NIHSS 留作有该指标的缺血性卒中敏感性分析，"
        "移除病前功能文本与血肿体积。模型与诊断保持结局盲态。",
    ])
    blocked = []
    for role, (attempt,) in results.items():
        ctx.details.extend(f"- {role}：{error}" for error in attempt["errors"])
        for delay, result in attempt["metrics"].items():
            positive, effective, _ = result["checks"]
            words = ["无法评估" if value is None else "通过" if value else "未通过" for value in (positive, effective)]
            high = [var for var, value, _ in result["smd"] if value is not None and value > restricted["gate_max_smd"]]
            unknown = [var for var, value, _ in result["smd"] if value is None]
            if high:
                blocked.append((role, delay, high))
            ctx.details.append(f"- {role} A vs B-{delay} h 的阳性和有效样本量依次为 {'、'.join(words)}。")
            if high:
                ctx.details.append(f"- {role} B-{delay} h 停止阈值超标字段为 {', '.join(high)}。")
            if unknown:
                ctx.details.append(f"- {role} B-{delay} h 无法评估平衡的字段为 {', '.join(unknown)}。")
            if attempt["propensity"] is not None:
                graph = plot_overlap(ctx, role, delay, attempt["propensity"], settings, restricted=True)
                ctx.details.append(f"- {role} B-{delay} h 倾向评分重叠图。 [{Path(graph).name}]({graph})")
    if selected_delay is not None:
        ctx.details.append(f"- 按 4.2，本轮主分析暂缓窗口为 {selected_delay} 小时。")
    else:
        ctx.details.append("- 4.2 所需的按方案人数或最终有效样本量未齐，主分析暂缓窗口待定。")
    filename = ctx.aggregate("restricted_adjustment").name
    ctx.details.append(f"- 主比较绝对 SMD 高于 {restricted['adjustment_smd']:.2f} 的字段单列。 [{filename}]({filename})")
    if blocked:
        raise StepError(f"D19 至少一个比较的绝对 SMD 高于 {restricted['gate_max_smd']:.2f}，按决定停止。")
    if selected is None or not all(selected["checks"][:2]) or any(value is None for _, value, _ in selected["smd"]):
        raise StepError("D19 存在无法评估的平衡结果，或主比较未达到阳性或有效样本量门槛。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--d15", action="store_true", help="Run the signed D15 supplement in separate outputs.")
    modes.add_argument("--d19", action="store_true", help="Run the signed restricted-population D19 design.")
    args = parser.parse_args()
    if args.d15:
        raise SystemExit(run_step(Path(__file__).name, "3.6 D15 设计诊断补充", action_d15, summary_key="supplement_design"))
    if args.d19:
        raise SystemExit(run_step(Path(__file__).name, "3.6 D19 限定人群设计诊断", action_d19, summary_key="restricted_design"))
    raise SystemExit(run_step(Path(__file__).name, "3.6 设计阶段诊断", action, summary_key="design_diagnostics"))

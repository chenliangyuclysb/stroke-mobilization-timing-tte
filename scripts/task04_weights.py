"""Replay the locked D19 24-hour weights and resample complete patient records."""

import csv
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pandas as pd

from task03_common import StepError
from task03_firth import FirthModelError


design = import_module("03e_design_diagnostics")
ROLE = "primary"
ARMS = ("A", "B")
EXTRA_FIELDS = ("prior_invasive_ventilation", "prior_vasopressor", "prior_evd", "dnr_dni_status")


class WeightModelFailure(Exception):
    """An estimation failure eligible for the locked bootstrap failure handling."""

    def __init__(self, message, *, stage="unknown", failure_type="unclassified", diagnostics=None):
        super().__init__(message)
        self.stage = stage
        self.model = stage
        self.failure_type = failure_type
        self.reason = {
            "non_convergence": "nonconvergence",
            "insufficient_rank": "rank_deficient",
            "singular_information": "rank_deficient",
            "separation": "separation",
            "invalid_weight": "nonfinite_weights",
            "boundary_probability": "nonfinite_weights",
            "degenerate_response": "empty_level",
        }.get(failure_type, "other")
        self.diagnostics = {} if diagnostics is None else {key: record.copy() for key, record in diagnostics.items()}


def numerical_options(requested, supplement):
    if requested is None:
        return {}
    iterations = {"a_firth": {"max_iterations": supplement["firth"]["max_iterations"],
                              "max_step_halvings": supplement["firth"]["max_step_halvings"]},
                  "b_denominator": {"maxiter": 100}, "b_numerator": {"maxiter": 100}}
    tolerances = {"a_firth": "score_tolerance", "b_denominator": "tol", "b_numerator": "tol"}
    if not isinstance(requested, dict) or requested.keys() - iterations.keys():
        raise StepError("TASK_04 权重数值设置包含未获准的求解阶段。")
    for stage, options in requested.items():
        limits = iterations[stage]
        if not isinstance(options, dict) or options.keys() - {*limits, tolerances[stage]}:
            raise StepError("TASK_04 权重数值设置包含未获准的参数。")
        for key, value in options.items():
            if key in limits:
                valid = type(value) is int and value >= limits[key]
            else:
                valid = type(value) in (int, float) and np.isfinite(value) and value > 0
            if not valid:
                raise StepError("TASK_04 权重数值设置的取值不在允许范围。")
    return requested


def load_design(ctx):
    task = ctx.config["task_03"]
    fixed = task["design_restricted"]
    final = task["design_final"]
    inputs = SimpleNamespace(config=ctx.config, task=task, derived=ctx.derived, bind_parquet=ctx.bind_parquet)
    settings = design.confirmed_settings(inputs)
    grace, block, delays = design.horizons(inputs)
    if ((grace, block, final["main_comparison_hours"]) != (24, 12, 24) or 24 not in delays
            or fixed["b_model"] != "prespecified_spline" or fixed["minimum_motor"] != 5):
        raise StepError("TASK_04 的人群、窗口或权重模型与锁定设计不一致。")
    sources = {"analysis_population": final["population_key"], "baseline_covariates": fixed["baseline_key"],
               "tv_covariates": fixed["tv_key"], "grid": fixed["grid_key"], "exposure": fixed["exposure_key"]}
    with ctx.connect() as db:
        design.setup_design(inputs, db, grace, grace, block, d15=True, sources=sources, roles=(ROLE,))
        other, = db.execute("SELECT count(*) FROM ccw_population WHERE era_role IS DISTINCT FROM 'primary'").fetchone()
        if other:
            raise StepError("TASK_04 的定稿人群包含主分析以外的年代角色。")
        baseline, risk = design.role_data(db, ROLE, settings, baseline_spec=design.restricted_baseline_spec(),
                                          supplemental_fields=EXTRA_FIELDS)
    design.restricted_covariates(baseline, ROLE, fixed["minimum_motor"])
    return baseline, risk, settings | {"main_hours": grace, "block_hours": block}, task["design_supplement"]


def fit_weights(baseline, risk, settings, supplement, *, diagnostics=None, numerical=None):
    """Fit the original D19 A and B weight models in one supplied patient sample."""
    main, block = settings["main_hours"], settings["block_hours"]
    if (main, block) != (24, 12) or baseline.index.name != "stay_id" or not baseline.index.is_unique:
        raise StepError("TASK_04 权重输入没有唯一的患者抽样键或锁定窗口。")
    numerical = numerical_options(numerical, supplement)
    trace = {}
    fallback_stage = "a_firth"
    try:
        _, a_weights, _ = design.restricted_a_weights(baseline, risk, block, settings, supplement,
                                                      diagnostics=trace, numerical=numerical)
        fallback_stage = "b_denominator"
        hazard, _ = design.pooled_hazards(baseline, risk, ROLE, main, block, settings, True,
                                          baseline_spec=design.restricted_baseline_spec(),
                                          interactions=design.ICH_INTERACTIONS,
                                          diagnostics=trace, numerical=numerical)
        a_censor, b_censor = design.clone_flags(baseline, main)
        trace["b_denominator"]["state"] = "forming_weights"
        trace["b_denominator"]["retained"] = int(b_censor.isna().sum())
        _, b_weights = design.strategy_b_weights(hazard, b_censor, settings)
        trace["b_denominator"]["state"] = "completed"
    except (design.ModelFailure, FirthModelError) as error:
        failure_type = error.failure_type
        if failure_type in {"invalid_input", "unexpected_node_state"}:
            raise StepError(str(error)) from None
        active = [stage for stage, result in trace.items()
                  if result.get("state") in {"started", "forming_survival", "forming_weights"}]
        stage = active[-1] if active else fallback_stage
        traced = trace.setdefault(stage, {})
        traced["failure_type"] = failure_type
        traced["failure_state"] = traced.get("state", "preparing_model")
        traced["state"] = "failed"
        raise WeightModelFailure(str(error), stage=stage, failure_type=failure_type, diagnostics=trace) from None
    finally:
        if diagnostics is not None:
            diagnostics.update(trace)
    weights = {"A": a_weights, "B": b_weights}
    for arm, censor in zip(ARMS, (a_censor, b_censor)):
        observed = weights[arm]
        retained = baseline.index[censor.isna()]
        if not observed.index.equals(retained) or not np.isfinite(observed).all() or (observed <= 0).any():
            raise StepError("TASK_04 截断权重与按方案保留克隆不一致。")
    return weights


def verify_full_sample(ctx, weights):
    """Verify exact counts and stored aggregate precision before endpoint analysis."""
    main = str(ctx.config["task_03"]["design_final"]["main_comparison_hours"])

    def reference_rows(key):
        path = ctx.aggregate(key)
        if not path.is_file():
            raise StepError("TASK_04 缺少已锁定的 D19 汇总核验文件。")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in csv.DictReader(handle)
                    if row["era_role"] == ROLE and row["delay_hours"] == main and row["arm"] in ARMS
                    and (key == "restricted_adherence" or
                         (row["model"] == "d19_prespecified" and row["purpose"] == "strategy_end"))]
        if len(rows) != 2 or {row["arm"] for row in rows} != set(ARMS):
            raise StepError("TASK_04 D19 汇总未包含两个唯一的参考策略组。")
        return {row["arm"]: row for row in rows}

    adherence = reference_rows("restricted_adherence")
    effective = reference_rows("restricted_ess")
    for arm in ARMS:
        size = len(weights[arm])
        value = design.ess(weights[arm])
        if not size or value is None:
            raise StepError("TASK_04 全样本未产生可用的策略权重。")
        count = ctx.mask(size)
        if (count != adherence[arm]["retained"] or count != effective[arm]["retained"]
                or design.display_diagnostic(ctx, value, size) != effective[arm]["kish_ess"]
                or design.display_diagnostic(ctx, value / size, size) != effective[arm]["ess_ratio"]):
            raise StepError("TASK_04 全样本重算与锁定的 D19 按方案人数或有效样本量不一致。")


def resample_patients(baseline, risk, outcome, positions):
    """Copy all rows for each sampled patient and relabel each draw as one cluster."""
    positions = np.asarray(positions)
    n = len(baseline)
    if (not n or positions.shape != (n,) or not np.issubdtype(positions.dtype, np.integer)
            or np.any(positions < 0) or np.any(positions >= n)):
        raise StepError("TASK_04 患者自助抽样的位置或长度无效。")
    index = baseline.index
    if (index.name != "stay_id" or not index.is_unique or index.hasnans
            or not outcome.index.is_unique or len(outcome) != n or not outcome.index.isin(index).all()):
        raise StepError("TASK_04 患者与关联记录的索引不一致。")
    if "_draw_id" in risk.columns or not {"stay_id", "node_time"}.issubset(risk.columns):
        raise StepError("TASK_04 时变协变量缺少支持患者重抽样的键。")
    risk_counts = risk.groupby("stay_id", sort=False).size()
    if (not index.isin(risk_counts.index).all() or len(risk_counts) != n
            or risk["stay_id"].isna().any() or risk.duplicated(["stay_id", "node_time"]).any()):
        raise StepError("TASK_04 时变协变量与整位患者的观察时段不一致。")

    originals = index.take(positions)
    draw_index = pd.RangeIndex(1, n + 1, name="stay_id")
    sampled_baseline = baseline.iloc[positions].copy()
    sampled_baseline.index = draw_index
    sampled_outcome = outcome.reindex(originals).copy()
    sampled_outcome.index = draw_index
    draws = pd.DataFrame({"stay_id": originals, "_draw_id": draw_index})
    sampled_risk = draws.merge(risk, on="stay_id", how="inner", sort=False, validate="many_to_many")
    sampled_risk["stay_id"] = sampled_risk.pop("_draw_id")
    sampled_risk = sampled_risk.loc[:, risk.columns].sort_values(["stay_id", "node_time"], kind="stable").reset_index(drop=True)
    if len(sampled_risk) != risk_counts.reindex(originals).sum():
        raise StepError("TASK_04 自助抽样未保留每次患者抽选的全部观察时段。")
    return sampled_baseline, sampled_risk, sampled_outcome

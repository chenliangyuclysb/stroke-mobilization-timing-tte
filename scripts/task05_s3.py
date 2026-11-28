"""Audit the S3 censoring classifications without refitting any model."""

import re
from types import SimpleNamespace

from task03_common import StepError, sql_literal, write_atomic
from task04_weights import ROLE, design


CHECK_HEADING = "## TASK_05 S3 删失核实"


def audit_s3(ctx):
    """Count classification switches locally using the locked D25 event rule."""
    task = ctx.config["task_03"]
    settings = task["design"]
    original = set(settings["allowed_reason_node_statuses"])
    expanded = set(settings["allowed_reason_node_statuses_sensitivity"])
    if original >= expanded or not original.issubset(expanded) or expanded - original != {"unknown_activity"}:
        raise StepError("S3 的节点规则与已发布分析不一致。")

    restricted = task["design_restricted"]
    inputs = SimpleNamespace(config=ctx.config, task=task, derived=ctx.derived, bind_parquet=ctx.bind_parquet)
    grace, block, delays = design.horizons(inputs)
    delay = task["design_final"]["main_comparison_hours"]
    if delay not in delays:
        raise StepError("S3 的比较窗口缺少锁定配置。")
    sources = {
        "analysis_population": task["design_final"]["population_key"],
        "baseline_covariates": restricted["baseline_key"],
        "tv_covariates": restricted["tv_key"],
        "grid": restricted["grid_key"],
        "exposure": restricted["exposure_key"],
    }
    additional = ", ".join(sql_literal(value) for value in sorted(expanded - original))
    with ctx.connect() as db:
        design.setup_design(inputs, db, grace, delay, block, d15=True, sources=sources, roles=(ROLE,))
        n, unique, changed, lost = db.execute(f"""
            WITH additional_reason AS (
                SELECT e.stay_id, min(g.node_time) AS reason_time
                FROM ccw_events e JOIN ccw_grid g USING (subject_id, hadm_id, stay_id)
                WHERE g.node_time BETWEEN e.t0 AND e.a_end AND g.stability_status IN ({additional})
                GROUP BY e.stay_id
            ), classifications AS (
                SELECT e.stay_id,
                       NOT coalesce(e.first_oob_time <= e.a_end OR e.a_exception_time <= e.a_end, FALSE)
                           AS main_censored,
                       NOT coalesce(e.first_oob_time <= e.a_end
                           OR least(e.a_exception_time, r.reason_time) <= e.a_end, FALSE)
                           AS s3_censored
                FROM ccw_events e LEFT JOIN additional_reason r USING (stay_id)
            )
            SELECT count(*), count(DISTINCT stay_id),
                   count(*) FILTER (WHERE main_censored IS DISTINCT FROM s3_censored),
                   count(*) FILTER (WHERE NOT main_censored AND s3_censored)
            FROM classifications
        """).fetchone()
    if not n or n != unique or lost or not 0 <= changed <= n:
        raise StepError("S3 克隆状态核验失败。")
    return changed


def annotate_sensitivity(ctx, changed):
    """Keep the published analyses intact and update only the S3 verification note."""
    path = ctx._file("out_aggregate", ctx.config["task_04"]["d29"]["files"]["sensitivity"])
    content = path.read_text(encoding="utf-8")
    if not re.search(r"(?m)^\| S3 ·", content):
        raise StepError("S3 的已发布结果未找到。")
    note = [CHECK_HEADING, "", f"- S3 规则下改变删失状态的 A 组克隆数 **{ctx.mask(changed)}**。"]
    original = re.sub(rf"(?ms)\n*^{re.escape(CHECK_HEADING)}\n.*?(?=^## |\Z)", "\n", content)
    document = original.rstrip() + "\n\n" + "\n".join(note) + "\n"
    write_atomic(path, lambda handle: handle.write(document))

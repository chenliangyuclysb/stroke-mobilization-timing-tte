"""Summarize why D7 drainage nodes are or are not classifiable."""

from importlib import import_module
from math import ceil, floor
from pathlib import Path

from task03_common import StepError, run_step


ROLES = ("primary", "replication")
SCOPES = ("index_cohort", "index_t0")


def display_rate(ctx, n, denominator):
    if not 0 <= n <= denominator:
        raise StepError("引流诊断分子与分母未通过一致性核验。")
    threshold = ctx.config["privacy"]["min_cell"]
    if denominator < threshold:
        return ctx.mask(n), ctx.mask(denominator), "已遮盖"
    if n < threshold:
        upper = ceil(10000 * (threshold - 1) / denominator) / 100
        return ctx.mask(n), ctx.mask(denominator), f"≤{upper:.2f}%"
    if denominator - n < threshold:
        lower = floor(10000 * (denominator - threshold + 1) / denominator) / 100
        return "已遮盖", ctx.mask(denominator), f"≥{lower:.2f}%"
    return ctx.mask(n), ctx.mask(denominator), f"{n / denominator:.2%}"


def report_rows(ctx, db):
    invalid = db.execute("""
        SELECT COUNT(*) FROM grid_evd
        WHERE (evd_state = 'known' AND NOT has_any_status)
           OR (evd_state <> 'unknown' AND (attribution_unknown OR status_expired))
    """).fetchone()[0]
    if invalid:
        raise StepError("引流归因指标与 D7 在位节点判定不一致。")
    totals = db.execute("""
        SELECT c.era_role, scope, COUNT(*) AS present_nodes,
               COUNT(*) FILTER (WHERE g.evd_state = 'unknown') AS unknown_nodes,
               COUNT(*) FILTER (WHERE g.has_any_status) AS any_status,
               COUNT(*) FILTER (WHERE g.evd_state = 'unknown' AND g.attribution_unknown)
                   AS attribution_unknown,
               COUNT(*) FILTER (WHERE g.evd_state = 'unknown' AND g.status_expired)
                   AS expired_status,
               COUNT(*) FILTER (WHERE g.evd_state = 'unknown' AND g.attribution_unknown AND g.status_expired)
                   AS both_reasons,
               COUNT(*) FILTER (WHERE g.evd_state = 'unknown' AND NOT g.attribution_unknown AND NOT g.status_expired)
                   AS other_reasons
        FROM grid_evd g JOIN cohort c USING (stay_id)
        LEFT JOIN exposure e ON c.subject_id = e.subject_id
            AND c.hadm_id = e.hadm_id AND c.stay_id = e.stay_id
        CROSS JOIN (VALUES ('index_cohort'), ('index_t0')) scopes(scope)
        WHERE g.evd_state <> 'none' AND (scope = 'index_cohort' OR e.t0 IS NOT NULL)
        GROUP BY c.era_role, scope
    """).fetchall()
    counts = {(role, scope): values for role, scope, *values in totals}
    for role in ROLES:
        for scope in SCOPES:
            present, unknown, any_status, assignment, expired, both, other = counts.get(
                (role, scope), (0,) * 7,
            )
            if assignment + expired - both + other != unknown:
                raise StepError("引流未知原因未通过计数核验。")
            yield (role, scope, "any_status_record", "present_nodes", *display_rate(ctx, any_status, present))
            for metric, count in (
                ("attribution_unknown", assignment),
                ("assigned_status_older_than_12h", expired),
                ("other_unknown_reason", other),
            ):
                yield (role, scope, metric, "present_nodes", *display_rate(ctx, count, present))
                yield (role, scope, metric, "unknown_nodes", *display_rate(ctx, count, unknown))


def action(ctx):
    population = import_module("03f_population")
    with ctx.connect() as db:
        for name in ("cohort", "exposure"):
            ctx.bind_parquet(db, name, ctx.derived(name))
        population.drainage_nodes(ctx, db, diagnostics=True)
        rows = list(report_rows(ctx, db))
    ctx.write_csv(
        ctx.aggregate("supplement_drainage"),
        ("era_role", "cohort_scope", "metric", "denominator_definition", "n", "denominator", "proportion"),
        rows,
    )
    ctx.details.extend([
        "沿用 D7 的观察窗口及脑室和腰大池引流在位判定。分别报告全部队列和有 t0 的队列。",
        "状态记录覆盖指该次住院关联的 ICU 图表在节点时刻或之前有任一指定状态条目，归属、时效和取值不影响此项统计。",
        "归属不明反映设备槽位重叠、缺失或类型证据不足。超过 12 h 指设备可归属，"
        "最近一次匹配的非空状态超出有效期，且尚无新记录。",
        "同一节点上的不同引流可以产生重叠未知原因。其余未知节点单列。",
        "涉及低频计数时，比例只报告由遮盖阈值决定的保守上下界。",
    ])


if __name__ == "__main__":
    raise SystemExit(run_step(Path(__file__).name, "补充 E 引流状态归因", action))

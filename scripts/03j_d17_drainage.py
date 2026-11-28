"""Audit D7 unknown drainage nodes without changing cohort eligibility."""

from importlib import import_module
from pathlib import Path

from task03_common import StepError, run_step, sql_identifier, sql_literal


REASONS = (
    ("fewer_status_channels", "在位管数多于截至节点有状态记录的通道数"),
    ("unmapped_status", "状态值超出 TASK_02 词典（D7 接受归属明确的其他取值）"),
    ("status_after_node", "节点前无本次设备匹配记录，节点后才出现"),
    ("inferred_end_exceeds_last_record", "推断的在位区间结束超出末次关联记录"),
    ("crosscoded_same_slot", "EVD 与腰大池流程记录映射到同一通道"),
    ("fewer_fresh_status_channels", "在位管数多于前 12 小时有记录的通道数"),
    ("future_only_raw_status", "该次 ICU 首条状态记录晚于节点"),
    ("inferred_after_last_record", "推断的区间已结束，但节点回看窗仍与在位区间重叠"),
    ("no_linked_end_evidence", "缺少确定在位结束所需的关联记录"),
    ("lumbar_type_expired", "腰大池类型记录超过实现中的 12 小时限制"),
    ("recent_status_conflict_or_blank", "最近匹配的状态记录冲突或为空"),
    ("fresh_same_slot_before_episode", "同通道新鲜状态早于该次在位起点"),
    ("fresh_same_slot_after_episode", "同通道新鲜状态晚于该次在位终点"),
    ("unresolved_episode_raw_nonblank", "未知设备有归属该在位区间的非空新鲜原始状态"),
    ("unresolved_episode_collapsed_nonblank", "未知设备有归并后非空新鲜候选状态"),
    ("latest_status_conflicting", "原实现把最近同刻状态归并为空"),
    ("latest_status_blank", "最近同刻状态原始记录为空"),
    ("argmax_missing_with_candidate", "最近候选非空但按时点取值缺失"),
    ("other_episode_has_status", "其他在位设备有新鲜状态"),
    ("same_clinical_state_multiple_labels", "同刻不同状态词在决定 6 下等价"),
    ("conflicting_clinical_states", "同刻状态词在决定 6 下确有分歧"),
)


def report_rows(ctx, db):
    reason_columns = [f"coalesce(g.{sql_identifier('d17_' + code)}, FALSE)" for code, _ in REASONS]
    metrics = [
        f"({sql_literal(code)}, {expression})"
        for (code, _), expression in zip(REASONS, reason_columns, strict=True)
    ]
    metrics.append(f"('other', NOT ({' OR '.join(reason_columns)}))")
    counts = db.execute(f"""
        SELECT c.era_role, scope, focus, code, count(*) FILTER (WHERE tagged), count(*)
        FROM grid_evd g JOIN cohort c USING (stay_id)
        LEFT JOIN exposure e ON (c.subject_id, c.hadm_id, c.stay_id) = (e.subject_id, e.hadm_id, e.stay_id)
        CROSS JOIN (VALUES ('index_cohort'), ('index_t0')) cohorts(scope)
        CROSS JOIN (VALUES ('all_unknown'), ('prior_other_unknown')) focuses(focus)
        CROSS JOIN LATERAL (VALUES {", ".join(metrics)}) reasons(code, tagged)
        WHERE g.evd_state = 'unknown' AND (scope = 'index_cohort' OR e.t0 IS NOT NULL)
          AND (focus = 'all_unknown' OR NOT (g.attribution_unknown OR g.status_expired))
        GROUP BY c.era_role, scope, focus, code
        ORDER BY c.era_role, scope, focus, code
    """).fetchall()
    if not counts:
        raise StepError("D17 缺少可核验的未知节点范围。")
    labels = dict(REASONS) | {"other": "其他或未匹配到所列证据"}
    for role, scope, focus, reason, n, denominator in counts:
        yield (role, scope, focus, reason, labels[reason], ctx.mask(n), ctx.mask(denominator))


def action(ctx):
    population = import_module("03f_population")
    with ctx.connect() as db:
        for name in ("cohort", "exposure"):
            ctx.bind_parquet(db, name, ctx.derived(name))
        population.drainage_nodes(ctx, db, diagnostics=True, normalize_status_ties=False)
        rows = list(report_rows(ctx, db))
    ctx.write_csv(
        ctx.aggregate("drainage_d17"),
        ("era_role", "cohort_scope", "denominator_definition", "reason", "description", "n", "denominator"),
        rows,
    )
    return [
        "同时报告全部未知节点及上轮归为其他原因的未知节点，分别列出全部队列和有 t0 的队列。",
        "证据标记可以重叠。其他项仅包括未命中任何所列标记者。",
        "同通道记录与在位起止时间的差异用于归因核查，不会在本步骤改变 D7 判定。",
    ]


if __name__ == "__main__":
    raise SystemExit(run_step(Path(__file__).name, "D17 引流状态归因复核", action))

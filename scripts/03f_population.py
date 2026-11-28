"""Build the phase-one research populations using D1, D3, and D7."""

from importlib import import_module
from pathlib import Path

from task03_common import StepError, run_step


ROLES = ('primary', 'replication', 'sensitivity')


def drainage_nodes(ctx, db, *, diagnostics=False, normalize_status_ties=True):
    options = ctx.task['eligibility']['drainage']
    if (options['scope'], options['include_lumbar'], options['presence_rule'], options['patient_rule']) != (
            'all_index_cohort', True, 'overlap_node_lookback', 'all_present_nodes_known'):
        raise StepError('引流可判定配置与 D7 不一致。')
    grid = ctx.config['time_grid']
    start = int(grid['t0_min_hours_after_admission'])
    block = int(grid['block_hours'])
    lookback = int(grid['lookback_hours'])
    followup = int(options['t0_followup_hours'])
    db.execute(f'''
        CREATE TEMP TABLE grid_nodes AS
        WITH bounds AS (
            SELECT c.stay_id, c.admittime + INTERVAL {start} HOUR AS first_node,
                   c.intime, least(c.outtime, e.t0 + INTERVAL {followup} HOUR) AS stop_at
            FROM cohort c LEFT JOIN exposure e USING (subject_id, hadm_id, stay_id)
            WHERE c.era_role IN ('primary', 'replication')
              AND c.outtime >= c.admittime + INTERVAL {start} HOUR
        )
        SELECT b.stay_id, s.node_time,
               greatest(b.intime, s.node_time - INTERVAL {lookback} HOUR) AS lookback_start
        FROM bounds b, LATERAL generate_series(b.first_node, b.stop_at, INTERVAL {block} HOUR) s(node_time)
        WHERE s.node_time >= b.intime
    ''')
    predecessor = import_module('02b_time_grid')
    predecessor.clinical_roles(ctx, db)
    ctx.bind_parquet(db, 'chart_items', ctx.derived('chart_items'))
    db.execute('''
        CREATE TEMP TABLE grid_chart AS
        SELECT e.stay_id, e.charttime, e.storetime, e.itemid, e.value
        FROM chart_items e JOIN cohort c USING (subject_id, hadm_id, stay_id)
        WHERE e.charttime >= c.admittime
          AND c.era_role IN ('primary', 'replication')
          AND EXISTS (SELECT 1 FROM grid_item_roles r WHERE r.itemid = e.itemid
                      AND starts_with(r.role, 'neuro_drain_'))
    ''')
    predecessor.evd_measures(
        ctx, db, ctx.config['task_02']['grid_rules'], coverage=True, diagnostics=diagnostics,
        normalize_status_ties=normalize_status_ties,
    )
    db.execute('''
        CREATE TEMP TABLE drainage_by_stay AS
        SELECT stay_id, count(*) FILTER (WHERE evd_state <> 'none') AS present_nodes,
               count(*) FILTER (WHERE evd_state = 'known') AS known_nodes,
               bool_or(ventricular_present) AS has_ventricular,
               bool_or(lumbar_present) AS has_lumbar
        FROM grid_evd GROUP BY stay_id
    ''')


def people_rows(db):
    db.execute('''
        CREATE TEMP TABLE candidate_population AS
        SELECT c.subject_id, c.hadm_id, c.stay_id, c.stroke_type, c.era_role, e.t0,
               coalesce(n.premorbid_dependency, FALSE) AS dependency,
               coalesce(n.in_hospital_stroke_keyword, FALSE) AS onset_keyword,
               coalesce(d.present_nodes, 0) AS present_nodes, coalesce(d.known_nodes, 0) AS known_nodes,
               coalesce(d.has_ventricular, FALSE) AS has_ventricular,
               coalesce(d.has_lumbar, FALSE) AS has_lumbar
        FROM cohort c LEFT JOIN exposure e USING (subject_id, hadm_id, stay_id)
        LEFT JOIN note_features n USING (subject_id, hadm_id, stay_id)
        LEFT JOIN drainage_by_stay d USING (stay_id)
    ''')
    duplicates, = db.execute('''
        SELECT count(*) FROM (SELECT stay_id FROM candidate_population GROUP BY stay_id HAVING count(*) > 1)
    ''').fetchone()
    if duplicates:
        raise StepError('研究人群来源的 ICU 住院键重复。')


def drainage_report(ctx, db):
    rows = db.execute('''
        SELECT era_role, scope,
               count(*) FILTER (WHERE present_nodes > 0),
               count(*) FILTER (WHERE present_nodes > 0 AND known_nodes = present_nodes),
               count(*) FILTER (WHERE known_nodes > 0), sum(present_nodes), sum(known_nodes),
               count(*) FILTER (WHERE has_ventricular AND NOT has_lumbar),
               count(*) FILTER (WHERE has_lumbar AND NOT has_ventricular),
               count(*) FILTER (WHERE has_ventricular AND has_lumbar)
        FROM candidate_population
        CROSS JOIN (VALUES ('index_cohort'), ('index_t0')) scopes(scope)
        WHERE era_role IN ('primary', 'replication') AND (scope = 'index_cohort' OR t0 IS NOT NULL)
        GROUP BY era_role, scope ORDER BY era_role, scope
    ''').fetchall()
    minimum = ctx.task['eligibility']['evd_known_status_min']
    threshold = ctx.config['privacy']['min_cell']
    decisions = {}
    report = []
    for role, scope, patients, all_known, any_known, nodes, known_nodes, evd_only, lumbar_only, both in rows:
        if scope == 'index_cohort':
            decisions[role] = ('no_at_risk' if not patients else
                               'retain' if all_known / patients >= minimum else 'exclude')
        for metric, n, denominator in (
            ('all_present_nodes_known', all_known, patients),
            ('at_least_one_node_known', any_known, patients),
            ('known_present_nodes', known_nodes, nodes),
            ('ventricular_only', evd_only, patients),
            ('lumbar_only', lumbar_only, patients),
            ('both_drainage_types', both, patients),
        ):
            proportion = f'{n / denominator:.2%}' if min(n, denominator - n) >= threshold else f'<{threshold}'
            decision = decisions[role] if scope == 'index_cohort' and metric == 'all_present_nodes_known' else ''
            report.append((role, scope, metric, ctx.mask(n), ctx.mask(denominator), proportion, decision))
    if set(decisions) != {'primary', 'replication'}:
        raise StepError('D7 缺少主分析或时间外重复年代的队列。')
    ctx.write_csv(ctx.aggregate('drainage_coverage'),
                  ('era_role', 'denominator_definition', 'metric', 'n', 'denominator', 'proportion', 'decision'),
                  report)
    return decisions


def population_report(ctx, db, decisions):
    rule = ctx.task['eligibility']
    if not (rule['exclude_premorbid_dependency_primary'] and rule['keep_missing_premorbid_function']
            and rule['exclude_in_hospital_keyword_phase1'] and rule['exclude_evd_unknown_sensitivity']):
        raise StepError('研究人群设置与 D1、D3 或 D7 不一致。')
    db.execute('CREATE TEMP TABLE drain_decisions (era_role VARCHAR, exclude_drainage BOOLEAN)')
    db.executemany('INSERT INTO drain_decisions VALUES (?, ?)',
                   [(role, value == 'exclude') for role, value in decisions.items()])
    db.execute('''
        CREATE TEMP TABLE classified_population AS
        SELECT p.*, CASE
            WHEN p.era_role = 'sensitivity' THEN 'sensitivity_index'
            WHEN p.era_role = 'primary' AND dependency THEN 'premorbid_dependency'
            WHEN p.era_role = 'primary' AND onset_keyword THEN 'in_hospital_stroke_keyword'
            WHEN d.exclude_drainage AND present_nodes > 0 THEN 'drainage_excluded'
            ELSE 'included' END AS population_status
        FROM candidate_population p LEFT JOIN drain_decisions d USING (era_role)
        WHERE p.t0 IS NOT NULL
    ''')
    counts = {(role, status): n for role, status, n in db.execute('''
        SELECT era_role, population_status, count(*) FROM classified_population GROUP BY ALL
    ''').fetchall()}
    descriptors = db.execute('''
        SELECT era_role, stroke_type,
               CASE WHEN has_ventricular AND has_lumbar THEN 'both'
                    WHEN has_lumbar THEN 'lumbar_only' ELSE 'ventricular_only' END AS drainage_type,
               count(*) AS n, count(*) FILTER (WHERE known_nodes = present_nodes) AS all_known
        FROM classified_population WHERE population_status = 'drainage_excluded'
        GROUP BY ALL ORDER BY era_role, stroke_type, drainage_type
    ''').fetchall()
    ctx.write_csv(ctx.aggregate('drainage_excluded'), ('era_role', 'stroke_type', 'drainage_type', 'n',
                                                       'all_present_nodes_known'),
                  ((*row[:3], ctx.mask(row[3]), ctx.mask(row[4])) for row in descriptors))
    flow = []
    for role in ROLES:
        initial = sum(n for (group, _), n in counts.items() if role == group)
        flow.append((role, 'index_t0', ctx.mask(initial), '', '已核验'))
        if role == 'sensitivity':
            continue
        steps = ('premorbid_dependency', 'in_hospital_stroke_keyword') if role == 'primary' else ()
        remaining = initial
        for step in (*steps, 'drainage_excluded'):
            removed = counts.get((role, step), 0)
            remaining -= removed
            status = decisions[role] if step == 'drainage_excluded' else '已执行'
            flow.append((role, step, ctx.mask(remaining), ctx.mask(removed), status))
    ctx.write_csv(ctx.aggregate('flow'), ('era_role', 'step', 'patients_remaining', 'patients_excluded', 'status'), flow)
    staged = ctx.copy_parquet(db, '''
        SELECT subject_id, hadm_id, stay_id, stroke_type, era_role, t0,
               present_nodes > 0 AS d7_drainage_present,
               known_nodes < present_nodes AS d7_drainage_unknown
        FROM classified_population WHERE population_status = 'included'
    ''', ctx.derived('analysis_population'))
    if staged != sum(counts.get((role, 'included'), 0) for role in decisions):
        raise StepError('研究人群文件行数与流程计数不符。')
    return counts


def action(ctx):
    with ctx.connect() as db:
        for name in ('cohort', 'exposure', 'note_features'):
            ctx.bind_parquet(db, name, ctx.derived(name))
        drainage_nodes(ctx, db)
        people_rows(db)
        decisions = drainage_report(ctx, db)
        counts = population_report(ctx, db, decisions)
    ctx.details.extend([
        '引流门槛使用各年代全部队列。评估节点按入院锚点生成，只在 ICU 观察范围内。'
        '引流在位取回看窗交集，判定使用节点前仍有效且能归属设备的最近状态。',
        '主分析依次应用 D1、D3 关键词暂定和 D7。时间外重复只应用 D7。',
        f'阶段一分析人群为主分析 {ctx.mask(counts.get(("primary", "included"), 0))} 人，'
        f'时间外重复 {ctx.mask(counts.get(("replication", "included"), 0))} 人。',
        '3.3 人群、引流覆盖及排除者描述均已输出。阶段二将按本地核查结果定稿。',
    ])


if __name__ == '__main__':
    raise SystemExit(run_step(Path(__file__).name, '3.3 研究人群与 D7 引流判定', action))

"""Apply D25 adjudications to the primary population after corrected D7 and D18."""

from importlib import import_module
from pathlib import Path

from task03_common import StepError, run_step


KEY = 'subject_id, hadm_id, stay_id'


def verify_keys(db, table, condition='TRUE'):
    counts = db.execute(f'''
        SELECT count(*), count(DISTINCT subject_id), count(DISTINCT hadm_id), count(DISTINCT stay_id)
        FROM {table} WHERE {condition}
    ''').fetchone()
    if len(set(counts)) != 1:
        raise StepError('D25 候选、复核判定或 D18 参照存在空键或重复索引键。')
    return counts[0]


def build_population(db, reference_n):
    candidates = verify_keys(db, 'd22_review_candidates')
    reviewed = verify_keys(db, 'd25_adjudications')
    review_key = verify_keys(db, 'd25_review_score_key')
    prior = verify_keys(db, 'd22_comparison_population', "era_role = 'primary'")
    if prior != reference_n:
        raise StepError('D25 的 D18 主分析参照人数与已确认配置不符。')
    if not reviewed:
        raise StepError('D25 缺少第二步核查判定。')
    key_mismatch, = db.execute(f'''
        SELECT count(*) FROM d25_adjudications a FULL OUTER JOIN d25_review_score_key k USING ({KEY})
        WHERE a.stay_id IS NULL OR k.stay_id IS NULL
    ''').fetchone()
    if reviewed != review_key or key_mismatch:
        raise StepError('第二步核查判定与评分编号键无法一一对应。')
    unmatched, = db.execute(f'''
        SELECT count(*) FROM d25_adjudications a LEFT JOIN d22_review_candidates c USING ({KEY})
        WHERE c.stay_id IS NULL
    ''').fetchone()
    if unmatched:
        raise StepError('第二步核查判定与当前 D22 主分析候选范围不一致。')

    db.execute(f'''
        CREATE TEMP TABLE d25_classification AS
        SELECT p.subject_id, p.hadm_id, p.stay_id, p.stroke_type, p.era_role, p.t0,
               p.present_nodes > 0 AS d7_drainage_present,
               p.known_nodes < p.present_nodes AS d7_drainage_unknown,
               CASE
                   WHEN a.reviewed_in_hospital_stroke IS TRUE THEN 'reviewed_yes'
                   WHEN a.reviewed_in_hospital_stroke IS FALSE THEN 'reviewed_no'
                   WHEN a.stay_id IS NOT NULL THEN 'reviewed_uncertain'
                   WHEN p.onset_keyword IS TRUE THEN 'unreviewed_keyword_positive'
                   ELSE 'unreviewed_keyword_negative'
               END AS classification
        FROM d22_review_candidates c JOIN population_d18_rows p USING ({KEY})
        LEFT JOIN d25_adjudications a USING ({KEY})
        WHERE p.era_role = 'primary' AND p.t0 IS NOT NULL AND p.onset_keyword IS NOT NULL
    ''')
    if verify_keys(db, 'd25_classification') != candidates:
        raise StepError('D25 分类未能覆盖全部已通过 D7 和 D18 的主分析候选。')

    db.execute(f'''
        CREATE TEMP VIEW population_d25 AS
        SELECT {KEY}, stroke_type, era_role, t0, d7_drainage_present, d7_drainage_unknown,
               classification = 'reviewed_uncertain' AS d25_onset_uncertain
        FROM d25_classification
        WHERE classification IN ('reviewed_no', 'reviewed_uncertain', 'unreviewed_keyword_negative')
    ''')


def memberships(db):
    return db.execute(f'''
        WITH reference AS (
            SELECT {KEY} FROM d22_comparison_population WHERE era_role = 'primary'
        ), scopes(analysis) AS (VALUES ('main'), ('sensitivity_exclude_uncertain')),
        compared AS (
            SELECT s.analysis, current.stay_id IS NOT NULL AS retained, prior.stay_id IS NOT NULL AS was_in_d18,
                   coalesce(current.d25_onset_uncertain, FALSE) AS uncertain
            FROM population_d25 current FULL OUTER JOIN reference prior USING ({KEY}) CROSS JOIN scopes s
        ), counted AS (
            SELECT analysis, was_in_d18,
                   retained AND (analysis = 'main' OR NOT uncertain) AS included
            FROM compared
        )
        SELECT analysis, count(*) FILTER (WHERE included),
               count(*) FILTER (WHERE included AND NOT was_in_d18),
               count(*) FILTER (WHERE was_in_d18 AND NOT included)
        FROM counted GROUP BY analysis ORDER BY analysis
    ''').fetchall()


def action(ctx):
    rules = ctx.task['eligibility'].get('d25') or {}
    reference_n = rules.get('reference_d18_primary_n')
    if type(reference_n) is not int or reference_n <= 0:
        raise StepError('缺少 D25 已确认的 D18 主分析参照人数。')
    with ctx.connect() as db:
        population = import_module('03l_d18_population')
        population.review_candidate_view(ctx, db)
        ctx.bind_parquet(db, 'd25_adjudications', ctx.derived('note_adjudications'))
        ctx.bind_parquet(db, 'd25_review_score_key', ctx.derived('review_key_v2'))
        build_population(db, reference_n)
        comparisons = memberships(db)
        mechanism = dict(db.execute('SELECT classification, count(*) FROM d25_classification GROUP BY classification').fetchall())
        main_n, sensitivity_n = (row[1] for row in comparisons)
        if (main_n - sensitivity_n != mechanism.get('reviewed_uncertain', 0)
                or any(n != reference_n + added - removed for _, n, added, removed in comparisons)):
            raise StepError('D25 主分析或敏感性人群的变动人数核对失败。')
        selected = ctx.copy_parquet(db, 'SELECT * FROM population_d25', ctx.derived('analysis_population_d25'))
        if selected != main_n:
            raise StepError('D25 本地人群文件与主分析人数不一致。')

    rows = [('d18_reference_primary', ctx.mask(reference_n), '', '', '')]
    for classification in ('reviewed_yes', 'reviewed_no', 'reviewed_uncertain',
                           'unreviewed_keyword_positive', 'unreviewed_keyword_negative'):
        rows.append((classification, ctx.mask(mechanism.get(classification, 0)), '', '', ''))
    for label, n, added, removed in comparisons:
        changed = bool(added or removed)
        rows.append((label, ctx.mask(n), ctx.mask(added), ctx.mask(removed), str(changed).lower()))
        analysis = '主分析' if label == 'main' else '排除复核不确定者的敏感性分析'
        ctx.details.append(f'{analysis}纳入 {ctx.mask(n)} 例。相对 D18 主分析新增 {ctx.mask(added)} 例，'
                           f'移除 {ctx.mask(removed)} 例，成员构成{"有" if changed else "无"}变化。')
    ctx.write_csv(ctx.aggregate('flow_d25'),
                  ('analysis_or_classification', 'patients', 'added_vs_d18', 'removed_vs_d18',
                   'membership_changed_vs_d18'), rows)
    ctx.details.append('第二步核查判定与本地评分编号键已一一核验。D25 保留纠正后的 D7 和 D18 条件。'
                       '敏感性分析排除第二步人工判为不确定者。')


if __name__ == '__main__':
    raise SystemExit(run_step(Path(__file__).name, '3.9 D25 主分析人群', action))

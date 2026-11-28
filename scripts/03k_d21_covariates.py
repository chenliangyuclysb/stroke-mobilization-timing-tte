"""Add the D21 baseline proxies while keeping index discharges blinded."""

from pathlib import Path

from task02_cohort import icd_matches
from task03_common import StepError, run_step


KEY = 'subject_id, hadm_id, stay_id'


def confirmed_settings(ctx):
    rules = ctx.task['d21']
    days = rules.get('lookback_days')
    labels = rules.get('prior_support_locations')
    mapping = rules.get('dementia_icd')
    if (type(days) is not int or days <= 0 or not isinstance(labels, list) or not labels
            or any(not isinstance(value, str) or not value.strip() for value in labels)
            or len({value.strip().upper() for value in labels}) != len(labels)
            or not isinstance(mapping, dict)
            or not all(mapping.get(key) for key in ('icd9_prefix', 'icd10_prefix'))
            or not rules.get('dementia_reference_url') or not rules.get('dementia_reference_version')):
        raise StepError('D21 的回看窗口、去向分类或 Quan 痴呆映射配置缺失或无效。')
    return days, [value.strip().upper() for value in labels], icd_matches(mapping)


def verify_index_and_prior_keys(ctx, db, lookback):
    for name in ('baseline_covariates', 'cohort'):
        ctx.bind_parquet(db, name, ctx.derived(name))
    source = ctx.parquet('hosp', 'admissions')
    if not source.is_file():
        raise StepError('缺少 D21 历史住院日期来源。')
    db.execute('''
        CREATE TEMP TABLE d21_admission_calendar AS
        SELECT subject_id, hadm_id, admittime, dischtime FROM read_parquet(?)
    ''', [str(source)])
    db.execute(f'''
        CREATE TEMP TABLE d21_index AS
        SELECT b.subject_id, b.hadm_id, b.stay_id, c.admittime,
               a.admittime AS indexed_admittime
        FROM baseline_covariates b LEFT JOIN cohort c USING ({KEY})
        LEFT JOIN d21_admission_calendar a ON a.subject_id = b.subject_id AND a.hadm_id = b.hadm_id
    ''')
    n, mapped, subjects, hadm_ids, inconsistent = db.execute('''
        SELECT (SELECT count(*) FROM baseline_covariates), count(*),
               count(DISTINCT subject_id), count(DISTINCT hadm_id),
               count(*) FILTER (WHERE admittime IS NULL OR admittime IS DISTINCT FROM indexed_admittime)
        FROM d21_index
    ''').fetchone()
    if not n or len({n, mapped, subjects, hadm_ids}) != 1 or inconsistent:
        raise StepError('D21 基线人群的索引住院键或入院时间核对失败。')

    db.execute(f'''
        CREATE TEMP TABLE d21_prior_keys AS
        SELECT i.subject_id, i.hadm_id AS index_hadm_id, p.hadm_id AS prior_hadm_id
        FROM d21_index i JOIN d21_admission_calendar p USING (subject_id)
        WHERE p.hadm_id <> i.hadm_id AND p.admittime < i.admittime AND p.dischtime >= p.admittime
          AND p.dischtime >= i.admittime - INTERVAL {lookback} DAY AND p.dischtime < i.admittime
    ''')
    candidates, distinct_keys, infringements = db.execute('''
        SELECT count(*), count(DISTINCT (k.subject_id, k.index_hadm_id, k.prior_hadm_id)),
               count(*) FILTER (WHERE v.hadm_id IS NOT NULL)
        FROM d21_prior_keys k LEFT JOIN d21_index v ON k.prior_hadm_id = v.hadm_id
    ''').fetchone()
    if candidates != distinct_keys or infringements:
        raise StepError('D21 历史住院键重复或与索引住院重叠，停止查询以往去向。')
    return source, n, candidates


def prior_support(db, source, expected_candidates, labels):
    db.execute('''
        CREATE TEMP TABLE d21_prior_support AS
        WITH validated_prior_admissions AS (
            SELECT a.subject_id, a.hadm_id, a.discharge_location
            FROM read_parquet(?) a SEMI JOIN d21_prior_keys k
              ON a.subject_id = k.subject_id AND a.hadm_id = k.prior_hadm_id
        )
        SELECT k.subject_id, k.index_hadm_id AS hadm_id, count(*) AS matched_prior_count,
               CASE WHEN bool_or(upper(trim(p.discharge_location)) IN (SELECT unnest(?))) THEN TRUE
                    WHEN count(*) FILTER (WHERE nullif(trim(p.discharge_location), '') IS NULL) > 0 THEN NULL
                    ELSE FALSE END AS prior_support_discharge
        FROM d21_prior_keys k JOIN validated_prior_admissions p
          ON k.subject_id = p.subject_id AND k.prior_hadm_id = p.hadm_id
        GROUP BY k.subject_id, k.index_hadm_id
    ''', [str(source), labels])
    matched, = db.execute('SELECT coalesce(sum(matched_prior_count), 0) FROM d21_prior_support').fetchone()
    if matched != expected_candidates:
        raise StepError('D21 已验证历史住院与去向来源的键核对失败。')


def add_dementia(ctx, db, dementia_rule):
    ctx.bind_parquet(db, 'd21_diagnoses', ctx.parquet('hosp', 'diagnoses_icd'))
    db.execute(f'''
        CREATE TEMP TABLE d21_dementia AS
        SELECT DISTINCT i.subject_id, i.hadm_id, TRUE AS charlson_dementia
        FROM d21_index i JOIN d21_diagnoses d USING (subject_id, hadm_id)
        WHERE {dementia_rule}
    ''')


def action(ctx):
    days, prior_labels, dementia_rule = confirmed_settings(ctx)
    with ctx.connect() as db:
        source, n, candidates = verify_index_and_prior_keys(ctx, db, days)
        prior_support(db, source, candidates, prior_labels)
        add_dementia(ctx, db, dementia_rule)
        query = '''
            SELECT b.*, CASE WHEN p.hadm_id IS NULL THEN FALSE ELSE p.prior_support_discharge END AS prior_support_discharge,
                   coalesce(d.charlson_dementia, FALSE) AS charlson_dementia
            FROM baseline_covariates b LEFT JOIN d21_prior_support p USING (subject_id, hadm_id)
            LEFT JOIN d21_dementia d USING (subject_id, hadm_id)
        '''
        coverage = db.execute(f'''
            SELECT era_role, count(*), count(*) FILTER (WHERE prior_support_discharge IS NULL)
            FROM ({query}) GROUP BY era_role ORDER BY era_role
        ''').fetchall()
        if sum(total for _, total, _ in coverage) != n:
            raise StepError('D21 合并协变量时基线行数发生变化。')
        if ctx.copy_parquet(db, query, ctx.derived('baseline_covariates_d21')) != n:
            raise StepError('D21 本地协变量文件行数校验失败。')
    rules = ctx.task['d21']
    return [
        f'已为 {ctx.mask(n)} 条基线记录生成 D21 代理协变量。入院来源沿用现有结构化字段。',
        f'历史去向使用索引入院前 {days} 天内已经出院的同一患者既往住院。'
        '只有通过时间和键校验的既往住院进入去向匹配。'
        '没有符合条件的既往住院记为否。有既往住院的去向缺失且无明确命中时标记为缺失。',
        *(f'- {role} 组基线数 {ctx.mask(total)}，历史去向代理缺失 {ctx.mask(missing)}。'
          for role, total, missing in coverage),
        '痴呆按索引住院所有诊断位置的 Quan Charlson 定义识别。'
        f'[{rules["dementia_reference_version"]}]({rules["dementia_reference_url"]})',
    ]


if __name__ == '__main__':
    raise SystemExit(run_step(Path(__file__).name, 'D21 结构化病前功能代理', action))

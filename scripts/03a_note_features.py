"""Extract TASK_03 structured features from local source notes without persisting text."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from task03_common import StepError, run_step
from task03_note_text import (
    FUNCTION_PATTERNS, SECTION_KEYS, STROKE_PATTERNS, UNRECORDED,
    characterize_ich_ct, discharge_features, is_head_ct, raw_note_rows,
)


NOTE_COLUMNS = {
    'subject_id': 'BIGINT', 'hadm_id': 'BIGINT', 'stay_id': 'BIGINT',
    'stroke_type': 'VARCHAR', 'era_role': 'VARCHAR', 'has_discharge_note': 'BOOLEAN',
    **{f'section_{key}': 'BOOLEAN' for key in SECTION_KEYS},
    'nihss': 'SMALLINT', 'nihss_source': 'VARCHAR', 'nihss_multiple': 'BOOLEAN',
    'premorbid_walk': 'VARCHAR', 'premorbid_adl': 'VARCHAR', 'premorbid_residence': 'VARCHAR',
    'premorbid_dependency': 'BOOLEAN', 'in_hospital_stroke_keyword': 'BOOLEAN', 'outside_thrombolysis': 'BOOLEAN',
    'has_head_ct': 'BOOLEAN', 'ich_ivh': 'BOOLEAN', 'ich_infratentorial': 'BOOLEAN',
    'ich_hematoma_volume_ml': 'DOUBLE', 'ich_diameter_a_cm': 'DOUBLE',
    'ich_diameter_b_cm': 'DOUBLE', 'ich_diameter_c_cm': 'DOUBLE',
}

PATTERNS = (
    'nihss_short', 'nihss_stroke_scale', 'nihss_parenthesized', 'nihss_hpi', 'nihss_admission_exam',
    *(f'premorbid_{dimension}_{label}' for dimension, levels in FUNCTION_PATTERNS.items()
      for label in (*levels, 'conflict')),
    *(f'in_hospital_{label}' for label in STROKE_PATTERNS),
    'outside_thrombolysis_same_sentence', 'head_ct_report', 'ich_ivh_positive', 'ich_ivh_explicit_negative',
    'ich_infratentorial_positive', 'ich_infratentorial_explicit_negative', 'ich_volume_ml', 'ich_three_diameters',
)


def target_stays(ctx, db):
    ctx.bind_parquet(db, 'cohort_notes', ctx.derived('cohort'))
    ctx.bind_parquet(db, 'exposure_notes', ctx.derived('exposure'))
    cursor = db.execute('''
        SELECT c.subject_id, c.hadm_id, c.stay_id, c.stroke_type, c.era_role, c.admittime
        FROM cohort_notes c JOIN exposure_notes e USING (subject_id, hadm_id, stay_id)
        WHERE c.era_role IN ('primary', 'sensitivity') AND e.t0 IS NOT NULL
    ''')
    columns = [part[0] for part in cursor.description]
    targets = {}
    for row in cursor.fetchall():
        case = dict(zip(columns, row))
        key = str(case['subject_id']), str(case['hadm_id'])
        if key in targets or case['admittime'] is None:
            raise StepError('文本提取候选住院有重复或入院时间缺失。')
        targets[key] = case
    if not targets:
        raise StepError('没有符合文本特征提取范围的住院。')
    return targets


def extract(ctx, targets):
    options = ctx.task['text']
    empty, _ = discharge_features('', options)
    for case in targets.values():
        case.update(empty, has_discharge_note=False, has_head_ct=False)
    matches = defaultdict(Counter)
    for key, note in raw_note_rows(ctx, 'discharge', targets):
        case = targets[key]
        if case['has_discharge_note']:
            raise StepError('目标住院有多份有效出院小结，需确认同一住院的选取规则。')
        fields, hits = discharge_features(note['text'], options)
        case.update(fields, has_discharge_note=True)
        matches[case['stroke_type'], case['era_role']].update(hits)

    eligible_ct = {key: case for key, case in targets.items()
                   if case['stroke_type'] == 'ich' and case['has_discharge_note']}
    if eligible_ct:
        duration = timedelta(hours=options['ct_window_hours'])
        first = {}
        for key, note in raw_note_rows(ctx, 'radiology', eligible_ct):
            case = eligible_ct[key]
            if not note['charttime']:
                continue
            charted = datetime.fromisoformat(note['charttime'])
            if not case['admittime'] <= charted <= case['admittime'] + duration or not is_head_ct(note['text']):
                continue
            order = charted, int(note['note_seq'] or 0), note['note_id']
            if key not in first or order < first[key][0]:
                first[key] = order, characterize_ich_ct(note['text'])
        for key, (_, result) in first.items():
            case = eligible_ct[key]
            case.update(result)
            hits = matches[case['stroke_type'], case['era_role']]
            hits['head_ct_report'] += 1
            for field, prefix in (('ich_ivh', 'ich_ivh'), ('ich_infratentorial', 'ich_infratentorial')):
                if result[field] is not None:
                    hits[prefix + ('_positive' if result[field] else '_explicit_negative')] += 1
            hits['ich_volume_ml'] += result['ich_hematoma_volume_ml'] is not None
            hits['ich_three_diameters'] += result['ich_diameter_a_cm'] is not None
    return matches


def report_rows(ctx, targets, matches):
    grouped = defaultdict(list)
    for case in targets.values():
        grouped[case['stroke_type'], case['era_role']].append(case)
    metrics = {
        'has_discharge_note': lambda row: row['has_discharge_note'],
        **{f'section_{field}': (lambda row, field=field: row[f'section_{field}']) for field in SECTION_KEYS},
        'nihss': lambda row: row.get('nihss') is not None,
        'nihss_multiple': lambda row: row['nihss_multiple'],
        **{f'premorbid_{field}': (lambda row, field=field: row[f'premorbid_{field}'] != UNRECORDED)
           for field in ('walk', 'adl', 'residence')},
        'premorbid_dependency': lambda row: row['premorbid_dependency'],
        'in_hospital_stroke_keyword': lambda row: row['in_hospital_stroke_keyword'],
        'outside_thrombolysis': lambda row: row['outside_thrombolysis'] is True,
        'has_head_ct': lambda row: row['has_head_ct'],
        **{field: (lambda row, field=field: row.get(field) is not None) for field in
           ('ich_ivh', 'ich_infratentorial', 'ich_hematoma_volume_ml', 'ich_diameter_a_cm')},
    }
    threshold = ctx.config['privacy']['min_cell']

    def row(key, kind, metric, population, n, total):
        percent = f'{n / total:.2%}' if min(n, total - n) >= threshold else f'<{threshold}'
        return (*key, kind, metric, population, ctx.mask(n), ctx.mask(total), percent)

    for key, cases in sorted(grouped.items()):
        note_cases = [case for case in cases if case['has_discharge_note']]
        for metric, test in metrics.items():
            if key[0] != 'ich' and (metric.startswith('ich_') or metric == 'has_head_ct'):
                continue
            yield row(key, 'feature', metric, 'eligible_t0', sum(test(case) for case in cases), len(cases))
            if metric != 'has_discharge_note':
                yield row(key, 'feature', metric, 'has_discharge_note',
                          sum(test(case) for case in note_cases), len(note_cases))
        for pattern in PATTERNS:
            if key[0] != 'ich' and (pattern == 'head_ct_report' or pattern.startswith('ich_')):
                continue
            yield row(key, 'matching_pattern', pattern, 'has_discharge_note', matches[key][pattern], len(note_cases))


def action(ctx):
    with ctx.connect() as db:
        targets = target_stays(ctx, db)
        ctx.log_progress('开始在本地按住院匹配出院小结与头颅 CT。')
        matches = extract(ctx, targets)
        ctx.log_progress('完成限定范围的本地文本提取。')
        schema = ', '.join(f'{column} {dtype}' for column, dtype in NOTE_COLUMNS.items())
        db.execute(f'CREATE TEMP TABLE note_features_output ({schema})')
        placeholders = ', '.join('?' for _ in NOTE_COLUMNS)
        db.executemany(f'INSERT INTO note_features_output VALUES ({placeholders})',
                       [tuple(case.get(column) for column in NOTE_COLUMNS) for case in targets.values()])
        if ctx.copy_parquet(db, 'SELECT * FROM note_features_output', ctx.derived('note_features')) != len(targets):
            raise StepError('文本衍生特征的住院行数校验失败。')
    ctx.write_csv(ctx.aggregate('note_extraction'),
                  ('stroke_type', 'era_role', 'metric_type', 'metric', 'denominator_definition',
                   'patients_with_match', 'denominator', 'proportion'), report_rows(ctx, targets, matches))
    options = ctx.task['text']
    ctx.details.extend([
        '文本特征覆盖主分析和敏感性年代有时间零点的住院。按卒中类型和年代角色汇总。'
        '缺少小结时保留缺失标记。',
        'NIHSS 标签、连接词和排除歧义数字的模式参考公开代码，按研究者决定 D2 限定段落与优先级。'
        f'[StrokeNIHSS_NLP，版本 {options["nihss_reference_version"]}]({options["nihss_reference_url"]})',
        '入院头颅 CT 的明确体积与三径分别保留。匹配模式以住院为单位去重。',
    ])


if __name__ == '__main__':
    raise SystemExit(run_step(Path(__file__).name, '3.1 文本特征', action))

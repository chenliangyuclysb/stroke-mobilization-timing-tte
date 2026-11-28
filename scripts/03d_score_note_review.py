"""Score the completed TASK_03 review form in the separately authorized second stage."""

import re
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from task03_common import StepError, run_step, write_atomic
from task03_note_text import REVIEW_HEADERS


xlsx = import_module('02e_score_review')
FORM_HEADERS = REVIEW_HEADERS[:3] + REVIEW_HEADERS[6:]
COLUMNS = dict(zip('ABCDE', FORM_HEADERS))
SCORE_COLUMNS = 'ABCD'
KEY_COLUMNS = ('research_id', 'subject_id', 'hadm_id', 'stay_id', 'key_version', 'in_nihss_recorded_sample',
               'in_nihss_missing_sample', 'algorithm_nihss', 'in_hospital_stroke_keyword')
KEY_VERSION = 2


def load_form(path):
    rows, indices = {}, set()
    ns = xlsx.NAMESPACE
    with ZipFile(path) as archive:
        sheet, _ = xlsx.review_worksheet(archive)
        with archive.open(sheet) as source:
            for _, row in ET.iterparse(source, events=('end',)):
                if row.tag != ns + 'row':
                    continue
                row_number = int(row.get('r', '0'))
                fields = {}
                for cell in row.findall(ns + 'c'):
                    position = re.fullmatch(r'([A-Z]+)\d+', cell.get('r', ''))
                    if position is None or (row_number != 1 and position[1] not in SCORE_COLUMNS):
                        continue
                    column = position[1]
                    kind = cell.get('t', 'n')
                    if cell.find(ns + 'f') is not None or kind in ('e', 'b') or column in fields:
                        fields[column] = ('invalid', None)
                        continue
                    value = (xlsx.string_content(cell.find(ns + 'is')) if kind == 'inlineStr'
                             else cell.findtext(ns + 'v'))
                    if kind == 's' and value is not None:
                        if re.fullmatch(r'[0-9]+', value):
                            value = int(value)
                            indices.add(value)
                        else:
                            kind, value = 'invalid', None
                    fields[column] = (kind, value)
                if fields:
                    if row_number in rows:
                        raise StepError('review_form 发现重复工作表行。')
                    rows[row_number] = fields
                row.clear()
        shared = xlsx.used_shared_strings(archive, indices)
    for row in rows.values():
        for column, (kind, value) in row.items():
            if kind == 's' and value is not None:
                row[column] = ('str', shared[value]) if value in shared else ('invalid', None)
    headers = rows.pop(1, {})
    active = {column: value for column, (kind, value) in headers.items() if value not in (None, '') or kind == 'invalid'}
    if active != COLUMNS:
        raise StepError('review_form 表头与 D22 新版模板不一致。')
    return rows


def algorithm_key(ctx, db):
    ctx.bind_parquet(db, 'note_review_key', ctx.derived('review_key_v2'))
    columns = tuple(row[0] for row in db.execute('DESCRIBE note_review_key').fetchall())
    if columns != KEY_COLUMNS:
        raise StepError('第二步编号键字段与 D22 新版不一致。')
    rows = db.execute('SELECT * FROM note_review_key ORDER BY research_id').fetchall()
    settings = ctx.task['review_step2']
    low, high = ctx.task['text']['nihss_range']
    if ([row[0] for row in rows] != list(range(1, len(rows) + 1))
            or len({row[1] for row in rows}) != len(rows)
            or sum(row[5] is True for row in rows) != settings['nihss_recorded_count']
            or sum(row[6] is True for row in rows) != settings['nihss_missing_count']
            or any(None in row[1:4] or row[4] != KEY_VERSION
                   or any(type(row[index]) is not bool for index in (5, 6, 8))
                   or not (row[5] or row[6] or row[8]) or (row[5] and row[7] is None) or (row[6] and row[7] is not None)
                   or (row[7] is not None and (type(row[7]) is not int or not low <= row[7] <= high)) for row in rows)):
        raise StepError('第二步编号键的独立性、范围或来源标记校验失败。')
    return {row[0]: (*row[1:4], row[7], row[8]) for row in rows}


def validated_rows(rows, key, score_range):
    patients, invalid = {}, defaultdict(set)
    unlinked = False
    for cells in rows.values():
        if not any(value not in (None, '') or kind == 'invalid' for kind, value in cells.values()):
            continue
        counts = {column: cells.get(column, ('', None))[1] for column in SCORE_COLUMNS}
        raw_index = str(counts['A'])
        index = int(raw_index) if re.fullmatch(r'[0-9]+', raw_index) else None
        if index not in key:
            unlinked = True
            continue
        if index in patients:
            invalid[index].add('A')
        invalid_columns = {column for column, (kind, _) in cells.items() if kind == 'invalid'}
        if counts['B'] not in ('是', '否'):
            invalid_columns.add('B')
        raw_score = counts['C']
        score = None
        if raw_score not in (None, ''):
            if not re.fullmatch(r'[0-9]+', str(raw_score)) or not score_range[0] <= int(raw_score) <= score_range[1]:
                invalid_columns.add('C')
            else:
                score = int(raw_score)
        if (counts['B'] == '是') != (score is not None):
            invalid_columns.update(('B', 'C'))
        if counts['D'] not in ('是', '否', '不确定'):
            invalid_columns.add('D')
        if invalid_columns:
            invalid[index].update(invalid_columns)
        else:
            patient_onset = {'是': True, '否': False, '不确定': None}[counts['D']]
            patients[index] = score, patient_onset
    for number in key.keys() - patients.keys() - invalid.keys():
        invalid[number].add('A')
    if invalid or unlinked:
        locations = [f'{index} ({"、".join(sorted(columns))})' for index, columns in sorted(invalid.items())]
        if unlinked:
            locations.append('无法关联研究编号 (A)')
        raise StepError('核查表输入无效。' + '、'.join(locations))
    return patients


def write_adjudications(ctx, db, key, patients):
    db.execute('''CREATE TEMP TABLE note_adjudication_output (
        subject_id BIGINT, hadm_id BIGINT, stay_id BIGINT, reviewed_in_hospital_stroke BOOLEAN
    )''')
    db.executemany('INSERT INTO note_adjudication_output VALUES (?, ?, ?, ?)',
                   [(*lookup[:3], patients[number][1]) for number, lookup in key.items()])
    if ctx.copy_parquet(db, 'SELECT * FROM note_adjudication_output', ctx.derived('note_adjudications')) != len(key):
        raise StepError('本地核查判定结果的行数校验失败。')


def score(ctx, key, patients, settings):
    pairs = [(algorithm, patients[number]) for number, algorithm in key.items()]
    recorded = [(a[3], m[0]) for a, m in pairs if a[3] is not None]
    missing = [m[0] for a, m in pairs if a[3] is None]
    positives = [m[1] for a, m in pairs if a[4]]
    adjudicable = [value for value in positives if value is not None]
    measures = [
        ('算法已提取 NIHSS 的完全一致率', sum(a == m for a, m in recorded), len(recorded),
         settings.get('nihss_min_exact')),
        ('算法已提取 NIHSS 的 ±1 分一致率', sum(m is not None and abs(a - m) <= 1 for a, m in recorded),
         len(recorded), None),
        ('算法未提取 NIHSS 的漏提率', sum(score is not None for score in missing), len(missing), None),
        ('院内新发关键词阳性预测值', sum(adjudicable), len(adjudicable), None),
    ]
    aggregate = ['### 一致性和关键词核查', '']
    exact = ['# 第二步文字核查精确统计', '']
    for label, numerator, denominator, threshold in measures:
        passed = '' if threshold is None else ('。通过' if denominator and numerator / denominator >= threshold else '。未通过')
        ratio = f'{numerator / denominator:.2%}' if denominator else '不可估计'
        aggregate.append(f'- {label}。{xlsx.shown_fraction(ctx, numerator, denominator)}{passed}。')
        exact.append(f'- {label}。{numerator} / {denominator}，{ratio}{passed}。')
    unknown_positive = len(positives) - len(adjudicable)
    for labels, formatter in ((aggregate, ctx.mask), (exact, str)):
        labels.extend([
            '- NIHSS 两项一致率均以核查表中全部算法已提取者为分母。人工未记录计为不一致。'
            '漏提率以全部算法未提取的核查病例为分母。',
            f'- 关键词阳性者中人工判为不确定 {formatter(unknown_positive)} 例。'
            '阳性预测值的分母为人工可明确判断是否院内新发的关键词阳性病例。',
        ])
    return aggregate, exact


def action(ctx):
    settings = ctx.task['review_step2']
    if settings.get('in_hospital_uncertain') != 'exclude':
        raise StepError('需确认院内新发不确定者从阳性预测值分母排除的口径。')
    workbook = ctx.review_file('workbook')
    if not workbook.is_file():
        raise StepError('本地第二步核查表缺失。')
    with ctx.connect() as db:
        key = algorithm_key(ctx, db)
        patients = validated_rows(load_form(workbook), key, ctx.task['text']['nihss_range'])
        aggregate, exact = score(ctx, key, patients, settings)
        write_adjudications(ctx, db, key, patients)
    write_atomic(ctx.review_file('note_review_score_exact'), lambda handle: handle.write('\n'.join(exact) + '\n'))
    ctx.details.extend(aggregate)


if __name__ == '__main__':
    raise SystemExit(run_step(Path(__file__).name, '3.8 第二步核查评分', action, summary_key='note_review_score'))

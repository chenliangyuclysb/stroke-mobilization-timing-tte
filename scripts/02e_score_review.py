"""Score the completed local review form after the researcher authorizes scoring."""

import argparse
import math
import operator
import posixpath
import re
from collections import Counter
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from openpyxl.utils.datetime import MAC_EPOCH, WINDOWS_EPOCH, from_excel

from task01_common import run_step as run_with_context, timestamp as report_timestamp
from task02_common import Context, StepError, review_assessment_nodes, run_step, write_atomic


NAMESPACE = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
RELATIONSHIP = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
REVIEW_COLUMNS = {
    'A': '研究编号', 'B': '首次达标时间能否判定', 'C': '人工首次达标时间',
    'D': '本次 ICU 住院期间是否离床', 'E': '首次离床时间能否确认', 'F': '人工首次离床时间',
    'G': '首次离床是否为吊机或被动转移', 'H': '是否存在目标与实际混淆',
    'I': '卧床医嘱能否识别', 'J': '神经功能恶化能否识别',
    'K': '治疗限制（舒适治疗）能否识别',
}
FLAG_COLUMNS = ('B', 'D', 'E', 'G', 'H', 'I', 'J', 'K')
BLANK_CELL = (None, None)
INVALID_CELL = ('invalid', None)


class ManualReview(NamedTuple):
    flags: dict[str, str]
    t0: datetime | None
    first_oob: datetime | None


class AlgorithmReview(NamedTuple):
    t0: datetime
    first_oob: datetime | None
    mobilized: bool
    timeline_end: datetime
    admittime: datetime
    icu_intime: datetime
    icu_outtime: datetime
    timeline_start: datetime


def review_worksheet(archive):
    book = ET.fromstring(archive.read('xl/workbook.xml'))
    entries = [sheet for sheet in book.findall(f'{NAMESPACE}sheets/{NAMESPACE}sheet')
               if sheet.get('name') == 'review_form']
    if len(entries) != 1:
        raise StepError('本地工作簿中无法定位唯一的 review_form。')
    properties = book.find(f'{NAMESPACE}workbookPr')
    uses_mac_epoch = properties is not None and properties.get('date1904') in ('1', 'true')
    rels = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
    rel = next((entry for entry in rels if entry.get('Id') == entries[0].get(RELATIONSHIP)), None)
    if rel is None or not rel.get('Type', '').endswith('/worksheet') or rel.get('TargetMode') == 'External':
        raise StepError('review_form 的内部工作表引用无效。')
    target = rel.get('Target', '')
    name = posixpath.normpath(target.lstrip('/') if target.startswith('/') else posixpath.join('xl', target))
    if not name.startswith('xl/worksheets/') or not name.endswith('.xml'):
        raise StepError('review_form 的内部工作表路径无效。')
    return name, MAC_EPOCH if uses_mac_epoch else WINDOWS_EPOCH


def string_content(node):
    if node is None:
        return ''
    children = node.findall(f'{NAMESPACE}t') + node.findall(f'{NAMESPACE}r/{NAMESPACE}t')
    return ''.join(child.text or '' for child in children)


def used_shared_strings(archive, needed):
    """Decode only shared-string entries referenced by the scoring columns."""

    if not needed or 'xl/sharedStrings.xml' not in archive.namelist():
        return {}
    selected = {}
    with archive.open('xl/sharedStrings.xml') as source:
        parser = ET.iterparse(source, events=('start', 'end'))
        _, root = next(parser)
        index = 0
        for event, element in parser:
            if event != 'end' or element.tag != f'{NAMESPACE}si':
                continue
            if index in needed:
                selected[index] = string_content(element)
            element.clear()
            root.remove(element)
            index += 1
            if selected.keys() == needed:
                break
    return selected


def extract_review_form(path):
    rows, referenced = [], set()
    with ZipFile(path) as archive:
        sheet, epoch = review_worksheet(archive)
        with archive.open(sheet) as source:
            for _, element in ET.iterparse(source, events=('end',)):
                if element.tag != f'{NAMESPACE}row':
                    continue
                try:
                    index = int(element.get('r', '0'))
                except ValueError:
                    index = 0
                values = {}
                for cell in element.findall(f'{NAMESPACE}c'):
                    coordinate = re.fullmatch(r'([A-Z]+)\d+', cell.get('r', ''))
                    if coordinate is None:
                        continue
                    column = coordinate[1]
                    if (index == 1 and column in ('M', 'N')
                            and any(child.tag in (f'{NAMESPACE}v', f'{NAMESPACE}is') for child in cell)):
                        raise StepError('请使用移除算法列后的盲法 review_form 版本。')
                    if column not in REVIEW_COLUMNS:
                        continue
                    kind = cell.get('t', 'n')
                    if (
                        cell.find(f'{NAMESPACE}f') is not None
                        or kind not in ('n', 's', 'inlineStr', 'str', 'd')
                        or column in values
                    ):
                        values[column] = INVALID_CELL
                        continue
                    payload = (string_content(cell.find(f'{NAMESPACE}is')) if kind == 'inlineStr'
                               else cell.findtext(f'{NAMESPACE}v'))
                    if kind == 's' and payload is not None:
                        try:
                            payload = int(payload)
                        except ValueError:
                            values[column] = INVALID_CELL
                            continue
                        referenced.add(payload)
                    values[column] = kind, payload
                if any(kind == 'invalid' or value not in (None, '') for kind, value in values.values()):
                    rows.append((index, values))
                element.clear()
        strings = used_shared_strings(archive, referenced)
    for _, row in rows:
        for column, (kind, value) in row.items():
            if kind == 's' and value is not None:
                row[column] = ('str', strings[value]) if value in strings else INVALID_CELL
    headers = [row for index, row in rows if index == 1]
    if len(headers) != 1 or any(
        headers[0].get(column, BLANK_CELL)[1] != header for column, header in REVIEW_COLUMNS.items()
    ):
        raise StepError('review_form 的评分字段与核查表模板不一致。')
    return [(index, row) for index, row in rows if index != 1], epoch


def timestamp(cell, epoch):
    kind, value = cell
    if kind == 'invalid':
        raise ValueError('invalid cell type')
    if value is None or value == '':
        return None
    if kind == 'n':
        number = float(value)
        if not math.isfinite(number):
            raise ValueError('invalid serial date')
        parsed = from_excel(number, epoch=epoch)
    else:
        value = value.strip()
        if ':' not in value:
            raise ValueError('missing time')
        parsed = datetime.fromisoformat(value)
    if not isinstance(parsed, datetime) or parsed.tzinfo is not None:
        raise ValueError('invalid date and time')
    return parsed


def study_id(row, expected_ids):
    try:
        identifier = int(row.get('A', BLANK_CELL)[1])
    except (TypeError, ValueError):
        return None
    return identifier if identifier in expected_ids else None


def grade_manual_row(row, epoch, candidate_times):
    flags = {col: row.get(col, BLANK_CELL)[1] for col in FLAG_COLUMNS}
    errors = set()
    for col, value in flags.items():
        allowed = ('是', '否', '不确定') if col in ('D', 'G') else ('是', '否')
        if value not in allowed:
            errors.add(col)

    reviewed_times = {}
    for column, flag in (('C', 'B'), ('F', 'E')):
        try:
            reviewed = timestamp(row.get(column, BLANK_CELL), epoch)
        except (TypeError, ValueError, OverflowError):
            errors.add(column)
            reviewed = None
        reviewed_times[column] = reviewed
        if flags[flag] == '是' and reviewed is None:
            errors.add(column)
        if flags[flag] == '否' and reviewed is not None:
            errors.update((flag, column))

    if flags['D'] in ('否', '不确定'):
        if flags['E'] == '是':
            errors.update(('D', 'E'))
        if flags['G'] in ('是', '否'):
            errors.update(('D', 'G'))
    reviewed_stable, reviewed_oob = reviewed_times['C'], reviewed_times['F']
    if reviewed_stable is not None and candidate_times is not None and reviewed_stable not in candidate_times:
        errors.add('C')
    return ManualReview(flags, reviewed_stable, reviewed_oob), errors


def validated_cases(rows, epoch, algorithm, config):
    expected_ids = algorithm.keys()
    indexed_rows = [(index, study_id(row, expected_ids), row) for index, row in rows]
    repeated_ids = Counter(identifier for _, identifier, _ in indexed_rows if identifier is not None)
    repeated_rows = Counter(index for index, _, _ in indexed_rows)
    cases, issues = {}, []
    for index, identifier, row in indexed_rows:
        candidate_times = None
        if identifier is not None:
            model = algorithm[identifier]
            candidate_times = {
                clock_time for _, clock_time in review_assessment_nodes(
                    config, model.admittime, model.icu_intime, model.icu_outtime,
                    model.timeline_start, model.timeline_end,
                )
            }
        manual, errors = grade_manual_row(row, epoch, candidate_times)
        if identifier is None or index < 2 or repeated_ids[identifier] > 1 or repeated_rows[index] > 1:
            errors.add('A')
        if errors:
            assigned = identifier
            if assigned is None and index - 1 in expected_ids:
                assigned = index - 1
            issues.append((assigned, errors))
        else:
            cases[identifier] = manual
    reported = {identifier for identifier, errors in issues if 'A' in errors}
    issues.extend((identifier, {'A'}) for identifier in expected_ids - repeated_ids.keys() - reported)
    if issues:
        issues.sort(key=lambda entry: (entry[0] is None, entry[0]))
        output = []
        for identifier, errors in issues:
            columns = ','.join(sorted(errors))
            output.append(columns if identifier is None else f'{identifier} {columns}')
        raise StepError('、'.join(output))
    return cases


def algorithm_cases(ctx, expected):
    with ctx.connect() as db:
        ctx.bind_parquet(db, 'review_key', ctx.derived('review_key_v3'))
        rows = db.execute("""
            SELECT research_id, algorithm_t0, algorithm_first_oob_time,
                   algorithm_mobilized, timeline_end, admittime,
                   icu_intime, icu_outtime, timeline_start
            FROM review_key
        """).fetchall()

    cases = {}
    for identifier, t0, first_oob, mobilized, timeline_end, admittime, intime, outtime, timeline_start in rows:
        times = (t0, timeline_end, admittime, intime, outtime, timeline_start)
        if (
            type(identifier) is not int or identifier in cases
            or any(not isinstance(value, datetime) or value.tzinfo is not None for value in times)
            or timeline_start > timeline_end or intime >= outtime
            or type(mobilized) is not bool or mobilized != (first_oob is not None)
            or (first_oob is not None and (
                not isinstance(first_oob, datetime) or first_oob.tzinfo is not None or first_oob <= t0
            ))
        ):
            raise StepError('本地算法核查索引与评分字段约定不一致。')
        cases[identifier] = AlgorithmReview(
            t0, first_oob, mobilized, timeline_end, admittime, intime, outtime, timeline_start,
        )
    if cases.keys() != set(range(1, expected + 1)):
        raise StepError('本地算法核查索引的编号集合与核查表模板不一致。')
    return cases


def shown_count(ctx, count, population):
    rendered = ctx.mask(count)
    bound = ctx.config['privacy']['min_cell']
    return '已抑制' if count >= bound and population - count < bound else rendered


def shown_fraction(ctx, numerator, denominator, population=None):
    bound = ctx.config['privacy']['min_cell']
    denominator_display = ctx.mask(denominator) if population is None else shown_count(ctx, denominator, population)
    numerator_display = shown_count(ctx, numerator, denominator)
    if denominator == 0 and bound == 0:
        percentage = '分母为零'
    elif numerator < bound or denominator - numerator < bound or denominator_display == '已抑制':
        percentage = '已抑制'
    else:
        percentage = f'{numerator / denominator:.1%}'
    return f'{numerator_display} / {denominator_display}，{percentage}'


def quantiles(ctx, values, population):
    count = len(values)
    if count < ctx.config['privacy']['min_cell']:
        return f'配对例数 {ctx.mask(count)}，分位数已抑制。'
    if not count:
        return '配对例数 0，无法计算分位数。'
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    return f'配对例数 {shown_count(ctx, count, population)}，中位数 {median:.2f} h，四分位数 {q1:.2f} 至 {q3:.2f} h。'


def scoring_settings(ctx):
    configured = ctx.task['review_score']
    if (
        configured.get('switch_denominator') != 'stable_and_oob_classifiable'
        or configured.get('manual_pre_t0_policy') != 'enrollment_error'
    ):
        raise StepError('评分的分母和离床早于达标的处理配置与已确认口径不一致。')
    limits = {}
    for key in (
        'min_stability_determinable', 'min_mobilization_determinable',
        'min_mobilization_confirmable', 'max_reclassified', 'max_mobilization_disagreement',
    ):
        value = configured.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise StepError('五项评分阈值配置不完整或超出范围。')
        limits[key] = Fraction(str(value))
    timing = ctx.task.get('exposure_timing', {})
    early, late = timing.get('early_hours'), timing.get('late_hours')
    if (timing.get('activity_at_t0') != 'exclude'
            or timing.get('early_boundary') != 'preceding'
            or timing.get('late_boundary') != 'preceding'
            or any(type(hours) is not int for hours in (early, late)) or not 0 < early < late):
        raise StepError('评分的离床时间窗与已确认的左开右闭边界不一致。')
    count = ctx.config['review_step1']['n_cases']
    if type(count) is not int or count <= 0:
        raise StepError('核查样本配置无效。')
    return limits, timedelta(hours=early), timedelta(hours=late), count


def hours(start, end):
    return (end - start).total_seconds() / 3600


def inside(t0, first_oob, window):
    return first_oob is not None and t0 < first_oob <= t0 + window


def action(ctx):
    limits, early, late, count = scoring_settings(ctx)
    path = ctx.review_file('workbook')
    if not path.is_file():
        raise StepError('尚未找到研究者填写的本地核查表。')
    entries, epoch = extract_review_form(path)
    algorithm = algorithm_cases(ctx, count)
    cases = validated_cases(entries, epoch, algorithm, ctx.config)
    flags = [entry.flags for entry in cases.values()]
    stable_count = sum(flag['B'] == '是' for flag in flags)
    manual_positive = sum(flag['D'] == '是' for flag in flags)
    oob_count = sum(flag['E'] == '是' for flag in flags)
    lift_known = sum(flag['G'] != '不确定' for flag in flags)
    lift_count = sum(flag['G'] == '是' for flag in flags)
    occurrence_known = sum(flag['D'] != '不确定' for flag in flags)
    occurrence_disagreement = sum(
        manual.flags['D'] != '不确定' and (manual.flags['D'] == '是') != algorithm[identifier].mobilized
        for identifier, manual in cases.items()
    )
    short_timeline = sum(entry.t0 + late > entry.timeline_end for entry in algorithm.values())
    early_label = f'{early.total_seconds() / 3600:g} h'
    late_label = f'{late.total_seconds() / 3600:g} h'
    stable_errors, oob_errors = [], []
    comparable = early_changed = late_changed = manual_before = manual_time_pairs = 0
    for identifier, manual in cases.items():
        model = algorithm[identifier]
        both_reviewed = manual.t0 is not None and manual.first_oob is not None
        before_stability = both_reviewed and manual.first_oob < manual.t0
        manual_time_pairs += both_reviewed
        manual_before += before_stability
        if not before_stability:
            if manual.t0 is not None:
                stable_errors.append(hours(model.t0, manual.t0))
            if manual.first_oob is not None and model.first_oob is not None:
                oob_errors.append(hours(model.first_oob, manual.first_oob))
        if manual.flags['B'] != '是' or (manual.flags['D'] != '否' and manual.flags['E'] != '是'):
            continue
        comparable += 1
        early_changed += inside(manual.t0, manual.first_oob, early) != inside(model.t0, model.first_oob, early)
        late_changed += inside(manual.t0, manual.first_oob, late) != inside(model.t0, model.first_oob, late)

    metrics = (
        ('首次达标时间可判定', stable_count, count, None, '≥', 'min_stability_determinable'),
        ('是否离床可判定', occurrence_known, count, None, '≥', 'min_mobilization_determinable'),
        ('人工判定离床者的首次离床时间可确认', oob_count, manual_positive, count, '≥', 'min_mobilization_confirmable'),
        (f'{early_label} 窗口重分类', early_changed, comparable, count, '<', 'max_reclassified'),
        ('是否离床的人工与算法判断不一致', occurrence_disagreement, occurrence_known, count, '≤',
         'max_mobilization_disagreement'),
    )
    comparisons = {'≥': operator.ge, '<': operator.lt, '≤': operator.le}
    report_rows = []
    failed = []
    for label, numerator, denominator, population, sign, key in metrics:
        threshold = limits[key]
        passed = denominator > 0 and comparisons[sign](Fraction(numerator, denominator), threshold)
        if not passed:
            failed.append(label)
        report_rows.append(
            f'| {label} | {shown_fraction(ctx, numerator, denominator, population)} | '
            f'{sign}{float(threshold):.0%} | {"通过" if passed else "未通过"} |'
        )
    ctx.details.extend([
        '### 第一步核查标准', '',
        '| 指标 | 人数 / 分母及比例 | 标准 | 判定 |',
        '| --- | --- | --- | --- |',
        *report_rows,
        '',
        '前两项以核查样本为分母。首次离床时间确认率以人工判定曾离床者为分母，'
        '是否离床的判断不一致率以人工能判定曾离床或未离床者为分母。分母为零的项目未达到标准。',
        '窗口比较纳入人工能判定首次达标时间，且判定未离床或能确认首次离床时间的病例。'
        '人工与算法分别从各自的首次达标时间计算左开右闭窗口。',
        '',
        '### 描述性核查', '',
        '时间差按人工时间减算法时间计算。',
        '',
        f'- {late_label} 窗口重分类。{shown_fraction(ctx, late_changed, comparable, count)}。',
        f'- 首次达标时间差。{quantiles(ctx, stable_errors, count)}',
        f'- 首次离床时间差。{quantiles(ctx, oob_errors, count)}',
        f'- 离床早于达标。{shown_fraction(ctx, manual_before, manual_time_pairs, count)}。'
        '分母为有两项人工时间的病例。此情形计为入组错误，在窗口比较中归为窗口外，'
        '并从时间差汇总中排除。',
        f'- 时间线结束早于算法首次达标后 {late_label} 的病例数为 {shown_count(ctx, short_timeline, count)}。',
        '', '### 记录可判性', '',
        f'- 吊机或被动转移。{shown_fraction(ctx, lift_count, lift_known, count)}。'
        '分母为人工判定曾离床且能明确判断是否吊机或被动转移的病例。',
    ])
    for col, label in (
        ('H', '目标与实际混淆'), ('I', '卧床医嘱可识别'),
        ('J', '神经功能恶化可识别'), ('K', '治疗限制可识别'),
    ):
        ctx.details.append(f'- {label}。{shown_fraction(ctx, sum(flag[col] == "是" for flag in flags), count)}。')
    ctx.details.extend(['', '### 建议', ''])
    if failed:
        ctx.details.append('**NO-GO。** 未达到核查标准的指标为' + '、'.join(failed) + '。')
    else:
        ctx.details.append('**GO。** 五项核查达到标准。后续分析须由研究者确认。')


class ExactLocalScoreContext(Context):
    def __init__(self, config_path, script_name):
        super().__init__(config_path, script_name, summary_key='score')
        self.summary_path = self.review_file('score_exact')
        self.config['privacy'] = self.config['privacy'] | {'min_cell': 0}

    def write_section(self, title, outcome, started):
        lines = [f'# {title}', '', f'开始 {started}。结束 {report_timestamp()}。{outcome}', '', *self.details]
        write_atomic(self.summary_path, lambda handle: handle.write('\n'.join(lines) + '\n'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exact-local', action='store_true', help='只写出本地精确评分汇总')
    args = parser.parse_args()
    if args.exact_local:
        raise SystemExit(run_with_context(Path(__file__).name, '2.6 本地精确评分汇总', action,
                                          context_type=ExactLocalScoreContext))
    raise SystemExit(run_step(Path(__file__).name, '2.6 第一步核查评分', action, summary_key='score'))

"""Summarize structural and lexical opportunities for TASK_03 text extraction."""

import re
from collections import Counter, defaultdict
from pathlib import Path

from task03_common import StepError, run_step
from task03_note_text import HEADINGS, SECTION_KEYS, raw_note_rows, sections_of


POPULATIONS = ('phase1_analysis_population', 'primary_t0_before_exclusions')
STROKES = ('all', 'ischemic', 'ich')
REGIONS = (*SECTION_KEYS, 'discharge_exam', 'other_recognized', 'unrecognized')


def settings(ctx):
    text = ctx.task['text']
    patterns = text.get('supplement_patterns') or {}
    max_short = text.get('supplement_social_short_max_chars')
    if not all(isinstance(patterns.get(key), dict) and patterns[key] for key in ('nihss', 'premorbid')):
        raise StepError('补充文字诊断的 NIHSS 或病前功能模式缺失。')
    if type(max_short) is not int or max_short <= 0:
        raise StepError('Social History 短段落字符数阈值无效。')
    return ({name: re.compile(regex, re.I) for name, regex in patterns['nihss'].items()},
            {name: re.compile(regex, re.I) for name, regex in patterns['premorbid'].items()}, max_short)


def targets(ctx, db):
    for name in ('note_features', 'analysis_population'):
        ctx.bind_parquet(db, name, ctx.derived(name))
    rows = db.execute('''
        SELECT n.subject_id, n.hadm_id, n.stroke_type,
               EXISTS (SELECT 1 FROM analysis_population p
                        WHERE p.subject_id = n.subject_id AND p.hadm_id = n.hadm_id AND p.stay_id = n.stay_id
                          AND p.era_role = 'primary') AS in_analysis
        FROM note_features n WHERE n.era_role = 'primary' AND n.has_discharge_note
    ''').fetchall()
    selected = {(str(subject), str(hospital)): (stroke, analysis) for subject, hospital, stroke, analysis in rows}
    if len(rows) != len(selected) or not selected or any(stroke not in STROKES[1:] for stroke, _ in selected.values()):
        raise StepError('主分析年代有出院小结的住院键或卒中类型校验失败。')
    if not any(analysis for _, analysis in selected.values()):
        raise StepError('阶段一主分析暂定人群中没有匹配的有效出院小结。')
    return selected


def region_texts(text, headings):
    pieces = defaultdict(list)
    prefix = text[:headings[0].start()] if headings else text
    if prefix.strip():
        pieces['unrecognized'].append(prefix)
    after_discharge_exam = False
    for index, heading in enumerate(headings):
        key = heading.lastgroup
        if key == 'discharge_exam':
            after_discharge_exam = True
        if key == 'other' or (key == 'admission_exam' and after_discharge_exam):
            key = 'other_recognized'
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        pieces[key].append(text[heading.end():end])
    return pieces


def note_events(text, nihss, premorbid, max_short):
    headings = list(HEADINGS.finditer(text))
    split = region_texts(text, headings)
    events = set()
    for family, patterns in (('nihss_mention', nihss), ('premorbid_keyword', premorbid)):
        hits = [name for name, pattern in patterns.items() if pattern.search(text)]
        events.update((family, 'whole_note', name) for name in hits)
        if hits:
            events.add((family, 'whole_note', 'any'))
    available = set()
    for region, texts in split.items():
        if any(part.strip() for part in texts):
            available.add(region)
        if any(pattern.search(part) for part in texts for pattern in nihss.values()):
            events.add(('nihss_mention', region, 'any'))
    has_social = any(heading.lastgroup == 'social_history' for heading in headings)
    if has_social:
        social = sections_of(text).get('social_history', '')
        cleaned = len(re.sub(r'[\s_]+', '', social))
        if cleaned == 0:
            events.add(('social_history_length', 'social_history', 'zero_chars'))
        if cleaned <= max_short:
            events.add(('social_history_length', 'social_history', 'at_most_short_limit'))
    else:
        events.add(('social_history_length', 'social_history', 'heading_not_found'))
    return events, available, has_social


def aggregate_notes(ctx, selected, nihss, premorbid, max_short):
    occurrences = defaultdict(Counter)
    totals = defaultdict(Counter)
    seen = set()
    for key, note in raw_note_rows(ctx, 'discharge', selected):
        if key in seen:
            raise StepError('文字诊断发现同一候选住院有多份小结。')
        seen.add(key)
        stroke, in_analysis = selected[key]
        events, available, has_social = note_events(note['text'], nihss, premorbid, max_short)
        populations = POPULATIONS if in_analysis else POPULATIONS[1:]
        for population in populations:
            for group in ('all', stroke):
                stratum = population, group
                totals[stratum]['all_notes'] += 1
                totals[stratum]['social_heading'] += has_social
                totals[stratum].update(f'nonempty_{region}' for region in available)
                occurrences[stratum].update(events)
    if len(seen) != len(selected):
        raise StepError('补充文字诊断的小结来源与已提取的样本范围不一致。')
    return totals, occurrences


def report_rows(ctx, totals, occurrences, nihss, premorbid):
    definitions = [
        *((family, 'whole_note', name, 'all_notes') for family, patterns in
          (('nihss_mention', nihss), ('premorbid_keyword', premorbid)) for name in ('any', *patterns)),
        *(('nihss_mention', region, 'any', denominator) for region in REGIONS
          for denominator in ('all_notes', f'nonempty_{region}')),
        ('social_history_length', 'social_history', 'heading_not_found', 'all_notes'),
        *(('social_history_length', 'social_history', metric, denominator)
          for metric in ('zero_chars', 'at_most_short_limit') for denominator in ('all_notes', 'social_heading')),
    ]
    minimum = ctx.config['privacy']['min_cell']
    for population in POPULATIONS:
        for stroke in STROKES:
            for family, region, metric, denominator in definitions:
                n = occurrences[population, stroke][family, region, metric]
                total = totals[population, stroke][denominator]
                if not 0 <= n <= total:
                    raise StepError('补充文字诊断的命中计数与分母不一致。')
                share = f'{n / total:.2%}' if min(n, total - n) >= minimum else f'<{minimum}'
                yield population, stroke, family, region, metric, denominator, ctx.mask(n), ctx.mask(total), share


def action(ctx):
    nihss, premorbid, max_short = settings(ctx)
    with ctx.connect() as db:
        selected = targets(ctx, db)
    ctx.log_progress('开始本地统计出院小结中的相关词和段落长度。')
    totals, occurrences = aggregate_notes(ctx, selected, nihss, premorbid, max_short)
    destination = ctx.aggregate('supplement_text')
    ctx.write_csv(destination, ('population', 'stroke_type', 'metric_family', 'section', 'metric',
                                'denominator_definition', 'n', 'denominator', 'proportion'),
                  report_rows(ctx, totals, occurrences, nihss, premorbid))
    return [
        f'阶段一暂定主分析有出院小结 {ctx.mask(totals[POPULATIONS[0], "all"]["all_notes"])} 例。'
        f'排除前主分析年代有时间零点和出院小结 {ctx.mask(totals[POPULATIONS[1], "all"]["all_notes"])} 例。',
        '按两类卒中和合计分别报告全文词汇命中。段落命中同时提供全体有出院小结者和相应段落有正文者的分母。'
        '无法归入已识别标题的正文单列。重复词汇在同一住院去重。',
        f'Social History 去除空白和下划线后报告 0 字符和不超过 {max_short} 字符。'
        '标题缺失另列。词汇命中用于解释提取覆盖。',
        f'结果见 [{destination.name}]({destination.name})。',
    ]


if __name__ == '__main__':
    raise SystemExit(run_step(Path(__file__).name, '补充 A 文本诊断', action))

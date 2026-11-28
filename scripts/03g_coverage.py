"""Report TASK_03 coverage and the single authorized ungrouped event count."""

from argparse import ArgumentParser
import csv
from importlib import import_module
from math import ceil, floor
from pathlib import Path
from time import monotonic

from task03_common import StepError, run_step, sql_literal, write_atomic


KEY = 'subject_id, hadm_id, stay_id'
ANALYSIS_ROLES = ('primary', 'replication')
COVERAGE_COLUMNS = ('protocol_check', 'era_role', 'admission_era', 'stroke_type', 'metric',
                    'denominator_definition', 'n', 'denominator', 'proportion', 'status')


class CoverageReport:
    def __init__(self, ctx, *, d18=False):
        self.ctx = ctx
        self.d18 = d18
        self.minimum = ctx.config['privacy']['min_cell']
        self.rows = []
        self.denominator = 'd18_analysis_population' if d18 else 'analysis_population'
        self.lines = (['# TASK_03 D18 覆盖与描述', '', '覆盖分母使用完整 D18 主分析及时间外重复人群。']
                      if d18 else ['# TASK_03 覆盖与描述', '',
                                   '主分析和时间外重复使用阶段一暂定人群。敏感性年代报告人数和覆盖。'])

    def section(self, title, headings=None):
        self.lines.extend(['', f'## {title}', ''])
        if headings:
            self.table_row(*headings)
            self.table_row(*('---' for _ in headings))

    def table_row(self, *cells):
        self.lines.append('| ' + ' | '.join(map(str, cells)) + ' |')

    def rate(self, section, role, era, stroke, metric, denominator, n, total, target=None, *, bounds=False):
        if not 0 <= n <= total:
            raise StepError('覆盖率的计数与分母不一致。')
        status = ''
        if target is not None:
            status = '通过' if total and n / total >= target else '未通过' if total else '无法判定'
        proportion = f'{n / total:.2%}' if min(n, total - n) >= self.minimum else f'<{self.minimum}'
        if (bounds or self.d18) and total >= self.minimum:
            if n < self.minimum:
                proportion = f'≤{ceil(10000 * (self.minimum - 1) / total) / 100:.2f}%'
            elif total - n < self.minimum:
                proportion = f'≥{floor(10000 * (total - self.minimum + 1) / total) / 100:.2f}%'
        safe_n, safe_total = self.ctx.mask(n), self.ctx.mask(total)
        self.rows.append((section, role, era, stroke, metric, denominator, safe_n, safe_total, proportion, status))
        return f'{safe_n} / {safe_total}（{proportion}）' + (f'，{status}' if status else '')

    def count(self, section, role, era, stroke, metric, population, n, status=''):
        safe_n = self.ctx.mask(n)
        self.rows.append((section, role, era, stroke, metric, population, safe_n, '', '', status))
        return safe_n


def bind_inputs(ctx, db, *, joint_only=False):
    for key in ('cohort', 'exposure', 'analysis_population', 'baseline_covariates'):
        ctx.bind_parquet(db, key, ctx.derived(key))
    if not joint_only:
        ctx.bind_parquet(db, 'note_features', ctx.derived('note_features'))
        for name, module, source in (('admissions', 'hosp', 'admissions'), ('discharge_note_index', 'note', 'discharge')):
            ctx.bind_parquet(db, name, ctx.parquet(module, source))

    db.execute(f'''
        CREATE TEMP VIEW coverage_scope AS
        SELECT p.subject_id, p.hadm_id, p.stay_id, c.era_role, c.admission_era, c.stroke_type, p.t0
        FROM analysis_population p JOIN cohort c USING ({KEY})
        WHERE c.era_role IN ('primary', 'replication')
        UNION ALL
        SELECT c.subject_id, c.hadm_id, c.stay_id, c.era_role, c.admission_era, c.stroke_type, e.t0
        FROM cohort c JOIN exposure e USING ({KEY}) WHERE c.era_role = 'sensitivity' AND e.t0 IS NOT NULL
    ''')
    cohort_count, baseline_count, missing, primary_count = db.execute(f'''
        SELECT (SELECT count(*) FROM coverage_scope), count(*),
               count(*) FILTER (WHERE b.stay_id IS NULL OR s.t0 IS DISTINCT FROM b.t0),
               count(*) FILTER (WHERE s.era_role = 'primary')
        FROM coverage_scope s LEFT JOIN baseline_covariates b USING ({KEY})
    ''').fetchone()
    expected, joined, unique = db.execute(f'''
        SELECT (SELECT count(*) FROM analysis_population), count(*), count(DISTINCT c.stay_id)
        FROM analysis_population p JOIN cohort c USING ({KEY})
        WHERE p.t0 IS NOT NULL AND c.era_role IN ('primary', 'replication')
    ''').fetchone()
    if cohort_count != baseline_count or missing or not primary_count or len({expected, joined, unique}) != 1:
        raise StepError('覆盖范围与阶段一人群或基线协变量的关联核对失败。')


def bind_d18_inputs(ctx, db):
    for table, key in (('cohort', 'cohort'), ('d18_population', 'analysis_population_d18'),
                       ('baseline_covariates', 'baseline_covariates_d21')):
        ctx.bind_parquet(db, table, ctx.derived(key))
    ctx.bind_parquet(db, 'admissions', ctx.parquet('hosp', 'admissions'))
    db.execute(f'''
        CREATE TEMP VIEW coverage_scope AS
        SELECT p.subject_id, p.hadm_id, p.stay_id, p.era_role, c.admission_era, p.stroke_type, p.t0
        FROM d18_population p LEFT JOIN cohort c
          ON c.subject_id = p.subject_id AND c.hadm_id = p.hadm_id AND c.stay_id = p.stay_id
         AND c.era_role = p.era_role AND c.stroke_type = p.stroke_type
    ''')
    expected, joined, unique, mismatched, primary_count = db.execute(f'''
        SELECT (SELECT count(*) FROM d18_population), count(*), count(DISTINCT s.stay_id),
               count(*) FILTER (WHERE s.t0 IS NULL OR s.era_role IS NULL
                 OR s.era_role NOT IN ('primary', 'replication') OR s.admission_era IS NULL
                 OR s.stroke_type IS NULL OR b.stay_id IS NULL OR b.t0 IS DISTINCT FROM s.t0
                 OR b.era_role IS DISTINCT FROM s.era_role OR b.admission_era IS DISTINCT FROM s.admission_era
                 OR b.stroke_type IS DISTINCT FROM s.stroke_type),
               count(*) FILTER (WHERE s.era_role = 'primary')
        FROM coverage_scope s LEFT JOIN baseline_covariates b USING ({KEY})
    ''').fetchone()
    if len({expected, joined, unique}) != 1 or mismatched or not primary_count:
        raise StepError('完整 D18 人群与索引队列或 D21 基线的关联核对失败。')


def joint_coverage(ctx, db, report, *, without_strength=False, structured_only=False):
    rules = ctx.task['coverage_rules']
    strength = '' if without_strength or structured_only else 'AND b.limb_strength_min IS NOT NULL'
    suffix = '_without_strength' if without_strength else ''
    comparison = ('b.limb_strength_min IS NOT NULL' if structured_only else
                  "b.nihss IS NOT NULL AND (b.premorbid_walk <> 'undocumented' OR b.premorbid_adl <> 'undocumented')")
    data = db.execute(f'''
        WITH measured AS (
            SELECT s.era_role, s.admission_era, s.stroke_type,
                   b.age_at_admission IS NOT NULL AND nullif(trim(b.gender), '') IS NOT NULL
                     AND s.stroke_type IS NOT NULL
                     AND b.gcs_eye IS NOT NULL AND b.gcs_motor IS NOT NULL
                     AND (b.gcs_verbal IS NOT NULL OR b.gcs_verbal_ett IS TRUE)
                     {strength} AND b.invasive_ventilation IS NOT NULL
                     AND b.vasopressor IS NOT NULL
                     AND (b.rass IS NOT NULL OR (b.rass_fallback_used IS TRUE AND b.rass_eye_score IS NOT NULL))
                     AND nullif(trim(b.careunit_group), '') IS NOT NULL
                     AND nullif(trim(b.insurance), '') IS NOT NULL AND nullif(trim(b.admission_location), '') IS NOT NULL
                       AS has_structured,
                   {comparison} AS has_comparison
            FROM coverage_scope s JOIN baseline_covariates b USING ({KEY})
        )
        SELECT era_role, admission_era, stroke_type, count(*), count(*) FILTER (WHERE has_structured),
               count(*) FILTER (WHERE has_structured AND has_comparison)
        FROM measured GROUP BY ALL ORDER BY admission_era, stroke_type
    ''').fetchall()
    if structured_only:
        report.section('4 关键字段联合覆盖', ('年代', '角色', '卒中类型', '含肢体肌力', '不含肢体肌力'))
        for role, era, stroke, total, without_muscle, with_muscle in data:
            full = report.rate(4, role, era, stroke, 'joint_structured', report.denominator,
                               with_muscle, total, rules['joint_min'])
            comparator = report.rate(4, role, era, stroke, 'joint_structured_without_strength', report.denominator,
                                     without_muscle, total, rules['joint_min'], bounds=True)
            report.table_row(era, role, stroke, full, comparator)
        report.lines.extend(['', '按 D20 和 D21，主分析关键字段联合覆盖采用结构化口径。'
                             'GCS 语言项为插管时允许用已记录的睁眼和运动。RASS 缺失仅在满足规则时使用睁眼。'])
        return
    report.section('4 关键字段联合覆盖', ('年代', '角色', '卒中类型', '结构化口径', '加入 NIHSS 和病前功能'))
    for role, era, stroke, total, structured, with_text in data:
        target = rules['joint_min'] if role in ANALYSIS_ROLES else None
        structured_result = report.rate(4, role, era, stroke, 'joint_structured' + suffix,
                                        'analysis_scope', structured, total, target, bounds=without_strength)
        with_text_result = (report.rate(4, role, era, stroke, 'joint_with_nihss_and_premorbid' + suffix, 'analysis_scope',
                                        with_text, total, target, bounds=without_strength) if role == 'primary' else '不适用')
        report.table_row(era, role, stroke, structured_result, with_text_result)
    report.lines.extend(['', '病前步行或日常生活至少一项有记录即视为可用。居住情况单独报告。'
                         'GCS 语言项为插管时允许用已记录的睁眼和运动。RASS 缺失仅在满足规则时使用睁眼。'])


def transfer_and_monitoring(ctx, db, report):
    grace = ctx.config['strategies']['grace_hours_A']
    if type(grace) is not int or grace <= 0:
        raise StepError('宽限期配置无效。')
    data = db.execute(f'''
        SELECT s.era_role, s.admission_era, count(*),
               count(*) FILTER (WHERE c.outtime > s.t0 AND c.outtime <= s.t0 + INTERVAL {grace} HOUR
                                AND (c.deathtime IS NULL OR c.outtime < c.deathtime)
                                AND (c.dischtime IS NULL OR c.outtime <= c.dischtime)),
               count(*) FILTER (WHERE (b.thrombolysis_in_hospital IS TRUE OR b.thrombolysis_outside IS TRUE)
                                AND b.thrombectomy IS FALSE AND b.prior_invasive_ventilation IS FALSE
                                AND b.prior_vasopressor IS FALSE AND b.prior_evd IS FALSE),
               count(*) FILTER (WHERE b.outside_hospital_transfer IS TRUE)
        FROM coverage_scope s JOIN cohort c USING ({KEY}) JOIN baseline_covariates b USING ({KEY})
        WHERE s.era_role IN ('primary', 'replication') GROUP BY s.era_role, s.admission_era ORDER BY s.admission_era
    ''').fetchall()
    report.section('7、13 转出 ICU 与照护构成', ('年代', '角色', '宽限期内转出 ICU', '仅溶栓后监护', '外院转入'))
    for role, era, total, exited, monitored, outside in data:
        report.table_row(era, role,
                         report.rate(7, role, era, '', 'icu_exit_during_grace', report.denominator, exited, total),
                         report.rate(13, role, era, '', 'thrombolysis_monitoring_only', report.denominator, monitored, total),
                         report.rate(13, role, era, '', 'outside_hospital_transfer', report.denominator, outside, total))
    report.lines.extend(['', f'转出窗口为时间零点后至 {grace} 小时，含结束边界。与死亡同刻的 ICU 结束归为死亡。'
                         '仅溶栓后监护需无取栓且时间零点前无有创通气、升压药和引流。'])


def text_and_note_coverage(ctx, db, report):
    note_years = db.execute('''
        WITH admissions_with_notes AS (SELECT DISTINCT subject_id, hadm_id FROM discharge_note_index)
        SELECT c.era_role, c.admission_era, count(*), count(n.hadm_id)
        FROM cohort c LEFT JOIN admissions_with_notes n USING (subject_id, hadm_id)
        GROUP BY ALL ORDER BY c.admission_era
    ''').fetchall()
    report.section('11 出院小结年代覆盖', ('年代', '角色', '有出院小结 / 初始队列'))
    for role, era, total, n in note_years:
        report.table_row(era, role, report.rate(11, role, era, '', 'discharge_note', 'index_cohort', n, total))

    fields = {
        'nihss': (8, 'NIHSS', 'n.nihss IS NOT NULL'),
        'premorbid_function': (9, '病前功能（步行或日常生活）',
                               "n.premorbid_walk <> 'undocumented' OR n.premorbid_adl <> 'undocumented'"),
        'premorbid_walk': (9, '病前步行', "n.premorbid_walk <> 'undocumented'"),
        'premorbid_adl': (9, '病前日常生活', "n.premorbid_adl <> 'undocumented'"),
        'premorbid_residence': (9, '病前居住', "n.premorbid_residence <> 'undocumented'"),
        'premorbid_all_three': (9, '病前三项都有记录', "n.premorbid_walk <> 'undocumented'"
                               " AND n.premorbid_adl <> 'undocumented' AND n.premorbid_residence <> 'undocumented'"),
    }
    counts = ', '.join(f'count(*) FILTER (WHERE n.has_discharge_note AND ({expression}))'
                       for _, _, expression in fields.values())
    rows = db.execute(f'''
        SELECT n.era_role, c.admission_era, c.stroke_type, count(*),
               count(*) FILTER (WHERE n.has_discharge_note), {counts}
        FROM note_features n JOIN cohort c USING ({KEY})
        GROUP BY n.era_role, c.admission_era, c.stroke_type ORDER BY c.admission_era, c.stroke_type
    ''').fetchall()
    rules = ctx.task['coverage_rules']
    report.section('8–9 文本特征提取', ('年代', '角色', '卒中类型', '特征', '有出院小结者', '初始有时间零点者'))
    for role, era, stroke, t0_total, note_total, *values in rows:
        for (metric, (check, label, _)), n in zip(fields.items(), values, strict=True):
            observed = report.rate(check, role, era, stroke, metric, 'index_t0_with_note', n, note_total)
            overall = report.rate(check, role, era, stroke, metric, 'index_t0', n, t0_total)
            report.table_row(era, role, stroke, label, observed, overall)
    primary = [row for row in rows if row[0] == 'primary']
    primary_t0 = sum(row[3] for row in primary)
    primary_notes = sum(row[4] for row in primary)
    thresholds = {'nihss': rules['nihss_min'], 'premorbid_function': rules['premorbid_min']}
    for index, (metric, (check, label, _)) in enumerate(fields.items(), start=5):
        n = sum(row[index] for row in primary)
        observed = report.rate(check, 'primary', '', '', metric, 'index_t0_with_note', n, primary_notes,
                               thresholds.get(metric))
        overall = report.rate(check, 'primary', '', '', metric, 'index_t0', n, primary_t0)
        report.table_row('主分析合计', 'primary', '全部卒中类型', label, observed, overall)
    report.lines.extend(['', '文本提取门槛使用有出院小结的初始时间零点人群。人工一致性待阶段二。'])


def drainage_coverage(ctx, report):
    path = ctx.aggregate('drainage_coverage')
    if not path.is_file():
        raise StepError('缺少已生成的引流可判定汇总。')
    report.section('10 引流可判定性', ('角色', '分母', '可判定 / 在位', '处置'))
    displayed = set()
    with path.open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            role, population = row['era_role'], row['denominator_definition']
            if role not in ANALYSIS_ROLES or row['metric'] != 'all_present_nodes_known':
                continue
            displayed.add((role, population))
            status = {'retain': '保留', 'exclude': '排除', 'no_at_risk': '无在位分母'}.get(row['decision'], '')
            report.rows.append((10, role, '', '', row['metric'], population,
                                row['n'], row['denominator'], row['proportion'], status))
            report.table_row(role, population, f'{row["n"]} / {row["denominator"]}（{row["proportion"]}）', status)
    if not {(role, population) for role in ANALYSIS_ROLES for population in ('index_cohort', 'index_t0')}.issubset(displayed):
        raise StepError('引流汇总缺少规定的年代或分母。')
    report.lines.extend(['', '正式处置按全部队列中至少有一个在位节点者判定。'
                         f'其他分母与引流类型见 [{path.name}]({path.name})。'])


def ampac(ctx, db, report):
    rules = ctx.task['coverage_rules']
    basic, daily = rules['am_pac_basic_itemid'], rules['am_pac_daily_itemid']
    low, high = rules['am_pac_score_range']
    if (type(basic) is not int or type(daily) is not int or basic == daily
            or any(type(value) not in (int, float) for value in (low, high)) or low >= high):
        raise StepError('AM-PAC 条目或数值范围配置无效。')
    ctx.bind_parquet(db, 'ampac_items', ctx.parquet('icu', 'd_items'))
    mapped = dict(db.execute('''
        SELECT itemid, label FROM ampac_items WHERE lower(linksto) = 'chartevents' AND itemid IN (?, ?)
    ''', [basic, daily]).fetchall())
    if not (str(mapped.get(basic, '')).lower().startswith('basic mobility')
            and str(mapped.get(daily, '')).lower().startswith('daily activity')):
        raise StepError('本地 d_items 无法确认已批准的两个 AM-PAC 评分条目。')
    ctx.bind_parquet(db, 'ampac_compact', ctx.parquet('icu', 'chartevents'))
    candidates = db.execute(f'''
        SELECT count(*) FROM ampac_compact c JOIN coverage_scope s USING ({KEY})
        WHERE s.era_role = 'primary' AND c.itemid IN (?, ?) AND c.charttime IS NOT NULL AND c.valuenum IS NULL
    ''', [basic, daily]).fetchone()[0]
    source = 'ampac_compact'
    if candidates:
        extract = import_module('02_0_extract_items')
        source = extract.raw_relation(ctx, 'icu', 'chartevents',
                                     ('subject_id', 'hadm_id', 'stay_id', 'itemid', 'charttime', 'value', 'valuenum'))
    conversion = import_module('01b_to_parquet')
    heartbeat = ctx.config['task_01']['conversion']['heartbeat_seconds']
    ctx.log_progress('汇总主分析人群 AM-PAC 可解析评分覆盖。')
    with conversion.progress_heartbeat(ctx, '3.5 AM-PAC', monotonic(), heartbeat):
        total, once, repeated, daily_once = db.execute(f'''
            WITH scored AS (
                SELECT c.subject_id, c.hadm_id, c.stay_id, c.itemid, c.charttime,
                       coalesce(c.valuenum, try_cast(trim(c.value) AS DOUBLE)) AS score
                FROM {source} c JOIN coverage_scope s USING ({KEY})
                WHERE s.era_role = 'primary' AND c.itemid IN (?, ?) AND c.charttime IS NOT NULL
            ), measurements AS (
                SELECT subject_id, hadm_id, stay_id,
                       count(DISTINCT charttime) FILTER (WHERE itemid = ? AND score BETWEEN ? AND ?) AS mobility,
                       count(DISTINCT charttime) FILTER (WHERE itemid = ? AND isfinite(score)) AS daily
                FROM scored GROUP BY ALL
            )
            SELECT count(*), count(*) FILTER (WHERE a.mobility >= 1),
                   count(*) FILTER (WHERE a.mobility >= 2), count(*) FILTER (WHERE a.daily >= 1)
            FROM coverage_scope s LEFT JOIN measurements a USING ({KEY}) WHERE s.era_role = 'primary'
        ''', [basic, daily, basic, low, high, daily]).fetchone()
    report.section('12 AM-PAC 主分析覆盖', ('指标', '测量覆盖'))
    for metric, label, n, target in (
        ('ampac_basic_any', 'Basic Mobility 至少一次', once, rules['am_pac_min']),
        ('ampac_basic_repeat', 'Basic Mobility 至少两次', repeated, None),
        ('ampac_daily_any', 'Daily Activity 至少一次', daily_once, None),
    ):
        report.table_row(label, report.rate(12, 'primary', '', '', metric, report.denominator, n, total, target))
    report.lines.extend(['', f'Basic Mobility 计入可解析为 {low}–{high} 分的记录。同一次住院中同一记录时刻只计一次。'
                         'Daily Activity 仅描述可解析数值的覆盖。'])


def flow_and_events(ctx, db, report):
    report.section('14 队列人数与排除流程', ('年代', '角色', '仅真正 ICU', '含中间照护单元'))
    counts = db.execute('''
        SELECT era_role, admission_era, count(*) FILTER (WHERE careunit_group = 'true_icu'), count(*)
        FROM cohort GROUP BY ALL ORDER BY admission_era
    ''').fetchall()
    for role, era, exclusive, all_units in counts:
        report.table_row(era, role,
                         report.count(14, role, era, '', 'true_icu_patients', 'index_cohort', exclusive),
                         report.count(14, role, era, '', 'all_included_unit_patients', 'index_cohort', all_units))
    target = ctx.task['coverage_rules']['cohort_reference_min']
    for index, metric, label in ((2, 'true_icu_patients', '真正 ICU 合计'), (3, 'all_included_unit_patients', '纳入单元合计')):
        n = sum(row[index] for row in counts)
        status = '达到参考人数' if n >= target else '低于参考人数'
        report.table_row('全部年代', '', label, report.count(14, '', '', '', metric, 'index_cohort', n, status))
    flow = ctx.aggregate('flow')
    if not flow.is_file():
        raise StepError('缺少阶段一纳排流程汇总。')
    report.lines.extend(['', f'参考人数为 {target:,}。原始流程汇总见 [{flow.name}]({flow.name})。',
                         '', '### 排除流程', ''])
    report.table_row('角色', '步骤', '保留人数', '排除人数', '状态')
    report.table_row('---', '---', '---:', '---:', '---')
    with flow.open(encoding='utf-8-sig', newline='') as source:
        steps = list(csv.DictReader(source))
    if not steps:
        raise StepError('阶段一纳排流程汇总为空。')
    for step in steps:
        role, label, status = step['era_role'], step['step'], step['status']
        remaining, excluded = step['patients_remaining'], step['patients_excluded']
        report.table_row(role, label, remaining, excluded, status)
        for metric, value in (('flow_remaining', remaining), ('flow_excluded', excluded)):
            if value:
                report.rows.append((14, role, '', '', metric, label, value, '', '', status))
    adverse_total(ctx, db, report)


def adverse_total(ctx, db, report, *, d18=False):
    unfavorable = ', '.join(sql_literal(value.strip().upper()) for value in ctx.config['outcome_definition']['adverse'])
    if not unfavorable:
        raise StepError('缺少已确认的不良结局定义。')
    events, matched, unique, expected = db.execute(f'''
        SELECT count(*) FILTER (WHERE a.hospital_expire_flag = 1
                                OR upper(trim(a.discharge_location)) IN ({unfavorable})),
               count(*), count(DISTINCT s.hadm_id), (SELECT count(*) FROM coverage_scope WHERE era_role = 'primary')
        FROM coverage_scope s JOIN admissions a USING (subject_id, hadm_id) WHERE s.era_role = 'primary'
    ''').fetchone()
    if len({matched, unique, expected}) != 1:
        raise StepError('唯一允许的结局总数未能匹配全部主分析住院。')
    report.section('6 主分析不良结局总数')
    denominator = 'd18_primary_analysis_population' if d18 else 'primary_analysis_population'
    total = report.count(6, '', '', '', 'overall_adverse_events', denominator, events)
    population = 'D18' if d18 else '阶段一暂定'
    report.lines.append(f'{population}主分析人群不良结局总数为 {total}。')


def action(ctx):
    report = CoverageReport(ctx)
    with ctx.connect() as db:
        bind_inputs(ctx, db)
        joint_coverage(ctx, db, report)
        transfer_and_monitoring(ctx, db, report)
        text_and_note_coverage(ctx, db, report)
        drainage_coverage(ctx, report)
        ampac(ctx, db, report)
        flow_and_events(ctx, db, report)
    ctx.write_csv(ctx.aggregate('coverage_counts'), COVERAGE_COLUMNS, report.rows)
    write_atomic(ctx.aggregate('coverage'), lambda handle: handle.write('\n'.join(report.lines) + '\n'))
    return ['已汇总关键字段、文本、引流及 AM-PAC 覆盖，照护构成和流程人数。',
            '按授权仅汇总阶段一主分析人群的不良结局总数。']


def supplement_strength(ctx):
    report = CoverageReport(ctx)
    with ctx.connect() as db:
        bind_inputs(ctx, db, joint_only=True)
        joint_coverage(ctx, db, report, without_strength=True)
    ctx.write_csv(ctx.aggregate('supplement_coverage'), COVERAGE_COLUMNS, report.rows)
    return ['已使用原联合覆盖范围和分层，仅移除肢体肌力要求。保留仅结构化和加入 NIHSS、病前功能两个版本。']


def restricted_coverage(ctx):
    report = CoverageReport(ctx, d18=True)
    with ctx.connect() as db:
        bind_d18_inputs(ctx, db)
        joint_coverage(ctx, db, report, structured_only=True)
        adverse_total(ctx, db, report, d18=True)
        transfer_and_monitoring(ctx, db, report)
        ampac(ctx, db, report)
    ctx.write_csv(ctx.aggregate('restricted_coverage_counts'), COVERAGE_COLUMNS, report.rows)
    write_atomic(ctx.aggregate('restricted_coverage'), lambda handle: handle.write('\n'.join(report.lines) + '\n'))
    return ['已用完整 D18 人群重算方案 11.2 第 4、6、7、12、13 项。',
            '按授权仅汇总 D18 主分析人群的不良结局总数。']


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--supplement-strength', action='store_true')
    mode.add_argument('--d18', action='store_true')
    args = parser.parse_args()
    if args.supplement_strength:
        raise SystemExit(run_step(Path(__file__).name, '补充 F 关键字段联合覆盖', supplement_strength))
    if args.d18:
        raise SystemExit(run_step(Path(__file__).name, 'B D18 覆盖与描述', restricted_coverage))
    raise SystemExit(run_step(Path(__file__).name, '3.5 覆盖与描述', action))

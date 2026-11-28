"""Generate a local-only first-stage review workbook from the configured sample."""

import csv
import gzip
import math
import os
import random
import unicodedata
from collections import defaultdict, deque
from contextlib import closing
from datetime import timedelta
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import Workbook
from openpyxl.drawing.spreadsheet_drawing import SpreadsheetDrawing
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet._writer import WorksheetWriter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.writer.excel import ExcelWriter

from task02_common import StepError, review_assessment_nodes, run_step, sql_literal


REVIEW_HEADERS = (
    '研究编号', '首次达标时间能否判定', '人工首次达标时间', '本次 ICU 住院期间是否离床',
    '首次离床时间能否确认', '人工首次离床时间',
    '首次离床是否为吊机或被动转移', '是否存在目标与实际混淆', '卧床医嘱能否识别',
    '神经功能恶化能否识别', '治疗限制（舒适治疗）能否识别', '备注',
)
REVIEW_STRATA = {'within_24h', 'later_or_not_mobilized', 'icu_exit_or_death_within_24h'}
CHART_EVENT_ROLES = (
    'jhhlm', 'mobility_goal', 'rass', 'gcs', 'code_status',
    'neuro_drain_type', 'neuro_drain_status', 'neuro_drain_type_2', 'neuro_drain_status_2',
)
VITAL_ROLES = ('hr', 'map', 'spo2')
PROCEDURE_ROLES = ('ventilation', 'evd_procedure', 'lumbar_drain_procedure')
DATE_FORMAT = 'yyyy-mm-dd hh:mm'
DATE_FORMAT_SECONDS = 'yyyy-mm-dd hh:mm:ss'
TITLE_FILL = PatternFill('solid', fgColor='193848')
INPUT_FILL = PatternFill('solid', fgColor='EAF4FA')
REFERENCE_FILL = PatternFill('solid', fgColor='EAF0F1')
BODY_FONT = Font(name='Microsoft YaHei', color='172B36')


class InMemorySheetWriter(ExcelWriter):
    """Write worksheet XML directly to the workbook ZIP instead of OS temp files."""

    def write_worksheet(self, sheet):
        sheet._drawing = SpreadsheetDrawing()
        with BytesIO() as content:
            writer = WorksheetWriter(sheet, out=content)
            writer.write()
            sheet._rels = writer._rels
            self._archive.writestr(sheet.path.lstrip('/'), content.getbuffer())
        self.manifest.append(sheet)


def new_staging_path(target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as handle:
        return Path(handle.name)


def install_output(staged, target):
    if os.name == 'nt':
        staged.rename(target)
    else:
        os.link(staged, target)


def publish_review_outputs(ctx, db, workbook, selected, target, key_target):
    staged_workbook = new_staging_path(target)
    staged_key = None
    key_installed = workbook_installed = False
    try:
        staged_key = new_staging_path(key_target)
        with ZipFile(staged_workbook, 'w', compression=ZIP_DEFLATED, allowZip64=True) as archive:
            InMemorySheetWriter(workbook, archive).write_data()
        db.execute('''CREATE TEMP TABLE review_key_output (
            research_id INTEGER PRIMARY KEY,
            algorithm_t0 TIMESTAMP NOT NULL,
            algorithm_first_oob_time TIMESTAMP,
            algorithm_mobilized BOOLEAN NOT NULL,
            timeline_end TIMESTAMP NOT NULL,
            admittime TIMESTAMP NOT NULL,
            icu_intime TIMESTAMP NOT NULL,
            icu_outtime TIMESTAMP NOT NULL,
            timeline_start TIMESTAMP NOT NULL
        )''')
        rows = []
        for number, case in enumerate(selected, 1):
            timeline_start, timeline_end = timeline_window(ctx, case)
            rows.append((number, case['t0'], case['first_oob_time'], case['first_oob_time'] is not None,
                         timeline_end, case['admittime'], case['intime'], case['outtime'], timeline_start))
        db.executemany('INSERT INTO review_key_output VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', rows)
        compression = ctx.config['task_01']['conversion']['compression']
        copied = db.execute(f'''
            COPY (SELECT * FROM review_key_output ORDER BY research_id) TO {sql_literal(staged_key)}
            (FORMAT PARQUET, COMPRESSION {sql_literal(compression)})
        ''').fetchone()[0]
        if copied != len(selected):
            raise StepError('本地核查编号键写入数量与抽样不一致。')
        install_output(staged_key, key_target)
        key_installed = True
        install_output(staged_workbook, target)
        workbook_installed = True
    except FileExistsError:
        raise StepError('本地核查表或编号键已存在。已保留现有文件。') from None
    finally:
        staged_workbook.unlink(missing_ok=True)
        if staged_key is not None:
            staged_key.unlink(missing_ok=True)
        if key_installed and not workbook_installed:
            key_target.unlink(missing_ok=True)


def local_text(value):
    return ''.join(char if (char in '\t\n\r' or 0x20 <= ord(char) <= 0xD7FF or
                           0xE000 <= ord(char) <= 0xFFFD or 0x10000 <= ord(char) <= 0x10FFFF)
                   else f'\\u{ord(char):04x}' for char in value)


def cell_value(sheet, row, column, value):
    cell = sheet.cell(row, column)
    if isinstance(value, str):
        if len(value) > 32767:
            raise StepError('本地核查表的单元格文本超过 Excel 上限。')
        cell.value = local_text(value)
        cell.data_type = 's'
    else:
        cell.value = value
        if hasattr(value, 'hour'):
            cell.number_format = DATE_FORMAT
    cell.font = BODY_FONT
    cell.alignment = Alignment(vertical='top')
    return cell


def row_values(sheet, row, values):
    for column, value in enumerate(values, 1):
        cell_value(sheet, row, column, value)


def header(sheet, row, headers, widths, height=31):
    row_values(sheet, row, headers)
    for column, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(column)].width = width
        cell = sheet.cell(row, column)
        cell.fill = TITLE_FILL
        cell.font = Font(name='Microsoft YaHei', color='FFFFFF', bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical='center')
    sheet.row_dimensions[row].height = height
    sheet.sheet_view.showGridLines = False


def pick_cases(candidates, count, seed):
    buckets = defaultdict(list)
    for case in candidates:
        buckets[case['stroke_type'], case['review_stratum']].append(case)
    rng = random.Random(seed)
    keys = sorted(buckets)
    rng.shuffle(keys)
    for records in buckets.values():
        rng.shuffle(records)
    queue = deque((key, iter(buckets[key])) for key in sorted(keys, key=lambda key: len(buckets[key])))
    chosen, patients = [], set()
    while queue and len(chosen) < count:
        key, bucket = queue.popleft()
        for case in bucket:
            if case['subject_id'] in patients:
                continue
            patients.add(case['subject_id'])
            chosen.append(case)
            queue.append((key, bucket))
            break
    return chosen


def query_cases(ctx, db):
    cursor = db.execute('''
        SELECT e.subject_id, e.hadm_id, e.stay_id, c.stroke_type, c.admission_era,
            c.admittime, c.intime, c.outtime, e.t0, e.first_oob_time, e.review_stratum
        FROM exposure e JOIN cohort c USING (subject_id, hadm_id, stay_id)
        WHERE c.era_role = 'primary' AND c.admission_era IN (SELECT unnest(?))
            AND e.t0 IS NOT NULL AND e.review_stratum IS NOT NULL
        ORDER BY e.subject_id, e.hadm_id, e.stay_id
    ''', [ctx.config['eras']['primary']])
    columns = [field[0] for field in cursor.description]
    cases = [dict(zip(columns, row)) for row in cursor.fetchall()]
    if any(case['review_stratum'] not in REVIEW_STRATA for case in cases):
        raise StepError('暴露文件中的抽样层与本地核查分层约定不一致。')
    options = ctx.config['review_step1']
    selected = pick_cases(cases, options['n_cases'], options['seed'])
    if len(selected) != options['n_cases']:
        raise StepError(f'符合本地核查抽样条件的独立患者不足。可抽样 {ctx.mask(len(selected))} 例。')
    return selected


def read_item_map(ctx, db):
    path = ctx.aggregate('chart_item_map')
    if not path.is_file():
        raise StepError('条目映射汇总缺失。')
    by_role = defaultdict(dict)
    with path.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            by_role[row['role']][int(row['itemid'])] = (row['label'], row['unitname'])
    rules = ctx.task.get('grid_rules', {})
    review = ctx.task.get('review_sources', {})
    fallback = rules['rass_fallback']
    pressor_ids = {itemid for drug in rules.get('vasopressor_drugs', {}).values() for itemid in drug['itemids']}
    for role, table, configured in (
        ('vasopressor', 'inputevents', pressor_ids),
        ('sedative_infusion', 'inputevents', {item for ids in fallback['sedative_drugs'].values() for item in ids}),
        ('ventilation', 'procedureevents', set(review.get('ventilation_itemids', [])) |
         set(fallback['invasive_ventilation_itemids'])),
    ):
        ids = sorted({int(itemid) for itemid in configured})
        if ids:
            rows = db.execute('''
                SELECT itemid, label, unitname FROM d_items
                WHERE lower(linksto) = ? AND itemid IN (SELECT unnest(?))
            ''', [table, ids]).fetchall()
            if {row[0] for row in rows} != set(ids):
                raise StepError('核查表的药物或通气配置与本地 d_items 来源不一致。')
            by_role[role] = {itemid: (label, unit) for itemid, label, unit in rows}
    return by_role


def timeline_window(ctx, case):
    options = ctx.config['review_step1']
    admittime, intime, outtime = (case[field] for field in ('admittime', 'intime', 'outtime'))
    if None in (admittime, intime, outtime) or outtime < intime:
        raise StepError('抽样病例存在缺失或无效的入院及 ICU 时间，无法构建核查窗。')
    starts = max(admittime, intime - timedelta(hours=options['window_hours_before_icu']))
    ends = min(outtime + timedelta(hours=options['window_hours_after_icu']),
               intime + timedelta(days=options['window_days_from_icu_intime']))
    if starts > ends:
        raise StepError('抽样病例的核查窗起止范围无效。')
    return starts, ends


def restrict_to_sample(ctx, db, selected, role_map):
    """Scan each source once, keeping only requested local timeline rows in memory."""

    db.execute('''CREATE TEMP TABLE review_scope (
        subject_id BIGINT, hadm_id BIGINT, stay_id BIGINT, starts TIMESTAMP, ends TIMESTAMP
    )''')
    db.executemany('INSERT INTO review_scope VALUES (?, ?, ?, ?, ?)', [
        (case['subject_id'], case['hadm_id'], case['stay_id'], *timeline_window(ctx, case)) for case in selected
    ])
    chart_ids = sorted({itemid for role in (*CHART_EVENT_ROLES, *VITAL_ROLES) for itemid in role_map[role]})
    db.execute('''
        CREATE TEMP TABLE sample_chart AS
        SELECT e.subject_id, e.hadm_id, e.stay_id, e.charttime, e.itemid, e.value, e.valuenum, e.valueuom
        FROM chart_items e JOIN review_scope s USING (subject_id, hadm_id, stay_id)
        WHERE e.charttime BETWEEN s.starts AND s.ends AND e.itemid IN (SELECT unnest(?))
    ''', [chart_ids])
    rules = ctx.task['grid_rules']
    fallback = rules['rass_fallback']
    for source, sample, roles, categories, ignored_statuses in (
        ('inputevents', 'vasopressor', ('vasopressor',), rules['vasopressor_continuous_categories'],
         rules['vasopressor_ignore_status']),
        ('inputevents', 'sedative_infusion', ('sedative_infusion',), fallback['continuous_categories'],
         fallback['ignored_statuses']),
        ('procedureevents', 'procedureevents', PROCEDURE_ROLES, None, None),
    ):
        ids = sorted({itemid for role in roles for itemid in role_map[role]})
        if ids:
            end_in_window = 'coalesce(e.endtime, e.starttime) >= s.starts'
            conditions = ''
            rates = ''
            parameters = [ids]
            if source == 'inputevents':
                if not categories:
                    raise StepError('缺少用于核查表的持续输注类型配置。')
                rates = ', e.rate, e.rateuom'
                end_in_window = '(e.endtime IS NULL OR e.endtime >= s.starts)'
                conditions = '''
                    AND lower(trim(e.ordercategorydescription)) IN (SELECT unnest(?))
                    AND NOT coalesce(lower(trim(e.statusdescription)) IN (SELECT unnest(?)), FALSE)
                    AND (e.rate IS NULL OR e.rate > 0) AND (e.endtime IS NULL OR e.endtime > e.starttime)
                '''
                parameters.extend([[value.strip().lower() for value in group] for group in (categories, ignored_statuses)])
            db.execute(f'''
                CREATE TEMP TABLE sample_{sample} AS
                SELECT e.subject_id, e.hadm_id, e.stay_id, e.starttime, e.endtime, e.itemid, e.statusdescription{rates}
                FROM {source} e JOIN review_scope s USING (subject_id, hadm_id, stay_id)
                WHERE e.starttime <= s.ends AND {end_in_window}
                    AND e.itemid IN (SELECT unnest(?))
                    {conditions}
            ''', parameters)
    db.execute('''
        CREATE TEMP TABLE sample_transfers AS
        SELECT e.subject_id, e.hadm_id, e.intime, e.eventtype, e.careunit
        FROM transfers e JOIN review_scope s USING (subject_id, hadm_id)
        WHERE e.intime BETWEEN s.starts AND s.ends
    ''')
    activity = ctx.config['task_01']['inventory']['poe_activity_keyword']
    db.execute('''
        CREATE TEMP TABLE sample_poe_activity AS
        SELECT e.subject_id, e.hadm_id, e.ordertime, e.order_type, e.order_subtype
        FROM poe e JOIN review_scope s USING (subject_id, hadm_id)
        WHERE e.ordertime BETWEEN s.starts AND s.ends AND contains(lower(e.order_subtype), lower(?))
    ''', [activity])
    db.execute('''
        CREATE TEMP TABLE sample_poe_code_status AS
        SELECT e.subject_id, e.hadm_id, e.ordertime, e.field_value
        FROM poe_code_status e JOIN review_scope s USING (subject_id, hadm_id)
        WHERE e.ordertime BETWEEN s.starts AND s.ends
    ''')


def event_timeline(ctx, db, case, role_map):
    starts, ends = timeline_window(ctx, case)
    event_parts = (case['subject_id'], case['hadm_id'], case['stay_id'])
    timestamped = {itemid: label for role in CHART_EVENT_ROLES for itemid, (label, _) in role_map[role].items()}
    hourly_vitals = {itemid: (label, unit) for role in VITAL_ROLES
                     for itemid, (label, unit) in role_map[role].items()}
    rows = []
    if timestamped:
        for when, itemid, value, valuenum, unit in db.execute('''
            SELECT charttime, itemid, value, valuenum, valueuom FROM sample_chart
            WHERE subject_id = ? AND hadm_id = ? AND stay_id = ? AND itemid IN (SELECT unnest(?))
        ''', [*event_parts, list(timestamped)]).fetchall():
            rows.append((when, 'chartevents', itemid, timestamped[itemid], value, valuenum, unit))
    if hourly_vitals:
        for when, itemid, value, unit in db.execute('''
            SELECT date_trunc('hour', charttime) AS chart_hour, itemid, median(valuenum), valueuom FROM sample_chart
            WHERE subject_id = ? AND hadm_id = ? AND stay_id = ?
                AND itemid IN (SELECT unnest(?)) AND valuenum IS NOT NULL
            GROUP BY chart_hour, itemid, valueuom
        ''', [*event_parts, list(hourly_vitals)]).fetchall():
            label, dictionary_unit = hourly_vitals[itemid]
            rows.append((max(when, starts), 'chartevents', itemid, label, '每小时中位数', value, unit or dictionary_unit))

    for source, sample, role, rate_expr, unit_expr in (
        ('inputevents', 'vasopressor', 'vasopressor', 'rate', 'rateuom'),
        ('inputevents', 'sedative_infusion', 'sedative_infusion', 'rate', 'rateuom'),
        *(('procedureevents', 'procedureevents', role, 'NULL', 'NULL') for role in PROCEDURE_ROLES),
    ):
        mapping = role_map[role]
        if not mapping:
            continue
        for start, end, itemid, state, rate, unit in db.execute(f'''
            SELECT starttime, endtime, itemid, statusdescription, {rate_expr}, {unit_expr} FROM sample_{sample}
            WHERE subject_id = ? AND hadm_id = ? AND stay_id = ? AND itemid IN (SELECT unnest(?))
        ''', [*event_parts, list(mapping)]).fetchall():
            label = mapping[itemid][0]
            suffix = f' · {state}' if state else ''
            if start is not None and starts <= start <= ends:
                rows.append((start, source, itemid, label, '记录起始' + suffix, rate, unit))
            elif start is not None and start < starts:
                status = '窗口开始前已有起始记录，结束时间缺失' if end is None else '窗口开始时该记录时段尚未结束'
                rows.append((starts, source, itemid, label, status + suffix, rate, unit))
            if end is not None and starts <= end <= ends:
                rows.append((end, source, itemid, label, '记录结束' + suffix, rate, unit))

    for when, eventtype, careunit in db.execute('''
        SELECT intime, eventtype, careunit FROM sample_transfers WHERE subject_id = ? AND hadm_id = ?
    ''', list(event_parts[:2])).fetchall():
        rows.append((when, 'transfers', None, '护理单元记录', eventtype, None, careunit))
    for when, order_type, order_subtype in db.execute('''
        SELECT ordertime, order_type, order_subtype FROM sample_poe_activity WHERE subject_id = ? AND hadm_id = ?
    ''', list(event_parts[:2])).fetchall():
        rows.append((when, 'poe', None, 'Activity 医嘱类型', order_type, None, order_subtype))
    for when, status in db.execute('''
        SELECT ordertime, field_value FROM sample_poe_code_status WHERE subject_id = ? AND hadm_id = ?
    ''', list(event_parts[:2])).fetchall():
        rows.append((when, 'poe_detail', None, 'Code status', status, None, None))
    return sorted(rows, key=lambda row: (row[0], row[1], row[2] or -1, str(row[4]), str(row[5])))


def article_rows(sheet, row, title, text):
    cell = cell_value(sheet, row, 1, title)
    cell.font = Font(name='Microsoft YaHei', color='193848', bold=True)
    sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
    row += 1
    for line in text.splitlines(keepends=True):
        for index in range(0, len(line), 550):
            value = line[index:index + 550]
            cell = cell_value(sheet, row, 1, value)
            cell.alignment = Alignment(wrap_text=True, vertical='top')
            sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
            width = sum(2 if unicodedata.east_asian_width(char) in ('F', 'W') else 1 for char in value)
            sheet.row_dimensions[row].height = 16 * (1 + math.ceil(width / 135))
            row += 1
    return row + 1


def write_discharge_notes(ctx, book, selected, note_rows):
    selected_sheets = {(str(case['subject_id']), str(case['hadm_id'])): name
                       for case, name in selected}
    present = set()
    source = ctx.raw('note', 'discharge')
    options = ctx.config['task_01']['conversion']['csv']
    options = options | options.get('module_options', {}).get('note', {})
    if not source.is_file():
        raise StepError('原始出院小结文件缺失。')
    former_limit = csv.field_size_limit(int(options['max_line_size']))
    try:
        with gzip.open(source, 'rt', encoding=options['encoding'], newline='') as handle:
            reader = csv.DictReader(handle, delimiter=options['delimiter'], quotechar=options['quote'], strict=True)
            if not {'subject_id', 'hadm_id', 'charttime', 'text'}.issubset(reader.fieldnames or []):
                raise StepError('原始出院小结缺少核查所需字段。')
            for note in reader:
                key = note['subject_id'], note['hadm_id']
                name = selected_sheets.get(key)
                if name is None or not note['text']:
                    continue
                present.add(name)
                note_rows[name] = article_rows(book[name], note_rows[name],
                                               f'出院小结 · note.discharge · {note["charttime"]}', note['text'])
    finally:
        csv.field_size_limit(former_limit)
    for name in note_rows.keys() - present:
        article_rows(book[name], note_rows[name], '出院小结', '源文件中未匹配到本次住院的出院小结。')
    return len(present)


def make_readme(book, ctx, role_map):
    sheet = book.active
    sheet.title = 'README'
    options = ctx.config['review_step1']
    stability = ctx.config['stability']
    grid = ctx.config['time_grid']
    rules = ctx.task['grid_rules']
    fallback = rules['rass_fallback']
    minimum = ctx.config['exposure']['jhhlm_oob_min']
    cmo = ctx.config['items']['code_status']
    reference_start = rules['gcs_reference_offset_hours'] + rules['gcs_reference_lookback_hours']
    required = ', '.join(field.upper() for field in stability['required_observed'] if field != 'rass')
    clamped = '、'.join(rules['evd_clamped_values'])
    removed = '、'.join(rules['evd_removed_values'])
    unclamped = '、'.join(rules['evd_open_values'])
    fio2_percent = '–'.join(map(str, rules['fio2_percent_range']))
    fio2_fraction = '–'.join(map(str, rules['fio2_fraction_range']))
    header(sheet, 1, ['第一步时间线核查'], [112])
    instructions = [
        '从 cases 页进入每例时间线。请在 review_form 按研究编号填写。',
        f'时间线起点为住院时间和 ICU 入科前 {options["window_hours_before_icu"]} 小时中的较晚者。'
        f'终点为 ICU 转出后 {options["window_hours_after_icu"]} 小时和 ICU 入科后 '
        f'{options["window_days_from_icu_intime"]} 天中的较早者。日期使用数据中的平移日期。',
        f'候选评估从入院后 {grid["t0_min_hours_after_admission"]} 小时开始，每 {grid["block_hours"]} 小时一个节点。'
        '每例页首仅列出仍在 ICU 且在时间线范围内的节点。',
        f'依次查看每个节点前 {grid["lookback_hours"]} 小时的 ICU 记录。生命体征参考该时段中位数。'
        f'必需观测包括 {required}。镇静程度按下列 RASS 或 GCS 睁眼规则评估。',
        f'MAP {stability["map_range"][0]}–{stability["map_range"][1]} mmHg，'
        f'HR {stability["hr_range"][0]}–{stability["hr_range"][1]} 次/分，SpO₂ ≥ {stability["spo2_min"]}%，'
        f'呼吸频率 ≤ {stability["rr_max"]} 次/分，FiO₂ ≤ {stability["fio2_max"]:.0%}，'
        f'PEEP ≤ {stability["peep_max"]} cmH₂O，ICP < {stability["icp_max"]} mmHg。',
        f'FiO₂ 记录为 {fio2_percent} 时按百分数除以 100，为 {fio2_fraction} 时直接用比例。'
        '其他数值视为无效。FiO₂ 缺少有效记录时按满足该项处理。',
        f'回看窗内有 RASS 记录时，取最近一次，{stability["rass_range"][0]} 至 {stability["rass_range"][1]} 分满足条件。'
        '无 RASS 时，若回看窗内有创机械通气在位或有持续镇静、镇痛输注，该节点无法判定。'
        '持续输注包括丙泊酚、右美托咪定、咪达唑仑、劳拉西泮、氯胺酮、芬太尼、氢吗啡酮和吗啡。',
        f'无 RASS 且回看窗内无上述支持时，取最近一次 GCS 睁眼分。≥{fallback["eye_min"]} 分满足，'
        f'<{fallback["eye_min"]} 分不满足，无睁眼记录时无法判定。',
        '神经功能变化独立判断。同一记录时点的 GCS 三项须齐全。'
        f'取该节点前 {reference_start} 至 {rules["gcs_reference_offset_hours"]} 小时中最近一条完整记录作为参考，'
        f'下降不能超过 {stability["gcs_max_drop_12h"]} 分。任一时点语言项为插管（No Response-ETT）时，'
        '两时点均用睁眼及运动两项之和比较。两时点语言项均可评估时用三项总分。'
        '缺少参考时无法判定。',
        f'在（该节点前 {stability["vasopressor_no_new_or_increase_hours"]} 小时，该节点] 内，持续输注均无新开始，'
        '且同药速率不高于回看起点。单次推注不计。去甲肾上腺素、肾上腺素、去氧肾上腺素和多巴胺'
        '按 mcg/kg/min 比较，必要时用体重换算。血管加压素按 units/min，血管紧张素 II 按 ng/kg/min 比较。'
        f'同药两段输注间隔 ≤ {rules["vasopressor_continuity_minutes"]} 分钟视为连续。'
        '回看起点正在输注但速率缺失时无法判定。表中速率保留源表单位，起止行对应记录边界。',
        '脑室引流与腰大池引流均纳入。起止均含在位，结束时间不详时取同一引流管的末次关联记录与 ICU 转出中的较早时间。'
        f'每根在位管都须有回看窗内的 {clamped}（夹闭）或 {removed}（已拔除）状态。{unclamped} 均不算夹闭。'
        f'状态有效期至下一条记录，最长 {rules["evd_status_fresh_hours"]} 小时。'
        '在位但有效状态不明时无法判定。',
        f'舒适治疗依据 Code Status 条目 {cmo["itemid"]} 的 {cmo["cmo_value"]} 记录。',
        f'只评估时间线和本次 ICU 时段重合范围内是否实际离床。JH-HLM ≥ {minimum} 为转至椅子、床旁便椅或更高级别。'
        '床边坐（3 级）和吊机转移（2c）不计作离床。Mobility Goal 记录护理目标，实际活动按 JH-HLM 条目评估。',
        'A 为已填好的研究编号。请保留该编号。',
        '第一个满足全部活动条件的节点为首次达标。B 选是，C 抄录页首该节点时刻。'
        '所有候选节点都不满足或无法判断时，B 选否，C 留空。',
        'D 填是否实际离床。D 选是时，E 填是否可确认首次离床时间。E 选是时填写 F，E 选否时 F 留空。'
        'D 选否或不确定时，E 选否，F 留空，G 选不确定。',
        'F 填时间线内第一条符合实际离床定义的 JH-HLM 记录的 charttime，精确到分钟。'
        '出院小结只用于判断 D 和 G–K。C 和 F 以时间线记录为依据。',
        'G 填首次离床是否为吊机或被动转移，H 填是否存在目标与实际混淆。'
        '若首次离床早于首次达标，请照实填写两个时间。',
        'I、J、K 分别填写能否识别卧床医嘱、神经功能恶化和治疗限制。L 填其他禁忌、缺失证据或需解释的信息。'
        '这些补充信息单独记录，按上面列出的活动条件填写首次达标时间。',
        '以下缺少已确认的结构化判断口径，未纳入首次达标判定。卧床医嘱，以及'
        + '、'.join(rules['other_conditions_omitted']) + '。',
        '填写完成后请保留原文件名，并通知运行评分脚本。此工作簿仅供研究者在本地核查。',
    ]
    for role, field in (('vasopressor', '升压药'), ('ventilation', '机械通气')):
        if not role_map[role]:
            instructions.append(f'本次生成未提供{field}的经核对条目映射。')
    for row, line in enumerate(instructions, 3):
        cell = cell_value(sheet, row, 1, line)
        cell.alignment = Alignment(wrap_text=True, vertical='center')
        display_width = sum(2 if unicodedata.east_asian_width(char) in ('F', 'W') else 1 for char in line)
        sheet.row_dimensions[row].height = 17 * (1 + math.ceil(display_width / 105))


def workbook_for(ctx, db, selected, role_map):
    book = Workbook(iso_dates=True)
    make_readme(book, ctx, role_map)
    cases = book.create_sheet('cases')
    review = book.create_sheet('review_form')
    header(cases, 1, ['研究编号', 'subject_id', 'hadm_id', 'stay_id', '卒中类型', '时间线'],
           [12, 14, 14, 14, 17, 14])
    header(review, 1, REVIEW_HEADERS, [12, 20, 24, 26, 20, 24, 24, 24, 20, 22, 25, 35], height=41)
    end_row = len(selected) + 1
    for values, columns in (('是,否', 'BEHIJK'), ('是,否,不确定', 'DG')):
        choice = DataValidation(type='list', formula1=f'"{values}"', allow_blank=True, showErrorMessage=True)
        choice.errorTitle = '请从下拉列表选择'
        choice.error = '该字段只接受下拉列表中的值。'
        review.add_data_validation(choice)
        for column in columns:
            choice.add(f'{column}2:{column}{end_row}')
    cases.freeze_panes = 'B2'
    cases.auto_filter.ref = f'A1:F{end_row}'
    review.freeze_panes = 'B2'
    review.protection.sheet = True
    note_rows = {}
    note_links = []
    for number, case in enumerate(selected, 1):
        row = number + 1
        name = f'case_{number:02d}'
        row_values(cases, row, (number, case['subject_id'], case['hadm_id'], case['stay_id'],
                                case['stroke_type'], name))
        link = cases.cell(row, 6)
        link.hyperlink = Hyperlink(ref=link.coordinate, location=f"'{name}'!A1", display=name)
        link.style = 'Hyperlink'
        row_values(review, row, (number, *([None] * 11)))
        for column in range(1, len(REVIEW_HEADERS) + 1):
            cell = review.cell(row, column)
            editable = 2 <= column <= 12
            cell.fill = INPUT_FILL if editable else REFERENCE_FILL
            cell.protection = Protection(locked=not editable)
        review.cell(row, 3).number_format = DATE_FORMAT_SECONDS
        review.cell(row, 6).number_format = DATE_FORMAT
        timeline = book.create_sheet(name)
        offset = ctx.config['time_grid']['t0_min_hours_after_admission']
        for line, (label, value) in enumerate((
            ('入院时间', case['admittime']), ('ICU 入科时间', case['intime']), ('ICU 转出时间', case['outtime']),
            (f'最早可入组时间（入院后 {offset} 小时）', case['admittime'] + timedelta(hours=offset)),
            ('卒中类型', case['stroke_type']),
        ), 1):
            row_values(timeline, line, [label, value])
        timeline_start, timeline_end = timeline_window(ctx, case)
        nodes = review_assessment_nodes(ctx.config, case['admittime'], case['intime'], case['outtime'],
                                        timeline_start, timeline_end)
        for line, (node_number, node_time) in enumerate(nodes, 6):
            row_values(timeline, line, [f'节点 {node_number}', node_time])
            if node_time.second or node_time.microsecond:
                timeline.cell(line, 2).number_format = DATE_FORMAT_SECONDS
        event_header = 7 + len(nodes)
        header(timeline, event_header, ['时间', '来源表', 'itemid', '事件', '记录值或状态', '数值', '单位或护理单元'],
               [34, 23, 23, 41, 52, 14, 32])
        rows = event_timeline(ctx, db, case, role_map)
        for line, event in enumerate(rows, event_header + 1):
            row_values(timeline, line, event)
        if rows:
            timeline.auto_filter.ref = f'A{event_header}:G{event_header + len(rows)}'
        timeline.freeze_panes = 'A6'
        note_rows[name] = event_header + len(rows) + 2
        note_links.append((case, name))
    note_count = write_discharge_notes(ctx, book, note_links, note_rows)
    return book, note_count


def action(ctx):
    target = ctx.review_file('workbook')
    key_target = ctx.derived('review_key_v3')
    if target.exists() or key_target.exists():
        raise StepError('本地核查表或编号键已存在。已保留现有文件。')
    with closing(ctx.connect()) as db:
        for name in ('cohort', 'exposure', 'chart_items', 'poe_code_status'):
            ctx.bind_parquet(db, name, ctx.derived(name))
        for name, module in (('transfers', 'hosp'), ('poe', 'hosp'), ('d_items', 'icu'),
                             ('inputevents', 'icu'), ('procedureevents', 'icu')):
            ctx.bind_parquet(db, name, ctx.parquet(module, name))
        role_map = read_item_map(ctx, db)
        selected = query_cases(ctx, db)
        random.Random(f'blinded-review-numbering:{ctx.config["review_step1"]["seed"]}').shuffle(selected)
        restrict_to_sample(ctx, db, selected, role_map)
        book, note_count = workbook_for(ctx, db, selected, role_map)
        publish_review_outputs(ctx, db, book, selected, target, key_target)
    ctx.details.append(f'核查例数 {ctx.mask(len(selected))}，有出院小结 {ctx.mask(note_count)} 例。'
                       f'盲态本地核查表 `{target.name}` 已生成。')


if __name__ == '__main__':
    raise SystemExit(run_step(Path(__file__).name, '2.4 本地核查表', action))

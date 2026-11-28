"""Create the blinded second-stage local review workbook and its separate key."""

import random
from contextlib import closing
from importlib import import_module
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import Workbook
from openpyxl.styles import Alignment, Protection
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.hyperlink import Hyperlink

from task03_common import StepError, run_step, sql_literal
from task03_note_text import REVIEW_HEADERS, raw_note_rows, sections_of


excel = import_module('02d_review_workbook')
FORM_HEADERS = REVIEW_HEADERS[:3] + REVIEW_HEADERS[6:]
KEY_VERSION = 2
KEY_SCHEMA = {
    'research_id': 'INTEGER PRIMARY KEY', 'subject_id': 'BIGINT NOT NULL', 'hadm_id': 'BIGINT NOT NULL',
    'stay_id': 'BIGINT NOT NULL', 'key_version': 'SMALLINT NOT NULL',
    'in_nihss_recorded_sample': 'BOOLEAN NOT NULL', 'in_nihss_missing_sample': 'BOOLEAN NOT NULL',
    'algorithm_nihss': 'SMALLINT', 'in_hospital_stroke_keyword': 'BOOLEAN NOT NULL',
}


def select_cases(ctx, db):
    import_module('03l_d18_population').review_candidate_view(ctx, db)
    ctx.bind_parquet(db, 'notes_for_review', ctx.derived('note_features'))
    rows = db.execute('''
        SELECT subject_id, hadm_id, stay_id, n.nihss, n.in_hospital_stroke_keyword
        FROM d22_review_candidates c JOIN notes_for_review n USING (subject_id, hadm_id, stay_id)
        WHERE n.era_role = 'primary' AND n.has_discharge_note
        ORDER BY subject_id, hadm_id, stay_id
    ''').fetchall()
    settings = ctx.task['review_step2']
    recorded_n, missing_n = settings['nihss_recorded_count'], settings['nihss_missing_count']
    if any(type(size) is not int or size <= 0 for size in (recorded_n, missing_n)):
        raise StepError('D22 的抽样数量配置无效。')
    if len({row[:3] for row in rows}) != len(rows) or len({row[0] for row in rows}) != len(rows):
        raise StepError('D22 出院小结的患者或住院键重复。')
    low, high = ctx.task['text']['nihss_range']
    if any(type(keyword) is not bool or (nihss is not None and not low <= nihss <= high)
           for _, _, _, nihss, keyword in rows):
        raise StepError('D22 候选的算法值或关键词标记无效。')
    recorded = [index for index, row in enumerate(rows) if row[3] is not None]
    missing = [index for index, row in enumerate(rows) if row[3] is None]
    if len(recorded) < recorded_n or len(missing) < missing_n:
        raise StepError('D22 的 NIHSS 已提取或未提取层不足，无法按既定样本量抽样。')
    rng = random.Random(settings['seed'])
    reviewed_recorded = set(rng.sample(recorded, recorded_n))
    reviewed_missing = set(rng.sample(missing, missing_n))
    positives = {index for index, row in enumerate(rows) if row[4]}
    picked = sorted(reviewed_recorded | reviewed_missing | positives)
    rng.shuffle(picked)
    return [(number, *rows[index][:3], KEY_VERSION, index in reviewed_recorded, index in reviewed_missing, *rows[index][3:])
            for number, index in enumerate(picked, 1)]


def add_readme(book, ctx):
    readme = book.active
    readme.title = 'README'
    excel.header(readme, 1, ['第二步出院小结核对'], [110])
    priority = '、'.join(ctx.task['text']['nihss_priority_terms'])
    low, high = ctx.task['text']['nihss_range']
    instructions = [
        '先从 cases 页按研究编号进入对应病例。每例页依次提供现病史、Social History、入院查体及出院小结全文。'
        '在 review_form 保留研究编号，逐行填写。',
        f'B 和 C 填 NIHSS 是否有记录及 {low}–{high} 的整数分值。B 选是须填 C，B 选否时 C 留空。'
        '只核对现病史与入院查体的 NIHSS 总分，排除单项、范围和估计值。',
        f'优先用现病史。同一段有多个不同的值时，优先选与 {priority} 同句的值。'
        '仍有多值时取该优先层的首值。现病史无值才查入院查体。外院分值按同一规则核对，明确未测的表述不记为分值。',
        'D 确认本次卒中是否在该次住院期间新发。病史或否定性提及不能确认在院内发病。'
        '现病史及病程开始时的住院后新发神经缺损、在病房发起卒中急救及术中术后新发卒中可作核对线索。'
        '仅术后转入或外院发病不能确认本次住院内新发。证据不足选不确定。',
        'E 用于说明疑难记录。完成后按原文件名保存。工作簿仅用于研究者本地核对。',
    ]
    for row, line in enumerate(instructions, 3):
        cell = excel.cell_value(readme, row, 1, line)
        cell.alignment = Alignment(vertical='center', wrap_text=True)
        readme.row_dimensions[row].height = 52


def make_workbook(ctx, selected):
    book = Workbook()
    add_readme(book, ctx)
    cases = book.create_sheet('cases')
    review = book.create_sheet('review_form')
    excel.header(cases, 1, ['研究编号', '病例页'], [14, 19])
    excel.header(review, 1, FORM_HEADERS, [13, 23, 14, 24, 38], height=38)
    end = len(selected) + 1
    low, high = ctx.task['text']['nihss_range']
    for column, labels in (('B', ('是', '否')), ('D', ('是', '否', '不确定'))):
        rule = DataValidation(type='list', formula1='"' + ','.join(labels) + '"', allow_blank=True, showErrorMessage=True)
        rule.error = '请从列表中选择一个已定义的类别。'
        review.add_data_validation(rule)
        rule.add(f'{column}2:{column}{end}')
    scores = DataValidation(type='whole', operator='between', formula1=low, formula2=high, allow_blank=True,
                            showErrorMessage=True)
    scores.error = '请输入范围内的 NIHSS 整数分值。'
    review.add_data_validation(scores)
    scores.add(f'C2:C{end}')
    review.protection.sheet = True
    review.freeze_panes = 'B2'
    sheets = {}
    for number, subject_id, hadm_id, *_ in selected:
        name = f'case_{number:03d}'
        excel.row_values(cases, number + 1, [number, name])
        link = cases.cell(number + 1, 2)
        link.hyperlink = Hyperlink(ref=link.coordinate, location=f"'{name}'!A1", display=name)
        link.style = 'Hyperlink'
        excel.row_values(review, number + 1, [number, *([None] * 4)])
        for column in range(1, len(FORM_HEADERS) + 1):
            cell = review.cell(number + 1, column)
            cell.protection = Protection(locked=column == 1)
            cell.fill = excel.REFERENCE_FILL if column == 1 else excel.INPUT_FILL
        sheet = book.create_sheet(name)
        excel.header(sheet, 1, [f'研究编号 {number}'], [24, 24, 24, 24, 24, 24, 24])
        sheets[str(subject_id), str(hadm_id)] = sheet
    seen = set()
    for key, note in raw_note_rows(ctx, 'discharge', sheets):
        if key in seen:
            raise StepError('核查样本有多份有效出院小结，无法与提取规则一致。')
        seen.add(key)
        sheet = sheets[key]
        sections = sections_of(note['text'])
        row = 3
        for name, field in (('现病史', 'hpi'), ('Social History', 'social_history'), ('入院查体', 'admission_exam')):
            row = excel.article_rows(sheet, row, name, sections.get(field, '当前分段规则未找到该标题。'))
        excel.article_rows(sheet, row, '出院小结全文', note['text'])
    if len(seen) != len(selected):
        raise StepError('少数样本无法在原始出院小结中重现，停止发布核查表。')
    return book


def previous_version_paths(ctx, workbook, key_v2):
    key_v1 = ctx.derived('review_key')
    retired_workbook = ctx.review_file('retired_workbook_v1')
    retired_key = ctx.derived('retired_review_key_v1')
    paths = (workbook, key_v1, key_v2, retired_workbook, retired_key)
    if len(set(paths)) != len(paths) or any(path.exists() and not path.is_file() for path in paths):
        raise StepError('核查表与对照键的版本路径冲突。')
    if (retired_workbook != workbook.with_name('_作废_v1_' + workbook.name)
            or retired_key != key_v1.with_name('_作废_v1_' + key_v1.name)):
        raise StepError('D22 归档路径须位于原目录并保留加前缀的原文件名。')
    if key_v2.exists():
        raise StepError('第二步新版对照键已存在。保留现有核查文件。')
    if workbook.is_file() and key_v1.is_file() and not retired_workbook.exists() and not retired_key.exists():
        return ((workbook, retired_workbook), (key_v1, retired_key))
    if not workbook.exists() and not key_v1.exists() and retired_workbook.is_file() and retired_key.is_file():
        return ()
    raise StepError('旧版核查表及对照键的文件状态不完整或归档目标已存在。')


def publish(ctx, db, book, selected, workbook_target, key_target, retirement):
    wb_stage = excel.new_staging_path(workbook_target)
    key_stage = None
    key_installed = published = False
    moved = []
    try:
        key_stage = excel.new_staging_path(key_target)
        with ZipFile(wb_stage, 'w', compression=ZIP_DEFLATED, allowZip64=True) as archive:
            excel.InMemorySheetWriter(book, archive).write_data()
        schema = ', '.join(f'{field} {dtype}' for field, dtype in KEY_SCHEMA.items())
        db.execute(f'CREATE TEMP TABLE note_review_key_output ({schema})')
        values = ', '.join('?' for _ in KEY_SCHEMA)
        db.executemany(f'INSERT INTO note_review_key_output VALUES ({values})', selected)
        compression = ctx.config['task_01']['conversion']['compression']
        copied = db.execute(f'''COPY (SELECT * FROM note_review_key_output ORDER BY research_id)
            TO {sql_literal(key_stage)} (FORMAT PARQUET, COMPRESSION {sql_literal(compression)})''').fetchone()[0]
        if copied != len(selected):
            raise StepError('本地第二步编号键校验失败。')
        for original, archived in retirement:
            if archived.exists():
                raise FileExistsError
            original.rename(archived)
            moved.append((original, archived))
        excel.install_output(key_stage, key_target)
        key_installed = True
        excel.install_output(wb_stage, workbook_target)
        published = True
    except FileExistsError:
        raise StepError('第二步核查表或对应的编号键已存在。') from None
    finally:
        wb_stage.unlink(missing_ok=True)
        if key_stage is not None:
            key_stage.unlink(missing_ok=True)
        if key_installed and not published:
            key_target.unlink(missing_ok=True)
        if not published:
            for original, archived in reversed(moved):
                if original.exists():
                    raise StepError('归档回退遇到已有文件。保留其原状，需核对本地版本路径。')
                archived.rename(original)


def action(ctx):
    workbook = ctx.review_file('workbook')
    key = ctx.derived('review_key_v2')
    retirement = previous_version_paths(ctx, workbook, key)
    with closing(ctx.connect()) as db:
        selected = select_cases(ctx, db)
        book = make_workbook(ctx, selected)
        publish(ctx, db, book, selected, workbook, key, retirement)
    recorded = sum(row[7] is not None for row in selected)
    ctx.details.extend([
        f'D22 盲态核查表包含 {ctx.mask(len(selected))} 例。新版核查表和独立编号键已在本地生成。',
        f'去重后算法提取到 NIHSS {ctx.mask(recorded)} 例，未提取到 {ctx.mask(len(selected) - recorded)} 例。',
        '抽样范围为通过 D7、D18 的主分析年代有出院小结者。'
        '在 D3 关键词暂排前抽样，以保留全部符合其余条件的关键词阳性住院。',
        '旧版工作簿和编号键通过文件系统改名保留。',
    ])


if __name__ == '__main__':
    raise SystemExit(run_step(Path(__file__).name, '3.4 第二步盲态核查表', action))

"""Build the TASK_01 inventory from local Parquet using aggregate queries."""

import re
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from task01_common import StepError, run_step


EVENT_TABLES = {'chartevents', 'inputevents', 'outputevents', 'procedureevents', 'datetimeevents'}
MISSING = '(缺失)'
SUPPRESSED = '已抑制'


class Inventory:
    def __init__(self, ctx, conn):
        self.ctx = ctx
        self.db = conn
        self.config = ctx.task['inventory']
        self.privacy = ctx.config['privacy']
        self.minimum = self.privacy['min_cell']
        self.character_limit = self.privacy['max_value_chars']
        self.directory = ctx.paths['out_aggregate'] / self.config['directory']

    def prepare(self):
        conversion = self.ctx.task['conversion']
        for module, spec in conversion['modules'].items():
            for table in spec['tables']:
                path = self.ctx.paths['parquet'] / module / (table + conversion['parquet_suffix'])
                if not path.is_file():
                    raise StepError(f'核实所需 Parquet 缺失：{module}/{table}。')
                escaped = str(path).replace("'", "''")
                escaped_table = table.replace('"', '""')
                self.db.execute(f'''CREATE VIEW "{escaped_table}" AS SELECT * FROM read_parquet('{escaped}')''')
        self.db.execute(f'''
            CREATE VIEW patient_era AS
            SELECT subject_id, coalesce(anchor_year_group, '{MISSING}') AS era FROM patients
        ''')

    def fetch(self, query, params=None):
        return self.db.execute(query, params or []).fetchall()

    def save(self, name, columns, rows):
        self.ctx.write_csv(self.directory / self.config['files'][name], columns, rows)

    def shorten(self, value):
        return (MISSING if value is None else str(value))[:self.character_limit]

    def dictionary(self, rows, group_cols=0):
        """Only emit frequent dictionary values, pooling the other values per group."""
        merged = defaultdict(int)
        rare = defaultdict(int)
        for row in rows:
            group = tuple(row[:group_cols])
            labels = tuple(self.shorten(value) for value in row[group_cols:-1])
            count = row[-1]
            if count < self.minimum:
                rare[group, len(labels)] += count
            else:
                merged[group + labels] += count
        for (group, width), count in rare.items():
            label = f'其他(<{self.minimum})'
            merged[group + (label,) * width] += count
        return [key + (self.ctx.mask(count),) for key, count in sorted(merged.items())]

    def coverage(self, numerator, denominator):
        if numerator < self.minimum or denominator < self.minimum:
            return self.ctx.mask(numerator), self.ctx.mask(denominator), SUPPRESSED
        if denominator - numerator < self.minimum:
            return SUPPRESSED, self.ctx.mask(denominator), SUPPRESSED
        return self.ctx.mask(numerator), self.ctx.mask(denominator), f'{numerator / denominator:.4%}'

    def items(self):
        keywords = '|'.join(re.escape(keyword) for keyword in self.config['item_keywords'])
        exposure = self.ctx.config['exposure']
        jh_items = exposure['jhhlm_itemids']
        specified_items = [*jh_items, exposure['activity_itemid'], exposure['mobility_goal_itemid'],
                           *exposure['assist_device_itemids']]
        selection = self.fetch('''
            WITH dictionary AS (
                SELECT itemid, label, category, param_type, linksto, concat_ws(' ', label, category) AS names
                FROM d_items
            )
            SELECT itemid, label, category, param_type, linksto,
                regexp_matches(names, ?, 'i') AS keyword_hit,
                regexp_matches(names, ?, 'i') AS code_status,
                regexp_matches(names, ?, 'i') AS evd,
                regexp_matches(names, ?, 'i') AS free_text_label
            FROM dictionary
            WHERE keyword_hit OR itemid IN (SELECT unnest(?))
            ORDER BY itemid
        ''', [keywords, self.config['code_status_pattern'], self.config['evd_pattern'],
              self.config['chart_free_text_item_pattern'], specified_items])
        item_labels = {row[0]: self.shorten(row[1]) for row in selection}
        if not set(specified_items).issubset(item_labels):
            raise StepError('预定离床核查条目有缺失，请先核对本地 d_items 与配置。')

        counts = {}
        dictionaries = []
        denominators = dict(self.fetch('''
            SELECT era, count(*) FROM icustays JOIN patient_era USING (subject_id) GROUP BY era
        '''))
        coverage_ids = [row[0] for row in selection if row[0] in specified_items or row[6] or row[7]]
        value_items = set()
        sources = {row[4] for row in selection}
        if not sources.issubset(EVENT_TABLES):
            raise StepError('d_items 检索结果包含未配置的事件来源，请核对 Parquet 范围。')
        for source in sorted(sources):
            ids = [row[0] for row in selection if row[4] == source]
            item_filter = ', '.join('?' for _ in ids)
            self.ctx.log_progress(f'汇总 {source} 的候选条目记录和覆盖。')
            for itemid, era, total, patients, stays in self.fetch(f'''
                SELECT e.itemid, coalesce(p.era, ?), count(*), count(DISTINCT e.subject_id),
                    count(DISTINCT i.stay_id)
                FROM {source} e
                LEFT JOIN patient_era p ON e.subject_id = p.subject_id
                LEFT JOIN icustays i ON e.stay_id = i.stay_id AND e.subject_id = i.subject_id
                WHERE e.itemid IN ({item_filter})
                GROUP BY 1, 2
            ''', [MISSING, *ids]):
                counts[itemid, era] = (total, patients, stays)

            # Chart `value` is scoped to the explicitly named exposure, Code Status and EVD items.
            # Non-chart event tables may contain timestamp-valued `value` fields.
            safe_ids = [row[0] for row in selection if row[4] == source and row[0] in coverage_ids
                        and not row[8] and (source == 'chartevents' or
                                            source in {'outputevents', 'procedureevents'})]
            if not safe_ids:
                continue
            value_items.update(safe_ids)
            value_expression = 'e.value' if source == 'chartevents' else 'try_cast(e.value AS DOUBLE)'
            safe_filter = ', '.join('?' for _ in safe_ids)
            dictionaries.extend(self.fetch(f'''
                SELECT e.itemid, left(cast({value_expression} AS VARCHAR), ?) AS short_value, count(*)
                FROM {source} e WHERE e.itemid IN ({safe_filter})
                GROUP BY e.itemid, short_value
            ''', [self.character_limit, *safe_ids]))
        eras = sorted(set(denominators) | {era for _, era in counts})
        totals = defaultdict(int)
        for (itemid, _), (total, _, _) in counts.items():
            totals[itemid] += total
        self.save('items', ['itemid', 'label', 'category', 'param_type', 'linksto', 'records',
                           *(f'patients_{era}' for era in eras)],
                  [(itemid, self.shorten(label), self.shorten(category), self.shorten(param_type), source,
                    self.ctx.mask(totals[itemid]),
                    *(self.ctx.mask(counts.get((itemid, era), (0, 0, 0))[1]) for era in eras))
                   for itemid, label, category, param_type, source, hit, *_ in selection if hit])
        safe_values = self.dictionary(dictionaries, group_cols=1)
        self.save('values', ['itemid', 'value', 'records'], safe_values)
        self.save('item_coverage',
                  ['itemid', 'label', 'anchor_year_group', 'icu_stays_with_item', 'all_icu_stays', 'coverage'],
                  [(itemid, item_labels[itemid], era,
                    *self.coverage(counts.get((itemid, era), (0, 0, 0))[2], total))
                   for itemid in coverage_ids for era, total in sorted(denominators.items())])

        self.ctx.details.append(f'- a. d_items 匹配条目数为 {self.ctx.mask(sum(row[5] for row in selection))}。'
                                '按 linksto 对应的事件表统计记录和分年代患者数。')
        ampac = [row[0] for row in selection if 'am-pac' in f'{row[1]} {row[2]}'.casefold()]
        if ampac:
            rows = '、'.join(f'{itemid}「{item_labels[itemid]}」记录数 {self.ctx.mask(totals[itemid])}'
                            for itemid in ampac)
            self.ctx.details.append(f'  - 本地 AM-PAC 目录匹配为 {rows}。')
        else:
            self.ctx.details.append('  - 本地目录的关键词检索未匹配 AM-PAC 标签或分类。')
        labels = '、'.join(f'{itemid}「{item_labels[itemid]}」' for itemid in jh_items)
        self.ctx.details.append(f'- b. 本地 JH-HLM 条目标签为 {labels}。'
                                '取值词典限任务指定条目及 Code Status、EVD 条目中可读取的结构化 value。')
        if len(jh_items) == 2:
            frequent = [{value for item, value, _ in safe_values
                         if item == itemid and value not in (MISSING, f'其他(<{self.minimum})')}
                        for itemid in jh_items]
            common_eras = [era for era in sorted(denominators) if all(
                counts.get((itemid, era), (0, 0, 0))[2] >= self.minimum for itemid in jh_items)]
            vocabulary = '存在取值重叠' if frequent[0] & frequent[1] else '未见取值重叠'
            shared = '、'.join(common_eras) if common_eras else '未见达到展示阈值的共同年代'
            self.ctx.details.append(f'  - 可展示条目取值{vocabulary}。两个条目共同覆盖的年代为 {shared}。')
            if len({str(row[1]).strip().casefold() for row in selection if row[0] in jh_items}) == 1:
                self.ctx.details.append('  - 两个 JH-HLM 条目标签相同。现有汇总无法区分目标与实际活动，'
                                        '请研究者确认条目定义。')
        lift_keyword = next((keyword for keyword in self.config['item_keywords'] if keyword.casefold() == 'lift'), None)
        if lift_keyword:
            lift_hits = [f'{itemid}「{value}」' for itemid, value, _ in safe_values
                         if itemid in exposure['assist_device_itemids'] and lift_keyword.casefold() in value.casefold()]
            if lift_hits:
                self.ctx.details.append('  - 辅助设备的可展示吊机相关候选为 ' + '、'.join(lift_hits)
                                        + '。请研究者确认哪些取值表示吊机转椅。')
            else:
                self.ctx.details.append('  - 已配置辅助设备条目中未见达到展示阈值的 Lift 候选取值。')
        status_exclusions = [str(row[0]) for row in selection if row[6] and row[8]]
        if status_exclusions:
            self.ctx.details.append('  - Code Status 的 ' + '、'.join(status_exclusions)
                                    + ' 的标签或分类命中叙述性内容排除规则。已纳入覆盖统计，具体取值留待确认。')
        evd_sources = sorted({row[4] for row in selection if row[7]})
        evd_value_sources = sorted({row[4] for row in selection if row[7] and row[0] in value_items})
        if evd_sources:
            source_details = '、'.join(evd_sources)
            value_details = ('可读取结构化 value 的来源为 ' + '、'.join(evd_value_sources) + '。'
                             if evd_value_sources else '这些条目用于统计覆盖。')
            self.ctx.details.append(f'  - EVD 目录匹配来源为 {source_details}。{value_details}'
                                    '请确认能否据此区分在位、开放、夹闭。')
        if 'chartevents' not in evd_sources:
            self.ctx.details.append('  - 当前 EVD 专项模式在 chartevents 的 d_items 标签或分类中无匹配。'
                                    '请核对清单 a 中的引流候选及状态映射。')
        if set(coverage_ids) - value_items:
            self.ctx.details.append('  - 部分条目仅统计覆盖，未读取事件时间戳型 value、自由文本或未定义的 value。')

    def units(self):
        rows = []
        for field in ('first_careunit', 'last_careunit'):
            rows.extend((field, *row) for row in self.dictionary(self.fetch(f'''
                SELECT left({field}, ?) AS unit, count(*) FROM icustays GROUP BY unit
            ''', [self.character_limit])))
        self.save('units', ['field', 'careunit', 'icu_stays'], rows)

        block_hours = self.ctx.config['time_grid']['block_hours']
        neuro_keyword = self.config['neuro_keyword']
        vitals = self.config['vital_labels']
        vital_count = self.fetch('''
            SELECT count(*) FROM d_items WHERE linksto = 'chartevents' AND lower(label) IN (SELECT lower(unnest(?)))
        ''', [vitals])[0][0]
        if not vital_count:
            raise StepError('本地 d_items 无法匹配 Neuro 记录密度所用的生命体征标签。')

        # Keep complete in-unit intervals and include intervals with no charting.
        block_seconds = block_hours * 3600
        density = self.fetch('''
            WITH unit_intervals AS (
                SELECT DISTINCT i.stay_id, t.careunit,
                    greatest(i.intime, t.intime) AS starts, least(i.outtime, t.outtime) AS ends
                FROM transfers t JOIN icustays i USING (subject_id, hadm_id)
                WHERE contains(lower(t.careunit), lower(?))
                    AND i.intime IS NOT NULL AND i.outtime IS NOT NULL
                    AND t.intime IS NOT NULL AND t.outtime IS NOT NULL
                    AND t.intime < i.outtime AND i.intime < t.outtime
            ), interval_lengths AS (
                SELECT *, cast(floor(epoch(ends - starts) / ?) AS BIGINT) AS blocks
                FROM unit_intervals
            ), valid_vitals AS (
                SELECT itemid FROM d_items WHERE linksto = 'chartevents'
                    AND lower(label) IN (SELECT lower(unnest(?)))
            ), records AS (
                SELECT i.stay_id, i.careunit, i.starts,
                    cast(floor(epoch(e.charttime - i.starts) / ?) AS BIGINT) AS block,
                    count(*) AS observations
                FROM interval_lengths i JOIN chartevents e USING (stay_id) JOIN valid_vitals v USING (itemid)
                WHERE e.charttime >= i.starts AND e.charttime < i.ends AND i.blocks > 0
                GROUP BY i.stay_id, i.careunit, i.starts, block
            ), by_unit AS (
                SELECT i.careunit, count(DISTINCT i.stay_id) AS stays,
                    count(b.block) AS complete_blocks,
                    median(CASE WHEN b.block IS NOT NULL THEN coalesce(r.observations, 0) END) AS median_records
                FROM interval_lengths i
                LEFT JOIN LATERAL range(i.blocks) b(block) ON true
                LEFT JOIN records r ON r.stay_id = i.stay_id AND r.careunit = i.careunit
                    AND r.starts = i.starts AND r.block = b.block
                GROUP BY i.careunit
            ), named_neuro_units AS (
                SELECT first_careunit AS careunit FROM icustays WHERE contains(lower(first_careunit), lower(?))
                UNION
                SELECT last_careunit FROM icustays WHERE contains(lower(last_careunit), lower(?))
                UNION
                SELECT careunit FROM by_unit
            )
            SELECT u.careunit, coalesce(d.stays, 0), coalesce(d.complete_blocks, 0), d.median_records
            FROM named_neuro_units u LEFT JOIN by_unit d USING (careunit) ORDER BY u.careunit
        ''', [neuro_keyword, block_seconds, vitals, block_seconds, neuro_keyword, neuro_keyword])
        visible = [(self.shorten(unit), self.ctx.mask(stays), self.ctx.mask(blocks),
                    median if stays >= self.minimum and blocks >= self.minimum else SUPPRESSED)
                   for unit, stays, blocks, median in density if stays >= self.minimum]
        if any(stays < self.minimum for _, stays, _, _ in density):
            count = f'<{self.minimum}'
            visible.append((f'其他({count})', count, SUPPRESSED, SUPPRESSED))
        self.save('neuro_density', ['careunit', 'icu_stays_linked_to_unit', 'complete_blocks',
                                  'median_vital_records_per_block'], visible)
        details = '、'.join(f'{unit} 中位数 {median}' for unit, _, _, median in visible
                           if median != SUPPRESSED)
        self.ctx.details.append(f'- c. Neuro 单元按转区时段与 ICU 住院重叠的完整 {block_hours} 小时窗统计，'
                                '包括零记录窗。' + (f'可展示结果为 {details}。' if details else '无可展示的中位数。')
                                + '方案未设定记录密度充分性的阈值，请研究者确认。')

    def admission_coverage(self, table):
        return self.fetch(f'''
            WITH documented AS (SELECT DISTINCT subject_id, hadm_id FROM {table} WHERE hadm_id IS NOT NULL)
            SELECT p.era, count(d.hadm_id), count(*)
            FROM admissions a JOIN patient_era p USING (subject_id)
            LEFT JOIN documented d USING (subject_id, hadm_id) GROUP BY p.era ORDER BY p.era
        ''')

    def cover_notes(self):
        focus = re.sub(r'\s', '', self.config['note_focus_era']).replace('–', '-')
        rows = []
        focus_details = []
        for table in ('discharge', 'radiology'):
            for era, count, total in self.admission_coverage(table):
                triple = self.coverage(count, total)
                rows.append((table, era, *triple))
                if re.sub(r'\s', '', era).replace('–', '-') == focus:
                    focus_details.append(f'{table} 覆盖 {triple[2]}' if count >= self.minimum
                                         else f'{table} 覆盖住院数 {triple[0]}')
        self.save('note_coverage', ['note_table', 'anchor_year_group', 'admissions_with_record',
                                    'admissions', 'coverage'], rows)
        findings = '、'.join(focus_details) if focus_details else '汇总中未列出该年代'
        self.ctx.details.append(f'- d. {self.config["note_focus_era"]} 的住院级 Note 覆盖为 {findings}。'
                                '匹配仅使用住院键。')

    def locations(self):
        rows = []
        for field in ('discharge_location', 'admission_location'):
            rows.extend((field, *row) for row in self.dictionary(self.fetch(f'''
                SELECT left({field}, ?) AS location, count(*) FROM admissions GROUP BY location
            ''', [self.character_limit])))
        self.save('locations', ['field', 'location', 'admissions'], rows)
        self.ctx.details.append('- e. 展示达到阈值的入院来源与出院去向，低频取值合并。请确认护理院转入对应的来源值。')

    def poe(self):
        orders = self.dictionary(self.fetch('''
            SELECT left(order_type, ?) AS type, left(order_subtype, ?) AS subtype, count(*)
            FROM poe GROUP BY type, subtype
        ''', [self.character_limit, self.character_limit]))
        self.save('poe_orders', ['order_type', 'order_subtype', 'orders'], orders)
        activity = self.config['poe_activity_keyword']
        fields = self.dictionary(self.fetch('''
            WITH activity_orders AS (
                SELECT DISTINCT poe_id, subject_id, poe_seq FROM poe WHERE contains(lower(order_subtype), lower(?))
            )
            SELECT left(d.field_name, ?) AS field_name, count(*)
            FROM poe_detail d JOIN activity_orders USING (poe_id, subject_id, poe_seq) GROUP BY 1
        ''', [activity, self.character_limit]))
        self.save('poe_activity', ['field_name', 'detail_records'], fields)
        consults = self.dictionary(self.fetch('''
            SELECT left(order_subtype, ?) AS subtype, count(*) FROM poe
            WHERE lower(order_type) = lower(?) GROUP BY subtype
        ''', [self.character_limit, self.config['poe_consult_order_type']]))
        self.save('poe_consults', ['order_subtype', 'orders'], consults)
        bedrest = re.compile(self.config['poe_bedrest_pattern'], re.I)
        subtype_matches = {subtype for _, subtype, _ in orders if bedrest.search(subtype)}
        pt_ot = re.compile(self.config['pt_ot_pattern'], re.I)
        consult_types = [subtype for subtype, _ in consults if pt_ot.search(subtype)]
        activity_status = ('结构化医嘱子类型中发现卧床候选值 ' + '、'.join(sorted(subtype_matches))
                           if subtype_matches else '可展示的结构化医嘱子类型尚不足以确认卧床医嘱')
        consult_status = ('PT/OT 会诊候选值为 ' + '、'.join(consult_types)
                          if consult_types else '可展示的会诊子类型中未识别出 PT/OT 候选值')
        self.ctx.details.append(f'- f. {activity_status}。Activity 明细仅统计结构化字段名。'
                                '需取得确认属于封闭词汇的字段映射，才能核查具体字段值。'
                                f'{consult_status}。')

    def emar_coverage(self):
        rows = [(era, *self.coverage(count, total))
                for era, count, total in self.admission_coverage('emar')]
        self.save('emar_coverage', ['anchor_year_group', 'admissions_with_emar', 'admissions', 'coverage'], rows)
        visible = '、'.join(f'{era} {coverage}' for era, _, _, coverage in rows if coverage != SUPPRESSED)
        self.ctx.details.append('- g. eMAR 以可链接到住院键的记录统计覆盖率。'
                                + (f'可展示年代及覆盖率为 {visible}。' if visible else '无可展示的年代覆盖率。'))

    def strokes(self):
        cohort = self.ctx.config['cohort']
        pairs = [('缺血性卒中', 'icd_ischemic'), ('脑出血', 'icd_ich'), ('SAH', 'icd_sah_exclude')]
        prefixes = [(label, version, prefix) for label, key in pairs for version in (9, 10)
                    for prefix in cohort[key][f'icd{version}_prefix']]
        window = cohort['icu_within_hours_of_admission']
        data = self.fetch('''
            WITH prefix_rules AS (
                SELECT unnest(?) AS diagnosis, unnest(?) AS version, unnest(?) AS prefix
            ), candidates AS (
                SELECT DISTINCT d.subject_id, d.hadm_id, r.diagnosis
                FROM diagnoses_icd d JOIN prefix_rules r ON d.icd_version = r.version
                WHERE d.seq_num = ? AND starts_with(d.icd_code, r.prefix)
            ), first_icu AS (
                SELECT subject_id, hadm_id, min(intime) AS first_intime
                FROM icustays GROUP BY subject_id, hadm_id
            ), flags AS (
                SELECT c.diagnosis, p.era, i.hadm_id IS NOT NULL AS any_icu,
                    coalesce(i.first_intime BETWEEN a.admittime AND a.admittime + ? * INTERVAL '1 hour', false)
                        AS within_window
                FROM candidates c JOIN admissions a USING (subject_id, hadm_id)
                JOIN patient_era p USING (subject_id) LEFT JOIN first_icu i USING (subject_id, hadm_id)
            )
            SELECT diagnosis, coalesce(era, '全部年代') AS era, count(*) AS total,
                count(*) FILTER (WHERE NOT any_icu) AS no_icu,
                count(*) FILTER (WHERE any_icu) AS any_icu,
                count(*) FILTER (WHERE within_window) AS within_window,
                count(*) FILTER (WHERE any_icu AND NOT within_window) AS other_icu
            FROM flags GROUP BY GROUPING SETS ((diagnosis), (diagnosis, era)) ORDER BY diagnosis, era
        ''', [[row[0] for row in prefixes], [row[1] for row in prefixes], [row[2] for row in prefixes],
              cohort['principal_dx_seq_num'], window])
        report = []
        for diagnosis, era, total, no_icu, any_icu, within, other_icu in data:
            if total != no_icu + any_icu or any_icu != within + other_icu:
                raise StepError('卒中候选计数中的 ICU 分层加总校验失败。')
            safe_total = self.ctx.mask(total)
            safe_icu = self.ctx.mask(any_icu)
            if (no_icu < self.minimum) != (any_icu < self.minimum):
                safe_total = SUPPRESSED
            if (within < self.minimum) != (other_icu < self.minimum):
                if safe_total != SUPPRESSED and no_icu >= self.minimum:
                    safe_total = SUPPRESSED
                safe_icu = SUPPRESSED
            report.append([diagnosis, era, safe_total, self.ctx.mask(no_icu), safe_icu,
                           self.ctx.mask(within), self.ctx.mask(other_icu)])
        for diagnosis, _ in pairs:
            by_era = [row for row in report if row[0] == diagnosis and row[1] != '全部年代']
            overall = [row for row in report if row[0] == diagnosis and row[1] == '全部年代']
            if overall:
                for column in range(2, len(overall[0])):
                    if any(row[column] in (SUPPRESSED, f'<{self.minimum}') for row in by_era):
                        if overall[0][column] != f'<{self.minimum}':
                            overall[0][column] = SUPPRESSED

        self.save('stroke', ['diagnosis', 'anchor_year_group', 'admissions', 'without_icu', 'with_icu',
                             f'first_icu_within_{window}h', 'with_icu_outside_window_or_missing_time'], report)
        totals = '、'.join(f'{row[0]} {row[2]}' for row in report if row[1] == '全部年代')
        self.ctx.details.append(f'- h. 使用配置中的主诊断 ICD 前缀做住院粗计数。首次入 ICU 必须发生在入院后 '
                                f'{window} 小时内才计入相应分层。' + (f'总览为 {totals}。' if totals else ''))


def inventory(ctx):
    with closing(ctx.connect()) as conn:
        job = Inventory(ctx, conn)
        job.prepare()
        for description, action in (
            ('a–b. 条目检索、结构化取值和 ICU 覆盖', job.items),
            ('c. ICU 单元与 Neuro 单元生命体征密度', job.units),
            ('d. Note 元数据覆盖', job.cover_notes),
            ('e. 入院来源和出院去向', job.locations),
            ('f. 结构化医嘱', job.poe),
            ('g. eMAR 覆盖', job.emar_coverage),
            ('h. 卒中候选住院粗计数', job.strokes),
        ):
            ctx.log_progress(f'开始汇总{description}。')
            action()
            ctx.log_progress(f'已生成{description}汇总。')
    return []


if __name__ == '__main__':
    raise SystemExit(run_step(Path(__file__).name, '1.4 汇总核实', inventory))

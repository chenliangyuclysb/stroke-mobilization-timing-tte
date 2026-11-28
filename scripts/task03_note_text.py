"""Local, rule-based TASK_03 text extraction and review vocabulary."""

import csv
import gzip
import re


UNRECORDED = 'undocumented'
WALKING = {'independent': '独立行走', 'assistance_device': '需手杖或助行器',
           'wheelchair_bedbound': '轮椅或卧床', UNRECORDED: '未记录'}
ADL = {'independent': '独立', 'partial_assistance': '需部分帮助',
       'dependent': '依赖', UNRECORDED: '未记录'}
RESIDENCE = {'alone': '独居', 'with_others': '与家人或他人同住（含 assisted living）',
             'nursing_facility': '护理机构', UNRECORDED: '未记录'}
REVIEW_HEADERS = ('研究编号', 'NIHSS 是否有记录', 'NIHSS 分值', '病前步行', '病前日常生活',
                  '居住', '是否院内发病', '备注')

SECTION_ALIASES = {
    'chief_complaint': r'chief complaints?|chief concerns?|cc',
    'hpi': r'history of present illness|history of the present illness|present illness|hpi',
    'past_medical_history': r'past medical history|medical history|pmh',
    'social_history': r'social history|social hx',
    'admission_exam': r'(?:(?:admission|initial|admit)\s+)?physical exam(?:ination)?'
                      r'(?:\s+(?:on|at)\s+admission|\s*\(admission\))?'
                      r'|(?:admission|initial|admit) exam(?:ination)?|exam(?:ination)? on admission',
    'discharge_exam': r'(?:discharge|at discharge)\s+(?:physical\s+)?exam(?:ination)?'
                      r'|(?:physical\s+)?exam(?:ination)?\s+(?:on|at)\s+discharge'
                      r'|(?:physical\s+)?exam(?:ination)?\s*\(discharge\)',
    'hospital_course': r'brief hospital course|hospital course|course in hospital',
    'other': r'admission date|discharge date|date of admission|date of discharge|attending|service'
             r'|allergies|family history|review of systems|pertinent results|laboratory results'
             r'|imaging|hospital events|discharge diagnos[ei]s|discharge medications|admission medications'
             r'|medications on admission|discharge disposition|discharge condition|discharge instructions'
             r'|follow[ -]?up(?: instructions| appointments)?|procedures|major surgical or invasive procedure',
}
SECTION_KEYS = ('chief_complaint', 'hpi', 'past_medical_history', 'social_history', 'admission_exam', 'hospital_course')
HEADINGS = re.compile(
    r'^[ \t]*(?:#{1,3}[ \t]+)?(?:'
    + '|'.join(f'(?P<{name}>{aliases})' for name, aliases in SECTION_ALIASES.items())
    + r')[ \t]*(?::[ \t]*|(?=\r?$))', re.I | re.M,
)

NIHSS = re.compile(
    r'\b(?P<label>NIH\s*SS|NIH\s+stroke\s+scale)\b'
    r'(?P<connector>(?:[ \t]*(?:[:=(]|\b(?:of|was|is|total|score|equals?)\b)){0,6})'
    r'[ \t]*(?P<score>\d{1,2})(?!\w|[ \t]*\.\d|[ \t]*(?:[-–—]|\bto\b)\s*\d)',
    re.I,
)
NEGATION = re.compile(r'\b(?:no|not|den\w+|without|never|negative for|absence of|ruled out)\b', re.I)
NEG_AFTER = re.compile(r'^\s*(?:was\s+|is\s+|were\s+)?(?:ruled out|absent|not (?:seen|present|given|administered))\b', re.I)
OLD = re.compile(r'\b(?:at (?:(?:his|her|their|the patient\'?s) )?baseline|baseline|prior to (?:admission|arrival|the stroke)'
                 r'|before (?:admission|arrival|the stroke|this stroke)|previously|at home|premorbid|pre[- ]?morbid)\b', re.I)
NEW = re.compile(r'\b(?:currently|now|today|since (?:the |this )?stroke|since (?:admission|arrival)'
                 r'|on this admission|during (?:this|the) admission|discharged? (?:to|with)|at discharge)\b', re.I)
CLAUSE = re.compile(r';|\b(?:but|however|whereas|although|although now|then)\b', re.I)
SENTENCE_BREAK = re.compile(r'(?<=[.!?])\s+(?=[A-Za-z0-9(])|\r?\n[ \t]*\r?\n|\r?\n(?=[ \t]*(?:[-*#]|\d+\.))')

MOBILITY = r'(?:ambulat\w*|walk(?:s|ed|ing)?|mobilit\w*)'
ADL_OBJECT = r'(?:ADLs?|activities of daily living)'
FACILITY = r'(?:nursing home|nursing facilit(?:y|ies)|skilled nursing facilit(?:y|ies)|long[- ]term care(?: facilit(?:y|ies))?|SNF)'
PEOPLE = r'(?:family|parents?|mother|father|(?:adult )?children|daughter|son|sister|brother|spouse|wife|husband|partner|roommates?|others?|friends?|caregiver)'
FUNCTION_PATTERNS = {
    'walk': {
        'independent': (rf'\b{MOBILITY}\b.{{0,22}}\b(?:independent(?:ly)?|unassisted|without (?:any )?(?:aid|help|assistance|(?:an? )?assistive device))\b'
                        rf'|\bindependent(?:ly)?\b.{{0,15}}\b{MOBILITY}\b'),
        'assistance_device': (rf'\b{MOBILITY}\b.{{0,28}}\bwith (?:an? |(?:his|her|their) )?(?:cane|walker|rollator|crutches|walking stick)\b'
                              r'|\b(?:uses?|used|requires?|required|relies on) (?:an? |(?:his|her|their) )?'
                              r'(?:cane|walker|rollator|crutches|walking stick)\b'),
        'wheelchair_bedbound': (r'\b(?:wheelchair[- ]bound|bed[- ]bound|non[- ]?ambulatory|wheelchair[- ]dependent'
                                r'|dependent on (?:a |the )?wheelchair|unable to (?:walk|ambulate)|cannot (?:walk|ambulate)'
                                r'|(?:uses?|used) (?:a |the )?wheelchair for (?:all (?:mobility|movement)|(?:all |most )?ambulation))\b'),
    },
    'adl': {
        'independent': rf'\bindependent\b.{{0,24}}\b{ADL_OBJECT}\b|\b{ADL_OBJECT}\b.{{0,14}}\bindependent(?:ly)?\b',
        'partial_assistance': (rf'\b(?:some|partial|minimal|moderate) (?:help|assistance|assist)\b.{{0,24}}\b{ADL_OBJECT}\b'
                               r'|\b(?:requires?|required|needs?|needed|gets?) (?:some )?(?:help|assistance) with (?:bathing|dressing|toileting|feeding)\b'),
        'dependent': (rf'\b(?:fully |totally |completely )?dependent\b.{{0,24}}\b{ADL_OBJECT}\b'
                      rf'|\b(?:full|total|complete) (?:assistance|help|care)\b.{{0,24}}\b{ADL_OBJECT}\b'
                      rf'|\b(?:help|assistance) with all {ADL_OBJECT}\b|\b{ADL_OBJECT}\b.{{0,14}}\bdependent\b'),
    },
    'residence': {
        'alone': r'\b(?:lives?|lived|resid(?:es|ed)|stays?|stayed)\b.{0,12}\b(?:alone|by (?:himself|herself|themself|themselves))\b',
        'with_others': (rf'\b(?:lives?|lived|resid(?:es|ed)|stays?|stayed|at home)\b.{{0,20}}\bwith (?:his |her |their |a |the )?{PEOPLE}\b'
                        r'|\b(?:lives?|lived|resid(?:es|ed)|stays?|stayed|from|resident of)\b.{0,16}\bassisted[- ]living\b'),
        'nursing_facility': (rf'\b(?:lives?|lived|resid(?:es|ed)|stays?|stayed|resident of|admitted from|presented from|arrived from|from)'
                             rf'\b.{{0,20}}\b{FACILITY}\b'),
    },
}
FUNCTION_REGEX = {dimension: {label: re.compile(pattern, re.I) for label, pattern in levels.items()}
                  for dimension, levels in FUNCTION_PATTERNS.items()}

STROKE_DEFICIT = r'(?:stroke|(?:new\s+)?(?:(?:focal|neurologic(?:al)?)\s+)?deficit|aphasia|hemipar(?:esis|alysis))'
PROCEDURE = r'(?:surgery|an? operation|(?:an?\s+|the\s+)?procedure|catheteri[sz]ation)'
STROKE_PATTERNS = {
    'inhouse_or_inpatient': r'\b(?:in[- ]?house|in[- ]?patient|hospital[- ]onset)\s+(?:acute\s+)?(?:ischemic\s+|hemorrhagic\s+)?stroke\b',
    'floor_code_stroke': r'\b(?:code|stroke code)\s+(?:stroke\s+)?(?:was\s+)?(?:called|activated|paged)\b.{0,60}\b(?:on (?:the )?(?:floor|ward)|while admitted)\b',
    'postoperative_stroke': rf'\bpost[- ]?operative\s+{STROKE_DEFICIT}\b',
    'procedure_temporal': (rf'\b(?:after|during|following)\s+{PROCEDURE}\b.{{0,90}}\b{STROKE_DEFICIT}\b'
                           rf'|\b{STROKE_DEFICIT}\b.{{0,90}}\b(?:after|during|following)\s+{PROCEDURE}\b'),
    'developed_while_hospitalized': rf'\bdeveloped\b.{{0,90}}\b{STROKE_DEFICIT}\b.{{0,70}}\bwhile (?:admitted|hospitali[sz]ed)\b',
}
STROKE_REGEX = {label: re.compile(pattern, re.I) for label, pattern in STROKE_PATTERNS.items()}
DRUG = re.compile(r'\b(?:t[ -]?pa|alteplase|tenecteplase|tnk)\b', re.I)
OUTSIDE = re.compile(r'\b(?:osh|outside hospital|transferred)\b', re.I)
WITHHELD = re.compile(r'\b(?:ineligible|not (?:a )?candidate|held|deferred|withheld|contraindicated|considered|declined|not (?:give[n]?|received?|administered))\b', re.I)

CT_HEAD = re.compile(r'\b(?:CT\s+(?:scan\s+)?(?:of\s+(?:the\s+)?)?(?:head|brain)|(?:head|brain)\s+CT)\b', re.I)
EXAM_LINE = re.compile(r'^\s*(?:exam(?:ination)?|study|procedure)\s*:\s*(.*)$', re.I | re.M)
HEMORRHAGE = r'(?:h[ae]emorrhag\w*|hemorrhag\w*|h[ae]ematoma\w*|hematoma\w*|bleed\w*)'
IVH = re.compile(
    rf'\b(?:IVH|intraventricular (?:extension|blood|{HEMORRHAGE})|'
    rf'(?:blood|extension|{HEMORRHAGE}) (?:into|in|within) (?:the )?(?:\w+ ){{0,3}}ventricles?)\b', re.I)
INFRATENTORIAL = re.compile(r'\b(?:infratentorial|cerebell\w*|brain ?stem|pons|pontine|midbrain|medulla(?:ry)?|posterior fossa)\b', re.I)
BLEED = re.compile(rf'\b{HEMORRHAGE}\b', re.I)
VOLUME = re.compile(r'\b(\d+(?:\.\d+)?)\s*(?:mL|cc)\b', re.I)
DIMENSIONS = re.compile(r'\b(\d+(?:\.\d+)?)\s*(cm|mm)?\s*[x×]\s*(\d+(?:\.\d+)?)\s*(cm|mm)?'
                        r'\s*[x×]\s*(\d+(?:\.\d+)?)\s*(cm|mm)\b', re.I)


def sections_of(text):
    headings = list(HEADINGS.finditer(text))
    sections = {}
    discharge_exam_started = False
    for index, heading in enumerate(headings):
        field = heading.lastgroup
        if field == 'discharge_exam':
            discharge_exam_started = True
        if field not in SECTION_KEYS or (field == 'admission_exam' and discharge_exam_started):
            continue
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        body = text[heading.end():end].strip()
        if body:
            sections.setdefault(field, body)
    return sections


def sentences(text):
    return (' '.join(sentence.split()) for sentence in SENTENCE_BREAK.split(text) if sentence.strip())


def negated(sentence, match):
    before = CLAUSE.split(sentence[:match.start()])[-1]
    tail = ' '.join(before.split()[-6:])
    return bool(NEGATION.search(tail) or NEG_AFTER.search(sentence[match.end():]))


def nihss_value(sections, settings):
    low, high = settings['nihss_range']
    priorities = re.compile(r'\b(?:' + '|'.join(re.escape(term) for term in settings['nihss_priority_terms']) + r')\b', re.I)
    candidates = {}
    hits = set()
    for field in ('hpi', 'admission_exam'):
        found = []
        for sentence in sentences(sections.get(field, '')):
            for match in NIHSS.finditer(sentence):
                score = int(match['score'])
                tail = sentence[match.end():]
                invalid_suffix = re.match(r'\s*[/:-]\s*\d', tail) and not re.match(r'\s*/\s*42\b', tail)
                if not low <= score <= high or invalid_suffix or negated(sentence, match):
                    continue
                found.append((score, bool(priorities.search(sentence))))
                label = 'nihss_short' if match['label'].lower().replace(' ', '') == 'nihss' else 'nihss_stroke_scale'
                hits.add(label)
                if '(' in match['connector']:
                    hits.add('nihss_parenthesized')
        if found:
            candidates[field] = found
    field = 'hpi' if 'hpi' in candidates else 'admission_exam' if 'admission_exam' in candidates else None
    if field is None:
        return None, None, False, hits
    in_segment = candidates[field]
    score = next((score for score, priority in in_segment if priority), in_segment[0][0])
    distinct = {score for values in candidates.values() for score, _ in values}
    hits.add('nihss_' + field)
    return score, field, len(distinct) > 1, hits


def premorbid_values(sections):
    hits = set()
    values = {dimension: set() for dimension in FUNCTION_REGEX}
    for field in ('hpi', 'social_history'):
        for sentence in sentences(sections.get(field, '')):
            for clause in CLAUSE.split(sentence):
                for dimension, levels in FUNCTION_REGEX.items():
                    for label, pattern in levels.items():
                        for match in pattern.finditer(clause):
                            old = list(OLD.finditer(clause[:match.start()]))
                            new = list(NEW.finditer(clause[:match.start()]))
                            if new and (not old or new[-1].start() > old[-1].start()):
                                continue
                            before_or_after = OLD.search(clause) is not None
                            if field == 'hpi' and dimension != 'residence' and not before_or_after:
                                continue
                            if negated(clause, match):
                                continue
                            values[dimension].add(label)
                            hits.add(f'premorbid_{dimension}_{label}')
    result = {}
    for dimension, possible in values.items():
        if len(possible) > 1:
            hits.add(f'premorbid_{dimension}_conflict')
        result[dimension] = next(iter(possible)) if len(possible) == 1 else UNRECORDED
    return result, hits


def discharge_features(text, settings):
    sections = sections_of(text)
    nihss, source, multiple, hits = nihss_value(sections, settings)
    premorbid, function_hits = premorbid_values(sections)
    hits.update(function_hits)
    first_course_paragraph = re.split(r'\r?\n[ \t]*\r?\n', sections.get('hospital_course', ''), maxsplit=1)[0]
    stroke_hits = {label for sentence in sentences(sections.get('hpi', '') + '\n\n' + first_course_paragraph)
                   for label, pattern in STROKE_REGEX.items() for match in pattern.finditer(sentence)
                   if not negated(sentence, match)}
    hits.update('in_hospital_' + label for label in stroke_hits)
    outside_thrombolysis = None
    if 'hpi' in sections:
        outside_thrombolysis = any(OUTSIDE.search(sentence) and not WITHHELD.search(sentence) and any(
            not negated(sentence, drug) for drug in DRUG.finditer(sentence))
            for sentence in sentences(sections['hpi']))
        if outside_thrombolysis:
            hits.add('outside_thrombolysis_same_sentence')
    features = {f'section_{field}': field in sections for field in SECTION_KEYS}
    features.update(nihss=nihss, nihss_source=source, nihss_multiple=multiple,
                    premorbid_walk=premorbid['walk'], premorbid_adl=premorbid['adl'],
                    premorbid_residence=premorbid['residence'],
                    premorbid_dependency=premorbid['walk'] == 'wheelchair_bedbound' or
                    premorbid['adl'] == 'dependent' or premorbid['residence'] == 'nursing_facility',
                    in_hospital_stroke_keyword=bool(stroke_hits), outside_thrombolysis=outside_thrombolysis)
    return features, hits


def is_head_ct(text):
    exams = EXAM_LINE.findall(text)
    if exams:
        return any(CT_HEAD.search(exam) for exam in exams)
    lead = [line for line in text.splitlines() if line.strip()][:3]
    return any(CT_HEAD.search(line) and not re.search(r'\b(?:indication|comparison|history)\s*:', line, re.I)
               for line in lead)


def characterize_ich_ct(text):
    # Findings and impression may repeat the same value. Avoid using history and comparisons as evidence.
    evidence = re.split(r'(?im)^\s*(?:findings|impression)\s*:', text)
    evidence = '\n\n'.join(evidence[1:]) if len(evidence) > 1 else text
    ivh_mentions, infratentorial_mentions, volumes, dimensions = [], [], set(), set()
    for sentence in sentences(evidence):
        ivh_mentions.extend(not negated(sentence, mention) for mention in IVH.finditer(sentence))
        bleeds = [m for m in BLEED.finditer(sentence) if not negated(sentence, m)]
        if not bleeds:
            continue
        infratentorial_mentions.extend(not negated(sentence, mention) for mention in INFRATENTORIAL.finditer(sentence))
        for volume in VOLUME.finditer(sentence):
            nearby = sentence[max(0, volume.start() - 30):volume.end() + 28]
            if BLEED.search(nearby) and not re.search(r'contrast|omnipaque|isovue|injected', nearby, re.I):
                volumes.add(float(volume[1]))
        for size in DIMENSIONS.finditer(sentence):
            if min(abs(bleed.start() - size.start()) for bleed in bleeds) > 65:
                continue
            values = [float(size[index]) / (10 if (size[index + 1] or size[6]).lower() == 'mm' else 1)
                      for index in (1, 3, 5)]
            dimensions.add(tuple(values))
    values = next(iter(dimensions)) if len(dimensions) == 1 else (None, None, None)
    return {
        'has_head_ct': True, 'ich_ivh': any(ivh_mentions) if ivh_mentions else None,
        'ich_infratentorial': any(infratentorial_mentions) if infratentorial_mentions else None,
        'ich_hematoma_volume_ml': next(iter(volumes)) if len(volumes) == 1 else None,
        'ich_diameter_a_cm': values[0], 'ich_diameter_b_cm': values[1], 'ich_diameter_c_cm': values[2],
    }


def raw_note_rows(ctx, table, selected):
    """Yield eligible local raw rows without logging text, keys, or reader exceptions."""
    from task03_common import StepError

    path = ctx.raw('note', table)
    options = ctx.config['task_01']['conversion']['csv']
    options = options | options.get('module_options', {}).get('note', {})
    if not path.is_file():
        raise StepError(f'原始 {table} 文件缺失。')
    previous_limit = csv.field_size_limit(options['max_line_size'])
    try:
        with gzip.open(path, 'rt', encoding=options['encoding'], newline='') as stream:
            reader = csv.DictReader(stream, delimiter=options['delimiter'], quotechar=options['quote'], strict=True)
            fields = {'subject_id', 'hadm_id', 'text'}
            if table == 'radiology':
                fields.update(('charttime', 'note_seq', 'note_id'))
            if not fields.issubset(reader.fieldnames or ()):
                raise StepError(f'原始 {table} 缺少必要字段。')
            for row in reader:
                key = row['subject_id'], row['hadm_id']
                if key in selected and row['text'] and row['text'].strip():
                    yield key, row
    finally:
        csv.field_size_limit(previous_limit)

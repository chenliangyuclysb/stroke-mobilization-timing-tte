"""Format released TASK_04 clinical summaries as manuscript Tables 1–3."""

import csv
import re
from pathlib import Path

from task01_common import StepError, write_atomic


BASELINE_SECTIONS = (
    ("Demographics", (
        ("age_at_admission", "Age at admission, years"),
        ("gender", "Recorded sex"),
        ("race_group", "Recorded race group"),
        ("insurance", "Primary insurance"),
        ("marital_status", "Marital status"),
        ("language", "Recorded language"),
    )),
    ("Stroke characteristics and treatment", (
        ("stroke_type", "Stroke type"),
        ("ich_ivh", "Intraventricular extension of intracerebral hemorrhage"),
        ("ich_infratentorial", "Infratentorial intracerebral hemorrhage"),
        ("thrombolysis_in_hospital", "Thrombolysis at the study hospital"),
        ("thrombolysis_outside", "Thrombolysis at an outside hospital"),
        ("thrombectomy", "Thrombectomy"),
    )),
    ("Neurologic status and consciousness", (
        ("gcs", "Glasgow Coma Scale total score"),
        ("gcs_eye", "Glasgow Coma Scale eye score"),
        ("gcs_motor", "Glasgow Coma Scale motor score"),
        ("gcs_verbal", "Glasgow Coma Scale verbal score"),
        ("gcs_verbal_ett", "Verbal response recorded as untestable due to intubation"),
        ("rass", "Richmond Agitation–Sedation Scale score"),
        ("rass_fallback_used", "Glasgow Coma Scale eye score substituted for RASS"),
        ("rass_eye_score", "Glasgow Coma Scale eye score when substituted for RASS"),
        ("limb_strength_min", "Lowest limb strength score"),
        ("cam_icu_positive", "Positive CAM-ICU assessment"),
    )),
    ("Vital signs and organ support", (
        ("map", "Mean arterial pressure, mm Hg"),
        ("hr", "Heart rate, beats/min"),
        ("spo2", "Peripheral oxygen saturation, %"),
        ("rr", "Respiratory rate, breaths/min"),
        ("fio2", "Inspired oxygen fraction"),
        ("peep", "Positive end-expiratory pressure, cm H₂O"),
        ("invasive_ventilation", "Invasive ventilation at time zero"),
        ("vasopressor", "Vasopressor use at time zero"),
        ("icp_monitored", "Intracranial pressure monitoring"),
        ("evd_in_place", "Ventricular or lumbar drain in place"),
        ("evd_state", "Ventricular or lumbar drain status"),
        ("prior_invasive_ventilation", "Invasive ventilation before time zero"),
        ("prior_vasopressor", "Vasopressor use before time zero"),
        ("prior_evd", "Ventricular or lumbar drainage before time zero"),
    )),
    ("Care processes", (
        ("admission_location", "Admission source"),
        ("outside_hospital_transfer", "Transfer from an outside hospital"),
        ("careunit_group", "Care unit at time zero"),
        ("admission_to_t0_hours", "Time from admission to time zero"),
        ("pt_consult", "Physical therapy consultation"),
        ("ot_consult", "Occupational therapy consultation"),
        ("dnr_dni", "Do-not-resuscitate or do-not-intubate flag"),
        ("dnr_dni_status", "Documented code status"),
    )),
    ("Comorbidity and prestroke proxies", (
        ("elixhauser_vw", "Van Walraven Elixhauser comorbidity score"),
        ("charlson_dementia", "Dementia (Charlson definition)"),
        ("prior_support_discharge", "Discharge to a supported setting in a recent admission"),
    )),
)

LEVEL_LABELS = {
    "F": "Female", "M": "Male", "True": "Yes", "False": "No",
    "asian": "Asian", "black": "Black", "white": "White", "other": "Other",
    "unknown": "Unknown", "未记录": "Not recorded", "其他(<10)": "Other or pooled levels",
    "DIVORCED": "Divorced", "MARRIED": "Married", "SINGLE": "Single", "WIDOWED": "Widowed",
    "EMERGENCY ROOM": "Emergency department", "INFORMATION NOT AVAILABLE": "Unavailable",
    "PHYSICIAN REFERRAL": "Physician referral", "TRANSFER FROM HOSPITAL": "Transfer from hospital",
    "WALK-IN/SELF REFERRAL": "Walk-in or self-referral",
    "ich": "Intracerebral hemorrhage", "ischemic": "Ischemic stroke",
    "neuro_intermediate": "Neurologic intermediate care", "neuro_stepdown": "Neurologic step-down",
    "true_icu": "ICU", "24": "24 h", "36": "36 h", "at_least_48": "≥48 h",
    "none": "No drain", "dnr_dni": "Do not resuscitate or do not intubate",
    "full_code": "Full code", "not_recorded": "Not recorded",
}

SECONDARY_OUTCOMES = {
    "出院至专业护理机构（SNF）": "Discharge to skilled nursing facility",
    "出院至长期急性照护机构（LTAC）": "Discharge to long-term acute care",
    "出院至临终关怀": "Discharge to hospice",
    "院内死亡": "In-hospital death",
    "t0 后 90 天内全因死亡": "90-day all-cause mortality",
    "出院回家（含家庭护理）": "Discharge home, with or without home health care",
    "有序出院去向（共同不利优势比）": "Ordinal discharge destination (exploratory)",
}

SAFETY_OUTCOMES = {
    "ICU 内记录到的 GCS 下降至少 2 分": "ICU-observed decrease of ≥2 points in GCS",
    "ICU 内新启用有创机械通气": "ICU-observed initiation of invasive mechanical ventilation",
    "ICU 内新启用或重启升压药": "ICU-observed initiation or restart of vasopressor therapy",
    "72 小时内死亡（含院外）": "Death within 72 hours, including out-of-hospital death",
}

MODELS = {
    "Firth logistic，沿用原权重，患者聚类三明治": "Firth logistic regression with original weights",
    "加权 logistic，患者聚类三明治": "Weighted logistic regression",
    "加权比例优势模型，患者聚类三明治": "Weighted proportional-odds regression",
    "—": "—",
}

STATUSES = {
    "可估计": "Estimable",
    "已估计，仅作探索性结果": "Exploratory",
    "任一策略事件数 <10，仅描述": "Descriptive only (fewer than 10 events in at least one strategy)",
}

MEASURES = ("策略 A 标准化风险", "策略 B 标准化风险", "风险差", "风险比")
EFFECT_HEADERS = (
    "Strategy A standardized risk (95% CI)", "Strategy B standardized risk (95% CI)",
    "Risk difference, percentage points (95% CI)", "Risk ratio (95% CI)",
)


def _table(path, first_column, columns):
    """Read a single named table from the published Markdown aggregate."""
    tables = []
    current = []
    for line in path.read_text(encoding="utf-8-sig").splitlines() + [""]:
        if line.startswith("|") and line.endswith("|"):
            current.append(tuple(cell.strip() for cell in line[1:-1].split("|")))
        elif current:
            if current[0][0] == first_column and len(current[0]) == columns:
                tables.append(current)
            current = []
    if len(tables) != 1 or any(len(row) != columns for row in tables[0]):
        raise StepError("TASK_05 的既有临床汇总表结构未通过校验。")
    return tables[0][2:]


def _translate(mapping, value):
    result = mapping.get(value, value)
    if re.search(r"[\u3400-\u9fff]", result):
        raise StepError("TASK_05 的临床表存在尚未核对的英文标签。")
    return result


def _display(value):
    replacements = (
        ("低频遮盖", "Suppressed"), ("个百分点", ""), ("至", "to"),
        ("（", " ("), ("）", ")"), ("，", ","),
        ("可用 ", "available n="), ("缺失 ", "missing n="), ("未知 ", "unknown "),
    )
    for text, english in replacements:
        value = value.replace(text, english)
    value = value.replace("n=Suppressed", "n suppressed")
    return _translate({}, re.sub(r" +", " ", value).strip())


def _write_table(destination, name, title, headers, rows, notes):
    if not rows or any(len(row) != len(headers) for row in rows):
        raise StepError("TASK_05 的临床表出现缺行或列数不一致。")

    def write_csv(handle):
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)

    write_atomic(destination / f"{name}.csv", write_csv)
    markdown_rows = (
        headers,
        tuple("---" for _ in headers),
        *rows,
    )
    table = ["| " + " | ".join(cell.replace("|", r"\|") for cell in row) + " |"
             for row in markdown_rows]
    markdown = "\n".join([f"# {title}", "", *table, "", *notes, ""])
    write_atomic(destination / f"{name}.md", lambda handle: handle.write(markdown))


def _level_label(value):
    return _translate(LEVEL_LABELS, value)


def _baseline_rows(path):
    blocks = {}
    for label, early, no_early, smd in _table(path, "基线特征", 4):
        values = tuple(map(_display, (early, no_early, smd)))
        if label.startswith("↳ "):
            block.append((_level_label(label[2:]), *values))
        else:
            if label in blocks:
                raise StepError("TASK_05 的基线汇总重复列示同一特征。")
            block = blocks[label] = [("", *values)]

    expected = {key for _, variables in BASELINE_SECTIONS for key, _ in variables} | {"患者数"}
    if set(blocks) != expected:
        raise StepError("TASK_05 的原始基线特征与英文展示项未能逐一核对。")
    rows = [("Cohort", "Patients, n", *blocks["患者数"][0])]
    for section, variables in BASELINE_SECTIONS:
        for key, label in variables:
            rows.extend((section, label, *row) for row in blocks[key])
    return rows


def _estimates(path):
    counts = {label: tuple(map(_display, (a, b)))
              for label, a, b, _, _ in _table(path, "结局", 5)}
    outcomes = {}
    for label, estimate, interval, method, status in _table(path, "结局或效应量", 5):
        outcome, _, measure = label.partition(" · ")
        stats, old_method, old_status = outcomes.setdefault(outcome, ({}, method, status))
        if measure in stats or method != old_method or status != old_status:
            raise StepError("TASK_05 的同一结局包含重复效应量或不一致的方法说明。")
        stats[measure] = _effect(estimate, interval)
    return counts, outcomes


def _effect(estimate, interval):
    if estimate == interval == "—":
        return "—"
    if "—" in (estimate, interval):
        raise StepError("TASK_05 的已报告效应和区间不完整。")
    return f"{_display(estimate)} ({_display(interval)})"


def _binary(values):
    stats, method, status = values
    if set(stats) == set(MEASURES):
        effects = [stats[measure] for measure in MEASURES]
    elif stats == {"": "—"}:
        effects = ["—"] * len(MEASURES)
    else:
        raise StepError("TASK_05 的二分类结局未能与预设效应列一一对应。")
    return (*effects, _translate(MODELS, method), _translate(STATUSES, status))


def _primary_rows(path):
    measures = _table(path, "指标", 4)
    expected = (*MEASURES[:2], "风险差（A − B）", "风险比（A / B）")
    if tuple(row[0] for row in measures) != expected:
        raise StepError("TASK_05 的主分析结果指标与预设列不符。")
    return tuple(_effect(value, interval) for _, value, interval, _ in measures)


def _build_baseline(source, destination):
    headers = (
        "Clinical domain", "Characteristic", "Level",
        "Out-of-bed activity recorded by 24 h, unweighted",
        "No out-of-bed activity recorded by 24 h, unweighted",
        "Absolute SMD after weighting strategy clones",
    )
    notes = (
        "Continuous values are median [first quartile, third quartile]. Categorical values are n (%). "
        "Observed activity groups refer to the 24 hours after time zero. Absolute standardized mean "
        "differences (SMDs) compare the truncated-weight distributions of strategy A and B clones.",
        "A cell marked <10 contains fewer than 10 observations. Suppressed cells also protect low "
        "counts that could be recovered by subtraction.",
    )
    _write_table(destination, "table_1_baseline", "Table 1. Baseline characteristics by recorded activity within 24 hours",
                 headers, _baseline_rows(source / "04_descriptive.md"), notes)


def _build_outcomes(source, destination):
    title = "Table 2. Primary and secondary outcomes"
    headers = ("Outcome", *EFFECT_HEADERS, "Common odds ratio for a worse destination (95% CI)", "Model", "Status")
    primary = _primary_rows(source / "04_primary.md")
    rows = [("Adverse discharge destination (primary composite)", *primary, "—", MODELS["加权 logistic，患者聚类三明治"],
             "Primary analysis")]
    _, secondary = _estimates(source / "04_secondary.md")
    if set(secondary) != set(SECONDARY_OUTCOMES):
        raise StepError("TASK_05 的次要结局未能与英文展示项逐一核对。")
    for label, en in SECONDARY_OUTCOMES.items():
        stats, method, status = secondary[label]
        if label.startswith("有序"):
            rows.append((en, "—", "—", "—", "—", stats[""], _translate(MODELS, method), _translate(STATUSES, status)))
        else:
            *effects, model, detail = _binary(secondary[label])
            rows.append((en, *effects, "—", model, detail))
    notes = (
        "All reported confidence intervals (CIs) use patient-clustered sandwich variance. "
        "Risk differences are strategy A minus strategy B. Risk ratios are strategy A divided by strategy B.",
        "The primary composite comprises discharge to a skilled nursing facility, long-term acute care or hospice, "
        "or in-hospital death. The ordinal outcome has five levels from home to hospice or death. "
        "An odds ratio below 1 favors a better destination in strategy A. This ordinal result is exploratory.",
    )
    _write_table(destination, "table_2_primary_and_secondary", title, headers, rows, notes)


def _build_safety(source, destination):
    path = source / "04_safety.md"
    counts, outcomes = _estimates(path)
    if set(counts) != set(SAFETY_OUTCOMES) or set(outcomes) != set(SAFETY_OUTCOMES):
        raise StepError("TASK_05 的安全性结局未能与英文展示项逐一核对。")
    headers = ("72-hour safety outcome", "Strategy A events / evaluable clones",
               "Strategy B events / evaluable clones", *EFFECT_HEADERS, "Model", "Status")
    rows = [(en, *counts[label], *_binary(outcomes[label])) for label, en in SAFETY_OUTCOMES.items()]
    hours = dict(_table(path, "策略", 2))
    notes = (
        "Events were assessed during the 72 hours after time zero. Nonfatal events were observed only during ICU time. "
        f"Median observed ICU time was {hours['A']} hours for strategy A and {hours['B']} hours for strategy B.",
        "The published event counts refer to uncensored strategy clones. Cells marked <10 contain fewer than "
        "10 observations. Counts needed to protect those cells are suppressed. "
        "Confidence intervals use patient-clustered sandwich variance.",
    )
    _write_table(destination, "table_3_safety", "Table 3. Safety outcomes within 72 hours", headers, rows, notes)


def build_clinical_tables(source: Path, destination: Path):
    """Translate and export the three clinical tables from published results."""
    _build_baseline(source, destination)
    _build_outcomes(source, destination)
    _build_safety(source, destination)

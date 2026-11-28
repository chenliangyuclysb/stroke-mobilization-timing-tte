"""Render manuscript Figures 1–3 from the released TASK_04 aggregates."""

from collections import defaultdict
import math
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator, PercentFormatter


STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
}
INK = "#182B3D"
GRAY = "#486170"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#008765"
MASKED = "Supp."

SENSITIVITY_LABELS = {
    "S1": "A versus a 48-hour deferral",
    "S2": "Censor at ICU transfer and reweight",
    "S3": "Allow delays at unevaluable assessments",
    "S4": "Strict RASS rule",
    "S5": "All unknown dispositions classified as adverse",
    "S6": "All unknown dispositions classified as nonadverse",
    "S7": "Exclude patients monitored only after reperfusion",
    "S8": "Exclude transfers from outside hospitals",
    "S9": "ICU only",
    "S10": "Out of bed defined as JH-HLM ≥3",
    "S11": "Out of bed defined as JH-HLM ≥5",
    "S12": "Use the preceding JH-HLM assessment time",
    "S13a": "Untruncated weights",
    "S13b": "Weight truncation at the 5th and 95th percentiles",
    "S14": "Multiple imputation and Rubin pooling",
    "S15": "Adjust for admission NIHSS in ischemic stroke",
    "S16": "Penalized estimation and patient-level bootstrap",
}
SUBGROUP_LABELS = {
    "卒中类型": ("By stroke type", {
        "缺血性卒中": "Ischemic stroke", "脑出血": "Intracerebral hemorrhage",
    }),
    "年龄": ("By age", {"<75 岁": "<75 years", "≥75 岁": "≥75 years"}),
    "护理单元": ("By care unit", {
        "真 ICU": "ICU", "神经中间护理": "Neurologic intermediate care",
        "神经过渡护理": "Neurologic step-down care",
    }),
}
RECORD_LABELS = (
    ("全部住院", "All hospital admissions"),
    ("达到成人年龄标准", "Adult age criterion"),
    ("主诊断为缺血性卒中或脑出血", "Primary diagnosis of ischemic stroke or ICH"),
    ("排除 SAH", "Subarachnoid hemorrhage excluded"),
    ("排除外伤性颅内损伤", "Traumatic intracranial injury excluded"),
    ("排除脑肿瘤", "Brain tumors excluded"),
    ("按已确认口径选择首次 ICU", "First eligible ICU stay selected"),
    ("在规定时间内进入 ICU", "ICU admission within the study window"),
    ("首个护理单元符合纳入规则", "Eligible first care unit"),
    ("排除指定入院来源", "Ineligible admission sources excluded"),
    ("纳入主分析、时间外重复及敏感性分析年代", "Eligible study eras"),
    ("每人保留一次符合条件的住院", "One eligible admission per patient"),
)


def _tables(path):
    """Read the simple pipe tables in the local released reports."""
    result = []
    block = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("|") and line.endswith("|"):
            cells = tuple(value.strip() for value in line.strip("|").split("|"))
            if not all(re.fullmatch(r"[:-]+", value) for value in cells):
                block.append(cells)
        elif block:
            result.append((block[0], block[1:]))
            block = []
    if block:
        result.append((block[0], block[1:]))
    return result


def _rows(tables, header, *, occurrence=0, second=None):
    matches = [rows for columns, rows in tables
               if columns[0] == header and (second is None or columns[1] == second)]
    if occurrence >= len(matches):
        raise ValueError("Required manuscript source table is missing.")
    return matches[occurrence]


def _count(value):
    if value in {"低频遮盖", "—", ""}:
        return MASKED
    if value == "<10":
        return value
    count = int(value.replace(",", ""))
    return f"{count:,}" if count >= 10 else "<10"


def _card(axis, bottom, height, title, details, *, tone="#F3F7FA", pad=0.025):
    axis.add_patch(FancyBboxPatch(
        (0, bottom), 1, height, boxstyle="round,pad=0.,rounding_size=0.012",
        facecolor=tone, edgecolor="#CBD8E1", linewidth=0.65, transform=axis.transAxes,
        clip_on=False,
    ))
    axis.text(pad, bottom + height * 0.69, title, transform=axis.transAxes, fontsize=8,
              weight="bold", color=INK, va="center")
    text_rows = details.split("\n")
    if len(text_rows) == 1:
        positions = [0.29]
    else:
        positions = [0.45 - index * (0.30 / (len(text_rows) - 1)) for index in range(len(text_rows))]
    for position, sentence in zip(positions, text_rows, strict=True):
        axis.text(pad, bottom + height * position, sentence, transform=axis.transAxes,
                  fontsize=6.75, color=GRAY, va="center")


def _arrow(axis, x, start, end):
    axis.annotate("", xy=(x, end), xytext=(x, start), xycoords="axes fraction",
                  arrowprops={"arrowstyle": "-|>", "color": "#8497A6", "lw": 0.8,
                              "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7},
                  annotation_clip=False)


def _make_flow(source):
    tables = _tables(source / "04_flow_for_manuscript.md")
    record = {row[0]: list(row[1:]) for row in _rows(tables, "筛选步骤")}
    eligible_eras = RECORD_LABELS[-2][0]
    unique = RECORD_LABELS[-1][0]
    # Cohort-era totals elsewhere in the same figure determine the post-deduplication size.
    # Suppress the preceding patient total and its exclusion count if deduplication removed <10 patients.
    if _count(record[unique][3]) == "<10":
        record[eligible_eras][1] = record[eligible_eras][3] = "低频遮盖"

    figure = plt.figure(figsize=(8.4, 10.9), facecolor="white")
    figure.text(0.055, 0.968, "Cohort selection and target trial emulation", size=13,
                weight="bold", color=INK)
    left = figure.add_axes((0.055, 0.078, 0.408, 0.852), frameon=False)
    right = figure.add_axes((0.507, 0.078, 0.438, 0.852), frameon=False)
    for axis in (left, right):
        axis.set_axis_off()
    left.set_title("A  RECORD  |  Source cohort", loc="left", weight="bold", color=INK, pad=6)
    right.set_title("B  TARGET  |  Eligibility and strategies", loc="left", weight="bold", color=INK, pad=6)

    for index, (key, title) in enumerate(RECORD_LABELS):
        remaining, patients, drop_adm, drop_pt = record[key]
        details = f"Retained   {_count(remaining)} admissions / {_count(patients)} patients"
        if drop_adm or drop_pt:
            details += f"\nExcluded   {_count(drop_adm)} admissions / {_count(drop_pt)} patients"
        bottom = 0.936 - 0.080 * index
        _card(left, bottom, 0.063, title, details)
        if index < len(RECORD_LABELS) - 1:
            _arrow(left, 0.50, bottom - 0.002, bottom - 0.015)

    eras = {row[0]: row[1:] for row in _rows(tables, "年代角色")}
    era_labels = (
        ("早期敏感性年代", "Early-era sensitivity"),
        ("主分析年代", "Primary era"),
        ("时间外重复年代", "Temporal replication"),
    )
    era_lines = []
    for key, label in era_labels:
        total, reached, not_reached = map(_count, eras[key])
        era_lines.append(f"{label}   {total} indexed  ·  {reached} at time zero  ·  {not_reached} without")
    temporal = {row[0]: row[1:] for row in _rows(tables, "步骤", occurrence=1)}
    temporal_retained, _ = temporal["限于无有创通气且达到 D18 运动分阈值者"]
    era_lines.append(f"Temporal replication after clinical eligibility: {_count(temporal_retained)} patients")
    _card(right, 0.860, 0.140, "Indexed patients by study era", "\n".join(era_lines))
    _arrow(right, 0.50, 0.856, 0.844)

    primary = {row[0]: row[1:] for row in _rows(tables, "步骤")}
    eligibility_labels = (
        ("有时间零点的索引患者", "Primary-era patients reaching time zero"),
        ("撤销病前功能文本排除", "Eligible after lifting the text-based exclusion"),
        ("按一期关键词排除疑似院内卒中（临时）", "Screen for possible in-hospital stroke"),
        ("按 D7 排除脑室引流或腰大池引流在位者", "Ventricular or lumbar drain criterion"),
        ("限于无有创通气且达到 D18 运动分阈值者", "Ventilation and motor-score criteria"),
    )
    for index, (key, label) in enumerate(eligibility_labels):
        kept, excluded = primary[key]
        details = f"{_count(kept)} patients retained"
        if excluded:
            details += f"  ·  {_count(excluded)} excluded"
        bottom = 0.789 - 0.065 * index
        _card(right, bottom, 0.053, label, details, tone="#EDF4F7")
        if index < len(eligibility_labels) - 1:
            _arrow(right, 0.50, bottom - 0.002, bottom - 0.010)

    reviewed = {key: value for key, value in _rows(tables, "核查更新")}
    final = _count(reviewed["D25 定稿主分析人群"])
    _arrow(right, 0.50, 0.526, 0.504)
    _card(right, 0.393, 0.109, f"Onset adjudication  |  Final primary cohort  {final}", "")
    right.plot([0.50, 0.50], [0.389, 0.358], color="#8497A6", lw=0.8, transform=right.transAxes)
    right.plot([0.24, 0.76], [0.358, 0.358], color="#8497A6", lw=0.8, transform=right.transAxes)
    for index, strategy in enumerate(("A", "B")):
        x = 0.24 if index == 0 else 0.76
        _arrow(right, x, 0.358, 0.333)
        branch = right.inset_axes((0.0 if index == 0 else 0.52, 0.04, 0.48, 0.291))
        branch.set_axis_off()
        rows = {key: _count(value) for key, value in _rows(tables, "克隆步骤", occurrence=index)}
        rows_ordered = (
            f"Assigned: {rows['分配至策略']}",
            f"Censored for deviation: {rows['偏离策略后人工删失']}",
            f"Retained and weighted: {rows['保留并获得权重']}",
            f"Unknown outcome: {rows['排除于结局模型的结局未明克隆']}",
            f"In the outcome model: {rows['纳入主结局模型']}",
        )
        branch.add_patch(FancyBboxPatch(
            (0, 0), 1, 1, boxstyle="round,pad=0.,rounding_size=0.028",
            facecolor="#EDF4F7", edgecolor="#CBD8E1", linewidth=0.65,
            transform=branch.transAxes, clip_on=False,
        ))
        branch.text(.05, .85, f"Strategy {strategy}", weight="bold", color=INK, transform=branch.transAxes)
        for row, label in enumerate(rows_ordered):
            branch.text(.05, .68 - row * .127, label, size=7, color=GRAY, transform=branch.transAxes)
    figure.text(.055, .036, "Supp. indicates complementary suppression. Counts <10 are masked. "
                "Each patient in the final cohort was cloned into both strategies.", fontsize=7, color=GRAY)
    figure.text(.055, .021, "ICH, intracerebral hemorrhage. ICU, intensive care unit.", fontsize=7, color=GRAY)
    return figure


def _effect(row):
    if row[1] == "—":
        return None
    point = re.findall(r"-?\d+(?:\.\d+)?", row[1])
    limits = re.findall(r"-?\d+(?:\.\d+)?", row[2])
    if len(point) != 1 or len(limits) != 2:
        raise ValueError("Published risk difference or confidence interval is invalid.")
    effect = tuple(float(value) for value in (*point, *limits))
    if not effect[1] <= effect[0] <= effect[2]:
        raise ValueError("Published risk difference is outside its confidence interval.")
    return effect


def _forest_rows(source):
    primary = _tables(source / "04_primary.md")
    effect = lambda rows: _effect(next(row for row in rows if row[0].startswith("风险差")))
    main = effect(_rows(primary, "指标"))
    s16 = effect(_rows(primary, "指标", occurrence=1))
    sensitivity = _tables(source / "04_sensitivity.md")
    effect_by_key = {}
    for row in _rows(sensitivity, "分析", second="点估计"):
        if row[0].endswith(" · 风险差") or row[4].startswith("不可估计"):
            key = row[0].split(" · ", 1)[0]
            if key in effect_by_key:
                raise ValueError("More than one released effect exists for a sensitivity analysis.")
            effect_by_key[key] = _effect(row)
    effect_by_key["S16"] = s16
    if set(effect_by_key) != set(SENSITIVITY_LABELS):
        raise ValueError("One or more sensitivity analyses is missing from the forest plot source.")

    groups = [("Primary analysis", [("Primary comparison", main)]),
              ("Sensitivity analyses", [(f"{key}  {label}", effect_by_key[key])
                                       for key, label in SENSITIVITY_LABELS.items()])]
    subgroup_rows = defaultdict(list)
    for row in _rows(_tables(source / "04_subgroups.md"), "分析"):
        terms = row[0].split(" · ")
        if terms[-1] != "风险差":
            continue
        source_group, label, _ = terms
        subgroup_rows[source_group].append((label, _effect(row)))
    for key, (title, translated) in SUBGROUP_LABELS.items():
        data = dict(subgroup_rows[key])
        if set(data) != set(translated):
            raise ValueError("A prespecified subgroup is missing from the source report.")
        groups.append((title, [(name, data[label]) for label, name in translated.items()]))
    return groups


def _make_forest(source):
    groups = _forest_rows(source)
    total = sum(len(rows) + 1 for _, rows in groups)
    figure = plt.figure(figsize=(8.6, 0.285 * total + 1.6), facecolor="white")
    figure.text(.049, .965, "Risk difference in the primary outcome", fontsize=13, weight="bold", color=INK)
    matrix = figure.add_axes((.053, .129, .894, .77), frameon=False)
    forest = figure.add_axes((.490, .129, .286, .77), sharey=matrix)
    forest.set_zorder(0)
    forest.patch.set_alpha(0)
    matrix.set_zorder(1)
    matrix.set_axis_off()
    matrix.set_xlim(0, 1)
    matrix.set_ylim(-.50, total - 0.50)

    position = total - 1
    markers = [("D", BLUE), ("o", ORANGE), ("s", GRAY), ("s", GRAY), ("s", GRAY)]
    for (title, group), (marker, color) in zip(groups, markers, strict=True):
        matrix.axhspan(position - .42, position + .42, facecolor="#EAF1F6", edgecolor="none", zorder=0)
        matrix.text(.007, position, title, fontsize=8, color=INK, weight="bold", va="center")
        position -= 1
        for label, effect in group:
            matrix.text(.012, position, label, fontsize=7.65, color=INK, va="center")
            if effect is None:
                matrix.text(.846, position, "not estimable", fontsize=7.4, color=GRAY, style="italic", va="center")
            else:
                point, lower, upper = effect
                forest.errorbar(point, position, xerr=[[point - lower], [upper - point]], marker=marker,
                                color=color, capsize=2, linewidth=1, markersize=4.2, zorder=3)
                label_value = f"{point:.2f} ({lower:.2f}, {upper:.2f})".replace("-", "−")
                matrix.text(.846, position, label_value, fontsize=7.4, color=INK, va="center")
            position -= 1
    matrix.text(.846, total - .07, "RD (95% CI)", color=INK, weight="bold", fontsize=7.8)
    forest.axvline(0, color="#9BA8B1", linewidth=.8, linestyle="--", zorder=1)
    cis = [estimate for _, rows in groups for _, estimate in rows if estimate is not None]
    low = min(0, *(row[1] for row in cis))
    high = max(0, *(row[2] for row in cis))
    margin = (high - low) * .05
    forest.set_xlim(low - margin, high + margin)
    forest.xaxis.set_major_locator(MaxNLocator(nbins=5))
    forest.tick_params(axis="y", left=False, labelleft=False)
    forest.spines["left"].set_visible(False)
    forest.set_xlabel("Risk difference (percentage points)", labelpad=8)
    figure.text(.056, .055, "RD is the standardized risk under Strategy A minus Strategy B. S1 uses a 48-hour deferral.", fontsize=7, color=GRAY)
    figure.text(.056, .039, "Horizontal bars show 95% confidence intervals. S16 uses patient-level bootstrap percentile intervals.", fontsize=7, color=GRAY)
    figure.text(.056, .023, "RASS, Richmond Agitation-Sedation Scale. JH-HLM, Johns Hopkins Highest Level of Mobility. NIHSS, NIH Stroke Scale.",
                fontsize=7, color=GRAY)
    return figure


def _make_cif(source):
    source_rows = _rows(_tables(source / "04_descriptive.md"), "卒中类型", second="护理单元（按新增离床事件合并）")
    panels = ("All patients", "Ischemic stroke", "Intracerebral hemorrhage")
    lines = {
        "All care units": ("All care units", INK, "-", "D"),
        "ICU": ("ICU", BLUE, "-", "o"),
        "Neuro intermediate": ("Neurologic intermediate care", ORANGE, "--", "s"),
        "Neuro stepdown": ("Neurologic step-down care", GREEN, ":", "^"),
    }
    grouped = defaultdict(list)
    for stroke, care, hour, _, _, cumulative in source_rows:
        if stroke not in panels or care not in lines:
            raise ValueError("Unrecognized cumulative incidence stratum.")
        if not hour.isdecimal():
            continue
        # The upstream selector uses exact local risk and event counts before display masking.
        if re.fullmatch(r"\d+(?:\.\d+)?%", cumulative):
            published_value = float(cumulative[:-1]) / 100
            if not 0 <= published_value <= 1:
                raise ValueError("Released cumulative incidence is outside [0, 1].")
        else:
            published_value = math.nan
        grouped[stroke, care].append((int(hour), published_value))

    figure, axes = plt.subplots(1, 3, figsize=(7.6, 3.35), sharex=True, sharey=True)
    figure.subplots_adjust(left=.12, right=.978, bottom=.30, top=.855, wspace=.145)
    figure.text(.12, .943, "Cumulative incidence of first recorded out-of-bed activity",
                color=INK, weight="bold", fontsize=11.3)
    maximum_hour = max((hour for records in grouped.values() for hour, value in records if math.isfinite(value)), default=0)
    used = set()
    for index, (axis, panel) in enumerate(zip(axes, panels, strict=True)):
        axis.set_title(panel, loc="left", weight="bold", color=INK, pad=7)
        axis.grid(axis="y", color="#D9E2E9", lw=.65)
        axis.set_axisbelow(True)
        axis.set(ylim=(0, 1), xlim=(0, maximum_hour + 3), yticks=(0, .25, .5, .75, 1))
        axis.set_xticks([hour for hour in (0, 48, 96, 144, 192, 240) if hour <= maximum_hour])
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for care in lines:
            records = sorted(grouped.get((panel, care), []))
            if not any(math.isfinite(value) for _, value in records):
                continue
            _, color, linestyle, marker = lines[care]
            axis.plot(*zip(*records, strict=True), color=color, linestyle=linestyle, marker=marker,
                      linewidth=1.35, markersize=3)
            used.add(care)
        if index == 0:
            axis.set_ylabel("Cumulative incidence")
    figure.supxlabel("Hours after time zero", y=.214, fontsize=8)
    keys = [key for key in lines if key in used]
    handles = [Line2D([], [], color=lines[key][1], linestyle=lines[key][2],
                      marker=lines[key][3], linewidth=1.35, markersize=3) for key in keys]
    figure.legend(handles, [lines[key][0] for key in keys], ncol=4, frameon=False,
                  loc="lower center", bbox_to_anchor=(.525, .119), fontsize=7.25,
                  columnspacing=1.2, handlelength=2)
    figure.text(.12, .055, "ICU transfer and death are competing events. Intervals are combined until both the risk set and the new first-event count meet the display threshold.",
                fontsize=7, color=GRAY)
    return figure


def _export(figure, basename, dpi):
    figure.canvas.draw()
    figure.savefig(basename.with_suffix(".png"), dpi=dpi, facecolor="white")
    figure.savefig(basename.with_suffix(".pdf"), metadata={"Creator": "Matplotlib", "CreationDate": None})


def build_main_figures(source: Path, destination: Path, dpi: int):
    """Write the three main figures in PNG and PDF, using aggregate reports only."""
    destination.mkdir(parents=True, exist_ok=True)
    builders = (
        ("figure_1_target_record_flow", _make_flow),
        ("figure_2_risk_difference_forest", _make_forest),
        ("figure_3_first_mobilization_cif", _make_cif),
    )
    with plt.rc_context(STYLE):
        for name, builder in builders:
            figure = builder(source)
            try:
                _export(figure, destination / name, dpi)
            finally:
                plt.close(figure)

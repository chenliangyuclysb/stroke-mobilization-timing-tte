"""Format the manuscript supplements from approved study aggregates."""

import csv
from pathlib import Path


SCENARIOS = {
    "S1": "Strategy A versus B-48",
    "S2": "Censor at ICU transfer and weight for censoring",
    "S3": "Allow delay at assessment nodes with unknown eligibility",
    "S4": "Strict RASS rule",
    "S5": "Assign unknown discharge destinations to the adverse category",
    "S6": "Assign unknown discharge destinations to the nonadverse category",
    "S7": "Exclude monitoring-only admissions after reperfusion therapy",
    "S8": "Exclude transfers from another hospital",
    "S9": "Restrict to ICUs",
    "S10": "Define out-of-bed activity as JH-HLM ≥3",
    "S11": "Define out-of-bed activity as JH-HLM ≥5",
    "S12": "Move the out-of-bed time to the prior JH-HLM record",
    "S13a": "Use untruncated within-strategy weights",
    "S13b": "Truncate within-strategy weights at the 5th and 95th percentiles",
    "S14": "Multiple imputation by chained equations and Rubin's rules",
    "S15": "Adjust for admission NIHSS in ischemic stroke with recorded NIHSS",
    "S16": "Use penalized models and patient-level bootstrap",
}

MEASURES = {
    "策略 A 标准化风险": "Strategy A standardized risk",
    "策略 B 标准化风险": "Strategy B standardized risk",
    "风险差": "Risk difference (percentage points)",
    "风险差（A − B）": "Risk difference (percentage points)",
    "风险比": "Risk ratio",
    "风险比（A / B）": "Risk ratio",
}
MISSING_VALUE = "—"
NOT_REPORTED = "Not reported"
SUPPRESSED = "Suppressed"
BALANCE_LIMIT = 0.10

COVARIATES = {
    "all": "Total patients",
    "age_at_admission": "Age at admission, y",
    "gcs": "Glasgow Coma Scale (GCS) total",
    "gcs_eye": "GCS eye score",
    "gcs_motor": "GCS motor score",
    "gcs_verbal": "GCS verbal score",
    "rass": "RASS score",
    "rass_eye_score": "Eye score substituted for RASS",
    "map": "Mean arterial pressure, mm Hg",
    "hr": "Heart rate, beats/min",
    "spo2": "Oxygen saturation, %",
    "rr": "Respiratory rate, breaths/min",
    "fio2": "Fraction of inspired oxygen",
    "peep": "PEEP, cm H₂O",
    "limb_strength_min": "Minimum limb strength",
    "elixhauser_vw": "Elixhauser–van Walraven score",
    "stroke_type": "Stroke type",
    "gender": "Sex",
    "race_group": "Recorded race or ethnicity",
    "insurance": "Insurance",
    "marital_status": "Marital status",
    "language": "Recorded language",
    "admission_location": "Admission source",
    "careunit_group": "Care-unit group",
    "admission_to_t0_hours": "Admission to time zero, h",
    "gcs_verbal_ett": "Endotracheal tube on GCS assessment",
    "rass_fallback_used": "Eye score used in place of RASS",
    "cam_icu_positive": "Positive CAM-ICU",
    "icp_monitored": "Intracranial pressure monitoring",
    "invasive_ventilation": "Invasive ventilation",
    "vasopressor": "Vasopressor use",
    "evd_in_place": "External ventricular drain in place",
    "evd_state": "External ventricular drain status",
    "pt_consult": "Physical therapy consult",
    "ot_consult": "Occupational therapy consult",
    "dnr_dni": "DNR/DNI",
    "thrombolysis_in_hospital": "Thrombolysis at index hospital",
    "thrombolysis_outside": "Thrombolysis at referring hospital",
    "thrombectomy": "Thrombectomy",
    "outside_hospital_transfer": "Interhospital transfer",
    "ich_ivh": "Intraventricular hemorrhage",
    "ich_infratentorial": "Infratentorial hemorrhage",
    "prior_support_discharge": "Prior discharge to a supported setting",
    "charlson_dementia": "Dementia (Charlson definition)",
    "gcs_eye_category": "GCS eye score category",
    "cam_icu_status": "CAM-ICU status",
    "dnr_dni_status": "Resuscitation status",
}

SUBGROUPS = {
    "卒中类型": "Stroke type",
    "年龄": "Age",
    "护理单元": "Care-unit group",
    "缺血性卒中": "Ischemic stroke",
    "脑出血": "Intracerebral hemorrhage",
    "<75 岁": "<75 y",
    "≥75 岁": "≥75 y",
    "真 ICU": "ICU",
    "神经中间护理": "Neuro intermediate care",
    "神经过渡护理": "Neuro step-down care",
}


def _markdown_tables(source):
    table = []
    for line in source.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("|"):
            cells = tuple(cell.strip() for cell in line.strip().strip("|").split("|"))
            if not all(set(cell) <= {"-", ":", " "} for cell in cells):
                table.append(cells)
        elif table:
            yield table
            table = []
    if table:
        yield table


def _find_table(source, heading):
    matches = [table[1:] for table in _markdown_tables(source) if table[0][0] == heading]
    if len(matches) != 1:
        raise ValueError(f"Expected one aggregate table in {source.name}")
    return matches[0]


def _csv_rows(source, name):
    with (source / name).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _write_table(destination, stem, title, columns, rows, notes=()):
    with (destination / f"{stem}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)

    def markdown_row(row):
        return "| " + " | ".join(str(cell).replace("|", r"\|") for cell in row) + " |"

    lines = [f"# {title}", "", markdown_row(columns), markdown_row(["---"] * len(columns))]
    lines.extend(markdown_row(row) for row in rows)
    for note in notes:
        lines.extend(["", note])
    (destination / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _count(cell):
    if cell == "已遮盖":
        return SUPPRESSED
    if cell.isdigit() and int(cell) < 10:
        return "<10"
    return cell or MISSING_VALUE


def _limited(cell):
    return _count(cell) in {"<10", SUPPRESSED}


def _effect(cell):
    return cell.replace(" 个百分点", "").replace(" 至 ", " to ")


def _gate(cell):
    if cell.startswith("不适用"):
        return "Not applicable (weights held fixed)"
    if cell == "通过" or cell.startswith("通过（"):
        return "Passed"
    if cell.startswith("未通过"):
        return "Failed"
    raise ValueError("Unrecognized design-gate status")


def _method(cell):
    return {
        "A 组 Firth／B 组原模型": "Firth model for A; original model for B",
        "S16 惩罚权重 × 惩罚稳定化转出权重，乘积截断": "Penalized strategy and stabilized transfer weights, truncated after multiplication",
        "沿用主分析": "Main-analysis weights",
        "S16 惩罚权重": "S16 penalized weights",
        "Firth logistic，沿用原权重，患者聚类三明治": "Weighted Firth logistic regression, patient-clustered sandwich variance",
        "加权 logistic，患者聚类三明治": "Weighted logistic regression, patient-clustered sandwich variance",
        "患者聚类三明治，Rubin 合并": "Patient-clustered sandwich variance with Rubin pooling",
        "—": "Not applicable",
    }[cell]


def _status(cell):
    return "Estimable" if cell == "可估计" else "Not estimable (design gate failed; descriptive only)"


def _sensitivity(source, destination):
    input_file = source / "04_sensitivity.md"
    diagnostic = next(table[1:] for table in _markdown_tables(input_file) if table[0][4:5] == ("A 组 Kish ESS 比例",))
    estimates = next(table[1:] for table in _markdown_tables(input_file) if table[0][1:3] == ("点估计", "95% CI"))
    effects = {}
    for label, estimate, interval, *_ in estimates:
        parts = label.split(" · ")
        if len(parts) == 3:
            effects[(parts[0], MEASURES[parts[-1]])] = (_effect(estimate), _effect(interval))

    primary = source / "04_primary.md"
    s16 = next(table[1:] for table in _markdown_tables(primary) if table[0][1:2] == ("S16 点估计",))
    for measure, estimate, interval in s16:
        effects[("S16", MEASURES[measure])] = (_effect(estimate), _effect(interval))

    measurements = tuple(dict.fromkeys(MEASURES.values()))
    rows = []
    for label, _, _, gate, ess_a, ess_b, max_smd, weight_method, outcome_method, status in diagnostic:
        key = label.split(" · ", 1)[0]
        cells = [value for measure in measurements for value in effects.get((key, measure), (MISSING_VALUE,) * 2)]
        rows.append((key, SCENARIOS[key], _gate(gate), ess_a, ess_b, max_smd,
                     _method(weight_method), _method(outcome_method), _status(status), *cells))
    cells = [value for measure in measurements for value in effects[("S16", measure)]]
    rows.append(("S16", SCENARIOS["S16"], NOT_REPORTED, NOT_REPORTED, NOT_REPORTED, NOT_REPORTED,
                 "Firth model for A; Jeffreys-penalized complementary log-log model for B",
                 "Firth logistic regression, 500 valid patient-level bootstrap replicates",
                 "Estimable", *cells))
    base = ("Analysis", "Definition", "Design gate", "A Kish ESS ratio", "B Kish ESS ratio", "Maximum absolute SMD",
            "Weight model", "Outcome model and inference", "Estimation status")
    columns = (*base, *(name for measure in measurements for name in (measure, f"{measure} 95% CI")))
    _write_table(destination, "table_s1_sensitivity", "Supplementary Table S1. Sensitivity analyses", columns, rows, (
        "Re-estimated weights pass the design gate when both Kish effective sample sizes (ESS) are at least 50% of the respective uncensored clone counts and maximum absolute standardized mean difference (SMD) is at most 0.20.",
        "S14 reports the minimum ESS ratio for each strategy and the maximum absolute SMD across imputations. S16 confidence intervals are patient-level bootstrap percentile intervals. ESS ratios and SMD for S16 were not reported in the archived analysis.",
    ))


def _subgroups(source, destination):
    input_file = source / "04_subgroups.md"
    effects = _find_table(input_file, "分析")
    intersections = _find_table(input_file, "交互项")
    rows = []
    for label, rd, ci, method, status in effects:
        subgroup, level, _ = label.split(" · ")
        rows.append((SUBGROUPS[subgroup], SUBGROUPS[level], _effect(rd), _effect(ci), MISSING_VALUE,
                     _method(method), _status(status)))
    for group, value, method in intersections:
        rows.append((SUBGROUPS[group], "Interaction test", MISSING_VALUE, MISSING_VALUE, value,
                     "Patient-clustered Wald test", "Estimated" if value != MISSING_VALUE else "Not estimable"))
    _write_table(destination, "table_s2_subgroups_interaction", "Supplementary Table S2. Subgroup analyses and interaction tests",
                 ("Subgroup variable", "Level or test", "Risk difference (percentage points)", "95% CI (percentage points)",
                  "Interaction P value", "Method", "Status"), rows,
                 ("Risk differences are standardized within subgroups. Interaction tests are Wald tests of strategy-by-subgroup terms.",))


def _design_sources(source, kind):
    for rule in ("d19", "d24"):
        for row in _csv_rows(source, f"03_{rule}_{kind}.csv"):
            yield ("Primary cohort" if row["era_role"] == "primary" else
                   "Temporal replication before support restriction" if rule == "d19" else
                   "Temporal replication after support restriction", rule.upper(), row)


def _design_diagnostics(source, destination):
    stages = {}
    for cohort, rule, row in _design_sources(source, "positivity"):
        # The two B windows share the same published 24-hour activity propensity.
        key = cohort, rule, row["quintile"]
        parts = row["early_oob"], row["without_recorded_early_oob"], row["both_present"]
        if key in stages and stages[key] != parts:
            raise ValueError("Conflicting propensity rows for the same quintile")
        stages[key] = parts

    protected = {}
    for cohort, rule, quintile in stages:
        if any(_limited(count) for count in stages[cohort, rule, quintile][:2]):
            protected.setdefault((cohort, rule), []).append(quintile)
    for key, values in protected.items():
        # Hide a second quintile if an arm total could identify a sole suppressed cell.
        if len(values) == 1:
            values.append(next(quintile for cohort, rule, quintile in stages
                               if (cohort, rule) == key and quintile not in values))
    positivity = []
    for (cohort, rule, quintile), (early, other, both) in stages.items():
        cells = [_count(early), _count(other)]
        if quintile in protected.get((cohort, rule), ()):
            cells = [cell if _limited(cell) else SUPPRESSED for cell in cells]
        visibility = SUPPRESSED if any(_limited(cell) for cell in cells) else {"是": "Yes", "否": "No"}[both]
        positivity.append((cohort, rule, quintile, *cells, visibility))
    _write_table(destination, "table_s3a_positivity", "Supplementary Table S3a. Positivity by propensity-score quintile",
                 ("Cohort", "Design", "Quintile", "Recorded out of bed within 24 h", "No out-of-bed record within 24 h",
                  "Both groups present"), positivity,
                 ("The archived B-24 and B-48 comparisons share this 24-hour propensity score. Companion values are suppressed where totals could reveal a small cell.",))

    ess = [(cohort, rule, row["delay_hours"], row["arm"], row["hours_after_t0"], _count(row["retained"]), row["kish_ess"],
            row["ess_ratio"], _gate(row["criterion"]))
           for cohort, rule, row in _design_sources(source, "ess")]
    _write_table(destination, "table_s3b_effective_sample_size", "Supplementary Table S3b. Effective sample size",
                 ("Cohort", "Design", "Strategy B window (h)", "Strategy", "Weight evaluation time (h)",
                  "Uncensored clones", "Kish ESS", "Kish ESS / uncensored clones", "ESS criterion"), ess,
                 ("Kish ESS is reported at the end of each strategy's own window.",))

    weights = [(cohort, rule, row["delay_hours"], row["arm"], row["stage"].capitalize(), _count(row["retained"]),
                *(row[key] for key in ("min", "p01", "median", "p99", "max")))
               for cohort, rule, row in _design_sources(source, "weights")]
    _write_table(destination, "table_s3c_weight_distribution", "Supplementary Table S3c. Distribution of stabilized weights",
                 ("Cohort", "Design", "Strategy B window (h)", "Strategy", "Stage relative to truncation",
                  "Uncensored clones", "Minimum", "1st percentile", "Median", "99th percentile", "Maximum"), weights,
                 ("The archived distribution summaries report stabilized censoring weights before and after truncation separately within each strategy.",))


LEVELS = {
    "M": "Male", "F": "Female", "True": "Yes", "False": "No",
    "ischemic": "Ischemic stroke", "ich": "Intracerebral hemorrhage",
    "white": "White", "black": "Black", "hispanic": "Hispanic",
    "unknown": "Unknown", "missing": "Missing", "none": "None",
    "MARRIED": "Married", "SINGLE": "Single", "DIVORCED": "Divorced", "WIDOWED": "Widowed",
    "TRANSFER FROM HOSPITAL": "Hospital transfer", "PHYSICIAN REFERRAL": "Physician referral",
    "WALK-IN/SELF REFERRAL": "Walk-in or self-referral",
    "neuro_intermediate": "Neuro intermediate care", "true_icu": "ICU",
    "at_least_48": "≥48", "not_assessed": "Not assessed",
    "negative": "Negative", "positive": "Positive", "not_recorded": "Not recorded",
    "full_code": "Full code", "dnr_dni": "DNR/DNI", "observed": "Observed",
    "all": "All", "其他(<10)": "Other (rare levels pooled)",
}


def _replication(source, destination):
    support = {row["measure"]: row["value"] for row in _csv_rows(source, "03_d24_support.csv")}
    categorical_names = {
        "full_d18": "Eligible selected replication cohort (D18)",
        "retained": "Patients retained after common-support restriction",
        "excluded_any": "Patients excluded by common-support restriction",
        "below_lower": "Patients below the lower support bound",
        "above_upper": "Patients above the upper support bound",
        "below_and_above": "Patients outside both bounds",
        "retained_early_oob": "Retained patients with out-of-bed activity recorded within 24 h",
        "retained_without_recorded_early_oob": "Retained patients with no out-of-bed record within 24 h",
    }
    rows = [
        ("Common support", "Lower propensity bound", support["lower_early_min"], MISSING_VALUE),
        ("Common support", "Upper propensity bound", support["upper_non_early_max"], MISSING_VALUE),
        *(("Cohort", description,
           SUPPRESSED if key == "above_upper" and _limited(support["below_and_above"]) else _count(support[key]), MISSING_VALUE)
          for key, description in categorical_names.items()),
    ]
    for record in _csv_rows(source, "03_d24_adherence.csv"):
        rows.append(("Strategy adherence", f"Uncensored strategy {record['arm']} clones", _count(record["retained"]),
                     record["delay_hours"]))
    for record in _csv_rows(source, "03_d24_decision.csv"):
        window = record["comparison_delay_hours"]
        if record["status"] != "descriptive_only":
            raise ValueError("Unexpected temporal replication evaluation status")
        if window == "overall":
            rows.append(("Interpretation", "Outcome effect", "Descriptive analysis only", MISSING_VALUE))
        else:
            text = record["criteria_or_reason"].rsplit(" ", 1)[-1]
            rows.append(("Design diagnostics", "Positivity and effective sample size", "Passed", window))
            rows.append(("Design diagnostics", "Covariate above the balance stopping threshold",
                         COVARIATES[text], window))
    _write_table(destination, "table_s4a_temporal_replication_design",
                 "Supplementary Table S4a. Temporal replication cohort and design checks",
                 ("Section", "Measure", "Value", "Strategy B window (h)"), rows,
                 ("The lower support bound was the minimum estimated propensity among those with activity recorded within 24 h. The upper bound was the maximum among those without a record. The published design evaluation did not proceed to an outcome effect estimate.",
                  "Suppressed values protect cells below 10 from recovery by subtraction."))

    baseline = []
    for group, name in (("Retained", "03_d24_retained_baseline.csv"), ("Excluded", "03_d24_excluded_baseline.csv")):
        cells = _csv_rows(source, name)
        by_covariate = {}
        for index, row in enumerate(cells):
            if row["type"] == "categorical":
                by_covariate.setdefault(row["covariate"], []).append(index)
        companion = set()
        for indexes in by_covariate.values():
            suppressed = [index for index in indexes if _limited(cells[index]["n"])]
            visible = [index for index in indexes if cells[index]["n"].isdigit() and not _limited(cells[index]["n"])]
            if len(suppressed) == 1 and visible:
                companion.add(max(visible, key=lambda index: int(cells[index]["n"])))
        for index, row in enumerate(cells):
            n, missing = _count(row["n"]), _count(row["missing"])
            quartiles = tuple(row[key] or MISSING_VALUE for key in ("q1", "median", "q3"))
            if row["type"] == "continuous":
                if _limited(n):
                    missing, quartiles = SUPPRESSED, (MISSING_VALUE,) * 3
                elif _limited(missing):
                    n = SUPPRESSED
            if index in companion:
                n = SUPPRESSED
            baseline.append((group, row["type"].capitalize(), COVARIATES[row["covariate"]],
                             LEVELS.get(row["level"], row["level"]), n, missing, *quartiles))
    _write_table(destination, "table_s4b_temporal_replication_baseline",
                 "Supplementary Table S4b. Temporal replication baseline characteristics",
                 ("Common-support status", "Data type", "Characteristic", "Level", "Patients", "Missing patients",
                  "First quartile", "Median", "Third quartile"), baseline,
                 ("Continuous summaries are based on available cases. Rare categorical levels were pooled in the archived report. An additional cell may be suppressed to prevent recovering a small cell from the total.",))


def _save_figure(figure, destination, stem, dpi):
    figure.savefig(destination / f"{stem}.png", dpi=dpi, facecolor="white")
    figure.savefig(destination / f"{stem}.pdf", dpi=dpi, facecolor="white")


def _love_plot(source, destination, dpi, plt):
    rows = [row for row in _csv_rows(source, "03_d19_smd.csv")
            if row["era_role"] == "primary" and row["delay_hours"] == "24"]
    if len(rows) < 2:
        raise ValueError("Missing archived D19 balance rows")
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 7.35), layout="constrained", sharex=True)
    try:
        figure.get_layout_engine().set(rect=(0.008, 0.073, 0.984, 0.922))
        figure.suptitle("Covariate balance after weighting", x=0.02, ha="left", fontweight="bold")
        midpoint = (len(rows) + 1) // 2
        for ax, chunk in zip(axes, (rows[:midpoint], rows[midpoint:]), strict=True):
            selected = [float(row["abs_smd"]) for row in chunk]
            ax.axvline(BALANCE_LIMIT, color="#686F79", lw=1.0, ls="--")
            ax.scatter(selected, range(len(chunk)), color="#0072B2", s=19, marker="o", zorder=3)
            ax.set_yticks(range(len(chunk)), [COVARIATES[row["variable"]] for row in chunk])
            ax.invert_yaxis()
            ax.grid(axis="x", color="#DCE1E5", lw=0.6)
            ax.set_xlim(-0.004, 0.126)
            ax.set_xticks((0.0, 0.05, 0.10))
            ax.tick_params(axis="both", length=2.5)
            ax.spines[["top", "right"]].set_visible(False)
        figure.text(0.5, 0.039, "Absolute standardized mean difference (SMD)",
                    ha="center", va="bottom", fontsize=8.5)
        figure.text(0.025, 0.012, "Primary cohort, A vs B-24 h. Before-weighting SMDs were not reported.",
                    fontsize=7.3, color="#313740", va="bottom")
        _save_figure(figure, destination, "figure_s1_love_plot", dpi)
    finally:
        plt.close(figure)


def _propensity_overlap(source, destination, dpi, plt):
    files = ("03_d19_positivity_primary_b24.png", "03_d24_positivity_replication_b24.png")
    figure, axes = plt.subplots(2, 1, figsize=(7.2, 8.65), layout="constrained")
    try:
        figure.get_layout_engine().set(rect=(0.008, 0.033, 0.984, 0.96))
        for ax, label, name in zip(axes, ("A", "B"), files, strict=True):
            ax.imshow(plt.imread(source / "figures" / name), interpolation="nearest")
            ax.set_axis_off()
            ax.text(0.015, 0.988, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
        figure.text(0.025, 0.012, "A, primary cohort. B, temporal replication after common-support restriction.",
                    fontsize=7.3, color="#313740", va="bottom")
        _save_figure(figure, destination, "figure_s2_propensity_overlap", dpi)
    finally:
        plt.close(figure)


def _weight_distribution(source, destination, dpi, plt):
    indexed = {(row["arm"], row["stage"]): row for row in _csv_rows(source, "03_d19_weights.csv")
               if row["era_role"] == "primary" and row["delay_hours"] == "24"}
    sequence = (("A", "before"), ("A", "after"), ("B", "before"), ("B", "after"))
    figure, ax = plt.subplots(figsize=(7.2, 3.25), layout="constrained")
    try:
        figure.get_layout_engine().set(rect=(0.008, 0.11, 0.984, 0.88))
        colors = {"A": "#0072B2", "B": "#D55E00"}
        markers = {"before": "o", "after": "s"}
        for position, (arm, stage) in enumerate(sequence):
            row = indexed[arm, stage]
            low, p01, median, p99, high = [float(row[key]) for key in ("min", "p01", "median", "p99", "max")]
            color = colors[arm]
            ax.hlines(position, low, high, color=color, lw=1.0, alpha=0.85)
            ax.hlines(position, p01, p99, color=color, lw=5.0)
            ax.scatter(median, position, marker=markers[stage], color="white", edgecolor=color, s=36, zorder=3)
        ax.set(title="Stabilized censoring weights",
               xlabel="Weight on logarithmic scale", xscale="log")
        ax.title.set_fontweight("bold")
        ax.set_yticks(range(len(sequence)), [f"Strategy {arm}, {stage} truncation" for arm, stage in sequence])
        ax.invert_yaxis()
        ax.set_xticks((0.5, 1, 2, 4, 8), ("0.5", "1", "2", "4", "8"))
        ax.set_xlim(0.45, 8.3)
        ax.minorticks_off()
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#DCE1E5", lw=0.65)
        ax.spines[["left", "top", "right"]].set_visible(False)
        figure.text(0.025, 0.023, "Thin line, minimum–maximum. Thick line, 1st–99th percentile. Marker, median.",
                    fontsize=7.3, color="#313740", va="bottom")
        _save_figure(figure, destination, "figure_s3_weight_distribution", dpi)
    finally:
        plt.close(figure)


def build_supplement(source: Path, destination: Path, dpi: int):
    """Reformat approved tables and plots using the aggregate directory only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.mkdir(parents=True, exist_ok=True)
    _sensitivity(source, destination)
    _subgroups(source, destination)
    _design_diagnostics(source, destination)
    _replication(source, destination)
    styling = {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.3,
        "figure.titlesize": 11,
        "figure.labelsize": 8.5,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(styling):
        _love_plot(source, destination, dpi, plt)
        _propensity_overlap(source, destination, dpi, plt)
        _weight_distribution(source, destination, dpi, plt)

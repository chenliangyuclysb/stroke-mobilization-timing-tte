"""D15 covariate encodings and blinded aggregate diagnostics."""

import numpy as np
import pandas as pd

from task03_common import StepError


MISSING = "missing"
OTHER = "other"
EXTRA_FIELDS = (
    "premorbid_walk", "premorbid_adl", "cam_icu_status", "dnr_dni_status",
    "prior_invasive_ventilation", "prior_vasopressor", "prior_evd",
)
CORE_NUMERIC = ("age_at_admission", "elixhauser_vw")
CORE_BASELINE = (
    "stroke_type", "gcs_motor_group", "limb_strength_group", "invasive_ventilation", "vasopressor",
    "rass_or_eye_group", "careunit_group", "admission_to_t0_hours", "prior_pt_or_ot", "thrombectomy",
    "any_thrombolysis", "outside_hospital_transfer", "dnr_dni_group",
)
CORE_TIME_VARYING = ("tv_invasive_ventilation", "tv_gcs_motor_group", "tv_rass_or_eye_group", "tv_node_status")
STRATA = ("invasive_ventilation", "vasopressor", "careunit_group", "stroke_type", "gcs_motor_group",
          "rass_or_eye_group", "thrombolysis_monitoring_only")


def level_strings(series):
    return series.astype("string").fillna(MISSING)


def bounded_levels(series, bounds):
    numeric = pd.to_numeric(series, errors="coerce")
    result = pd.Series(pd.NA, index=series.index, dtype="string")
    for label, (low, high) in bounds.items():
        result.loc[numeric.between(low, high)] = label
    return result


def motor_groups(series, settings):
    return bounded_levels(series, settings["motor_bins"])


def rass_groups(rass, eye_used, settings):
    result = bounded_levels(rass, settings["rass_bins"])
    fallback = rass.isna() & eye_used.eq(True).fillna(False)
    return result.mask(fallback, "eye_substitute")


def binary_series(series):
    return series.astype("boolean")


def baseline_groups(raw, settings):
    groups = raw.copy()
    groups["gcs_motor_group"] = motor_groups(raw["gcs_motor"], settings)
    groups["limb_strength_group"] = bounded_levels(raw["limb_strength_min"], settings["strength_bins"])
    groups["rass_or_eye_group"] = rass_groups(raw["rass"], raw["rass_fallback_used"], settings)
    groups["prior_pt_or_ot"] = binary_series(raw["pt_consult"]) | binary_series(raw["ot_consult"])
    groups["any_thrombolysis"] = binary_series(raw["thrombolysis_in_hospital"]) | binary_series(raw["thrombolysis_outside"])
    groups["dnr_dni_group"] = raw["dnr_dni_status"].astype("string").where(
        raw["dnr_dni_status"].isin(["full_code", "dnr_dni", "not_recorded"])
    )
    groups["thrombolysis_monitoring_only"] = (
        groups["any_thrombolysis"] & ~binary_series(raw["thrombectomy"])
        & ~binary_series(raw["prior_invasive_ventilation"]) & ~binary_series(raw["prior_vasopressor"])
        & ~binary_series(raw["prior_evd"])
    )
    return groups


def support_variables(baseline, risk_rows, settings):
    out = risk_rows.merge(baseline[[*CORE_NUMERIC, *CORE_BASELINE]], left_on="stay_id", right_index=True,
                          how="left", validate="one_to_one")
    out["tv_gcs_motor_group"] = motor_groups(out["tv_gcs_motor"], settings)
    out["tv_rass_or_eye_group"] = rass_groups(out["tv_rass"], out["tv_rass_fallback_used"], settings)
    out["tv_node_status"] = out["tv_stability_status"].astype("string")
    unapproved = out["tv_node_status"].notna() & ~out["tv_node_status"].isin(settings["node_levels"])
    return out, bool(unapproved.any())


def combine_ordinal_levels(values, groups, threshold):
    counts = values.value_counts()
    cells = [([group], int(counts[group])) for group in groups if group in counts]
    while len(cells) > 1:
        candidates = [(count, i) for i, (_, count) in enumerate(cells) if count < threshold]
        if not candidates:
            break
        _, index = min(candidates)
        neighbors = [i for i in (index - 1, index + 1) if 0 <= i < len(cells)]
        adjacent = min(neighbors, key=lambda i: (-cells[i][1], i))
        start, end = sorted((index, adjacent))
        merged = cells[start][0] + cells[end][0]
        cells[start:end + 1] = [(merged, cells[start][1] + cells[end][1])]
    mapping = {group: " + ".join(names) for names, _ in cells for group in names}
    result = values.map(mapping).fillna(values)
    unranked = [level for level, count in counts.items() if level not in groups and count < threshold]
    return result.mask(values.isin(unranked), OTHER)


def pool_categories(data, settings, time_groups):
    result = data.copy()
    threshold = settings["minimum_level_count"]
    ordered = {
        "gcs_motor_group": tuple(settings["motor_bins"]),
        "tv_gcs_motor_group": tuple(settings["motor_bins"]),
        "limb_strength_group": tuple(settings["strength_bins"]),
        "rass_or_eye_group": tuple(settings["rass_bins"]),
        "tv_rass_or_eye_group": tuple(settings["rass_bins"]),
        "admission_to_t0_hours": tuple(map(str, time_groups[:2])) + (f"at_least_{time_groups[-1]}",),
    }
    for name in (*CORE_BASELINE, *CORE_TIME_VARYING):
        values = level_strings(result[name])
        if name in ordered:
            result[name] = combine_ordinal_levels(values, ordered[name], threshold)
        else:
            count = values.value_counts()
            result[name] = values.mask(values.isin(count.index[count < threshold]), OTHER)
    return result


def counted_levels(series, response, minimum, max_chars):
    levels = level_strings(series).reset_index(drop=True)
    counts = pd.DataFrame({"level": levels, "response": np.asarray(response, dtype=bool)}).groupby("level")["response"].agg(["size", "sum"])
    rows = []
    rare = counts.loc[counts["size"] < minimum]
    for value, row in counts.loc[counts["size"] >= minimum].iterrows():
        n, k = int(row["size"]), int(row["sum"])
        separation = "none_responded" if k == 0 else "all_responded" if k == n else "mixed"
        label = " ".join(str(value).split())[:max_chars]
        rows.append((label, n, k, separation))
    if len(rare):
        pattern = "rare_levels_pooled"
        if rare["sum"].eq(0).any():
            pattern += "+includes_none_responded"
        if rare["sum"].eq(rare["size"]).any():
            pattern += "+includes_all_responded"
        rows.append((f"其他(<{minimum})", int(rare["size"].sum()), int(rare["sum"].sum()), pattern))
    return rows


def separation_rows(ctx, role, data, variables, response, version):
    minimum, max_chars = (ctx.config["privacy"][key] for key in ("min_cell", "max_value_chars"))
    n, k = len(data), int(np.sum(response))
    output = [(role, version, "risk_set", "all", ctx.mask(n), ctx.mask(k), ctx.mask(n - k), "")]
    for variable in variables:
        if variable not in data:
            raise StepError("D15 风险集分离诊断缺少已配置的协变量。")
        for level, total, respondents, pattern in counted_levels(data[variable], response, minimum, max_chars):
            output.append((role, version, variable, level, ctx.mask(total), ctx.mask(respondents),
                           ctx.mask(total - respondents), pattern))
    return output


def stratification_rows(ctx, role, baseline):
    minimum, max_chars = (ctx.config["privacy"][key] for key in ("min_cell", "max_value_chars"))
    early = baseline["first_oob_time"].le(baseline["a_end"])
    return [
        (role, variable, level, ctx.mask(total), ctx.mask(n), ctx.mask(total - n))
        for variable in STRATA
        for level, total, n, _ in counted_levels(baseline[variable], early, minimum, max_chars)
    ]

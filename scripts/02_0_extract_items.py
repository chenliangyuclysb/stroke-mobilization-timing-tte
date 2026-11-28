"""Materialize TASK_02's scoped local inputs and publish masked diagnostics."""

from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
import re
from time import monotonic

from task02_cohort import ELIGIBLE_ERA_ROLES, ERA_ROLE_LABELS, cohort_aggregates
from task02_common import StepError, run_step, sql_identifier, sql_literal


csv_tools = import_module("01b_to_parquet")


def raw_relation(ctx, module, table, needed):
    source = ctx.raw(module, table)
    if not source.is_file():
        raise StepError(f"2.0 缺少已校验的 {module}.{table} 原始压缩表。")
    settings = ctx.config["task_01"]["conversion"]["csv"]
    settings = settings | settings.get("module_options", {}).get(module, {})
    columns = csv_tools.csv_columns(source, settings)
    if set(needed).difference(columns):
        raise StepError(f"{module}.{table} 的必要字段与源表不一致。")
    overrides = settings["column_types"] | settings.get("table_column_types", {}).get(
        f"{module}.{table}", {}
    )
    types = {column: overrides.get(column, settings["default_type"]) for column in columns}
    return csv_tools.csv_relation(source, types, settings)


def item_map(ctx, db):
    items = ctx.config["items"]
    exposure = ctx.config["exposure"]
    chart_ids = {
        "jhhlm": exposure["jhhlm_itemids"],
        "mobility_goal": [exposure["mobility_goal_itemid"]],
        "code_status": [items["code_status"]["itemid"]],
        "gcs": items["gcs"],
        "rass": [items["rass"]],
        "strength": items["strength"],
        "cam_icu": items["cam_icu"],
        **{f"neuro_drain_{kind}": [itemid] for kind, itemid in items["neuro_drain"].items()},
        **{f"neuro_drain_{kind}_2": [itemid] for kind, itemid in items["neuro_drain_2"].items()},
    }
    procedure_ids = {
        "evd_procedure": items["evd_procedure"],
        "lumbar_drain_procedure": items["lumbar_drain_procedure"],
    }
    chart_labels = ctx.task["chart_labels"] | {"icp": [items["icp_numeric_label"]]}
    if set(chart_ids).intersection(chart_labels):
        raise StepError("2.0 的图表角色同时指定了 itemid 与标签。")

    ctx.bind_parquet(db, "source_d_items", ctx.parquet("icu", "d_items"))
    ids = [int(value) for mapping in (chart_ids, procedure_ids) for values in mapping.values() for value in values]
    labels = sorted({label.strip().lower() for values in chart_labels.values() for label in values})
    id_marks = ", ".join("?" for _ in ids)
    label_marks = ", ".join("?" for _ in labels)
    rows = db.execute(
        f"""
        SELECT itemid, label, linksto, param_type, unitname
        FROM source_d_items
        WHERE itemid IN ({id_marks}) OR lower(trim(label)) IN ({label_marks})
        """,
        ids + labels,
    ).fetchall()
    by_id = {row[0]: row for row in rows}
    if len(by_id) != len(rows):
        raise StepError("本地 d_items 的指定 itemid 出现重复记录。")

    mapped = []
    for expected_table, roles in (("chartevents", chart_ids), ("procedureevents", procedure_ids)):
        for role, role_ids in roles.items():
            for itemid in role_ids:
                row = by_id.get(int(itemid))
                if row is None or row[2] != expected_table:
                    raise StepError(f"本地 d_items 无法核对 {role} 的 itemid 或来源表。")
                mapped.append((role, *row))

    for role, role_labels in chart_labels.items():
        if not role_labels:
            raise StepError(f"2.0 缺少 {role} 的 d_items 标签配置。")
        for label in role_labels:
            matches = [row for row in rows if row[2] == "chartevents" and row[1].strip().lower() == label.strip().lower()]
            if len(matches) != 1:
                raise StepError(f"本地 d_items 的 {role} 标签未能唯一匹配 chartevents。")
            mapped.append((role, *matches[0]))

    max_chars = int(ctx.config["privacy"]["max_value_chars"])
    ctx.write_csv(
        ctx.aggregate("chart_item_map"),
        ["role", "itemid", "label", "linksto", "param_type", "unitname"],
        ((role, itemid, *(value[:max_chars] if value else "" for value in metadata))
         for role, itemid, *metadata in sorted(mapped)),
    )
    return mapped


def chart_extract(ctx, db, mapped):
    itemids = sorted({itemid for _, itemid, _, linksto, _, _ in mapped if linksto == "chartevents"})
    selected = [
        "subject_id", "hadm_id", "stay_id", "caregiver_id", "charttime", "storetime",
        "itemid", "value", "valuenum", "valueuom", "warning",
    ]
    source = raw_relation(ctx, "icu", "chartevents", selected)
    columns = ", ".join(sql_identifier(column) for column in selected)
    item_sql = ", ".join(str(itemid) for itemid in itemids)
    query = f"SELECT {columns} FROM {source} WHERE itemid IN ({item_sql}) ORDER BY itemid"
    target = ctx.derived("chart_items")
    interval = ctx.config["task_01"]["conversion"]["heartbeat_seconds"]
    with csv_tools.progress_heartbeat(ctx, "2.0 chart_items", monotonic(), interval):
        ctx.copy_parquet(db, query, target)
    ctx.bind_parquet(db, "chart_items", target)
    return db.execute("SELECT count(*) FROM chart_items").fetchone()[0]


def admission_eras(ctx, db):
    bins = []
    for role in (*ELIGIBLE_ERA_ROLES, "excluded"):
        for label in ctx.config["eras"][role]:
            match = re.fullmatch(r"(\d{4})\s*-\s*(\d{4})", label)
            if match is None or int(match[2]) - int(match[1]) != 2:
                raise StepError("已确认的住院年代配置必须使用三年一组。")
            bins.append((int(match[1]), int(match[2]), label, role))
    bins.sort()
    if not bins or any(first[1] >= second[0] for first, second in zip(bins, bins[1:])):
        raise StepError("已确认的住院年代配置为空或相互重叠。")
    first_year = bins[0][0]
    width = bins[0][1] - first_year + 1
    if any((start - first_year) % width for start, _, _, _ in bins):
        raise StepError("已确认的住院年代配置未对齐到同一个三年分组。")
    values = ", ".join(
        f"({start}, {end}, {sql_literal(label)}, {sql_literal(role)})"
        for start, end, label, role in bins
    )
    ctx.bind_parquet(db, "source_admissions", ctx.parquet("hosp", "admissions"))
    ctx.bind_parquet(db, "source_patients", ctx.parquet("hosp", "patients"))
    ctx.copy_parquet(
        db,
        f"""
        WITH bins(start_year, end_year, admission_era, era_role) AS (VALUES {values}),
        years AS (
            SELECT a.subject_id, a.hadm_id,
                   TRY_CAST(regexp_extract(trim(p.anchor_year_group),
                        '^([0-9]{{4}}) *- *[0-9]{{4}}$', 1) AS INTEGER)
                     + (year(a.admittime)::INTEGER - p.anchor_year) AS approx_admission_year
            FROM source_admissions a
            LEFT JOIN source_patients p USING (subject_id)
        ), bands AS (
            SELECT *, {first_year} + {width} * FLOOR((approx_admission_year - {first_year}) / {width})::INTEGER
                        AS band_start
            FROM years
        )
        SELECT y.subject_id, y.hadm_id, y.approx_admission_year,
               COALESCE(b.admission_era, y.band_start::VARCHAR || ' - ' ||
                        (y.band_start + {width - 1})::VARCHAR) AS admission_era,
               b.era_role
        FROM bands y LEFT JOIN bins b ON y.band_start = b.start_year
        """,
        ctx.derived("admission_eras"),
    )
    ctx.bind_parquet(db, "admission_eras", ctx.derived("admission_eras"))
    expected = db.execute("SELECT count(*) FROM source_admissions").fetchone()[0]
    actual, unique = db.execute("SELECT count(*), count(DISTINCT hadm_id) FROM admission_eras").fetchone()
    if expected != actual or actual != unique:
        raise StepError("近似年代结果与住院分母或唯一性校验不一致。")
    return db.execute("""
        SELECT CASE WHEN approx_admission_year IS NULL THEN 'unavailable'
                    ELSE COALESCE(era_role, 'outside_config') END AS era_group, count(*) AS n
        FROM admission_eras GROUP BY era_group ORDER BY era_group
    """).fetchall()


def report_dictionary(ctx, db, key, grouped_query, include_item):
    threshold = int(ctx.config["privacy"]["min_cell"])
    max_chars = int(ctx.config["privacy"]["max_value_chars"])
    item = "itemid, " if include_item else ""
    other = sql_literal(f"其他(<{threshold})")
    rows = db.execute(
        f"""
        WITH frequencies AS ({grouped_query}), visible AS (
            SELECT {item}CASE WHEN n < {threshold} THEN {other}
                ELSE left(COALESCE(raw_value, '(缺失)'), {max_chars}) END AS display_value,
                n
            FROM frequencies
        )
        SELECT {item}display_value, sum(n) AS n
        FROM visible GROUP BY {item}display_value ORDER BY {item}n DESC, display_value
        """
    ).fetchall()
    columns = ["itemid", "value", "count"] if include_item else ["value", "count"]
    ctx.write_csv(
        ctx.aggregate(key), columns, ((*row[:-1], ctx.mask(row[-1])) for row in rows)
    )


def chart_diagnostics(ctx, db, mapped):
    dictionary_roles = {"neuro_drain_type", "neuro_drain_level", "neuro_drain_status",
                        "neuro_drain_type_2", "neuro_drain_status_2"}
    drain_ids = [str(itemid) for role, itemid, *_ in mapped if role in dictionary_roles]
    report_dictionary(
        ctx, db, "drain_values",
        f"""SELECT itemid, NULLIF(trim(value), '') AS raw_value, count(*) AS n
            FROM chart_items WHERE itemid IN ({', '.join(drain_ids)}) GROUP BY itemid, raw_value""",
        include_item=True,
    )
    icp_ids = [itemid for role, itemid, *_ in mapped if role == "icp"]
    threshold = int(ctx.config["privacy"]["min_cell"])
    report = []
    for itemid in icp_ids:
        rows, numeric, p05, q1, median, q3, p95 = db.execute(
            """
            SELECT count(*), count(valuenum) FILTER (WHERE isfinite(valuenum)),
                   quantile_cont(valuenum, 0.05) FILTER (WHERE isfinite(valuenum)),
                   quantile_cont(valuenum, 0.25) FILTER (WHERE isfinite(valuenum)),
                   median(valuenum) FILTER (WHERE isfinite(valuenum)),
                   quantile_cont(valuenum, 0.75) FILTER (WHERE isfinite(valuenum)),
                   quantile_cont(valuenum, 0.95) FILTER (WHERE isfinite(valuenum))
            FROM chart_items WHERE itemid = ?
            """,
            [itemid],
        ).fetchone()
        quantiles = (p05, q1, median, q3, p95) if numeric >= threshold else (None,) * 5
        report.append((itemid, ctx.mask(rows), ctx.mask(numeric), *quantiles))
    ctx.write_csv(ctx.aggregate("icp_summary"), ["itemid", "rows", "numeric_rows", "p05", "p25", "median", "p75", "p95"], report)


def poe_status(ctx, db):
    fields = ["poe_id", "subject_id", "poe_seq", "field_name", "field_value"]
    source = raw_relation(ctx, "hosp", "poe_detail", fields)
    field = sql_literal(ctx.task["poe_code_status_field"].strip().lower())
    ctx.bind_parquet(db, "source_poe", ctx.parquet("hosp", "poe"))
    ctx.copy_parquet(
        db,
        f"""
        WITH scoped AS (
            SELECT poe_id, subject_id, poe_seq, field_value FROM {source}
            WHERE lower(trim(field_name)) = {field}
        )
        SELECT d.poe_id, d.subject_id, d.poe_seq, p.hadm_id, p.ordertime, d.field_value
        FROM scoped d LEFT JOIN source_poe p USING (poe_id, subject_id, poe_seq)
        """,
        ctx.derived("poe_code_status"),
    )
    ctx.bind_parquet(db, "poe_code_status", ctx.derived("poe_code_status"))
    report_dictionary(
        ctx, db, "poe_status_values",
        """SELECT NULLIF(trim(field_value), '') AS raw_value, count(*) AS n
           FROM poe_code_status GROUP BY raw_value""",
        include_item=False,
    )
    return db.execute(
        "SELECT count(*), count(*) FILTER (WHERE hadm_id IS NULL OR ordertime IS NULL) FROM poe_code_status"
    ).fetchone()


def report_eras(ctx, db):
    bands = admission_eras(ctx, db)
    labels = ERA_ROLE_LABELS | {"outside_config": "超出配置范围", "unavailable": "近似年份无法计算"}
    counts = "、".join(f"{labels[role]} {ctx.mask(count)}" for role, count in bands)
    ctx.details.append(f"各住院按 anchor 近似公式归入三年期。全库住院分配为 {counts}。")


def eras_only(ctx):
    with ctx.connect() as db:
        report_eras(ctx, db)


def action(ctx):
    with ctx.connect() as db:
        db.execute("SET preserve_insertion_order = false")
        mapped = item_map(ctx, db)
        ctx.log_progress("2.0 本地 d_items 条目核对通过，开始筛选原始 chartevents。")
        rows = chart_extract(ctx, db, mapped)
        ctx.details.append(f"- 按已核对的条目筛选原始 chartevents，保留完整 value、valuenum、valueuom。提取行数 {ctx.mask(rows)}。")
        chart_diagnostics(ctx, db, mapped)
        ctx.details.append("- 已输出神经引流取值字典与 ICP 数值分布，供确认开放及夹闭的结构化编码。")

        report_eras(ctx, db)

        status_rows, missing_links = poe_status(ctx, db)
        ctx.details.append(f"- 仅提取 POE Code status 结构化字段，记录数 {ctx.mask(status_rows)}，缺住院键或医嘱时间 {ctx.mask(missing_links)}。已输出取值字典。")

    cohort_aggregates(ctx)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--eras-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.eras_only:
        return run_step(Path(__file__).name, "2.0.1 住院年代刷新", eras_only)
    return run_step(Path(__file__).name, "2.0 结构化数据补提取与核实", action)


if __name__ == "__main__":
    raise SystemExit(main())

"""Convert the configured MIMIC tables using explicit, privacy-safe projections."""

import csv
from contextlib import contextmanager
from datetime import datetime
import errno
import gzip
import os
from pathlib import Path
import re
from threading import Event, Thread
from time import monotonic

import duckdb

from task01_common import StepError, run_step


SCHEMA_NAME = re.compile(r"[a-z][a-z0-9_]*")
COMPLETED = re.compile(
    r"(?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2})  "
    r"(?P<table>[a-z0-9_]+\.[a-z0-9_]+) 已通过校验。行数 "
    r"(?P<rows><?\d+)，列数 (?P<columns><?\d+)，"
)


def read_checkpoints(log_path):
    checkpoints = {}
    if log_path.is_file():
        with log_path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = COMPLETED.match(line)
                if match:
                    completed_before = datetime.fromisoformat(match["time"]).timestamp() + 1
                    checkpoints[match["table"]] = (
                        completed_before, match["rows"], match["columns"]
                    )
    return checkpoints


@contextmanager
def progress_heartbeat(ctx, table, started, interval):
    stopped = Event()

    def report():
        while not stopped.wait(interval):
            try:
                ctx.log_progress(f"{table} 正在转换。已用时 {monotonic() - started:.0f} 秒。")
            except OSError:
                return

    thread = Thread(target=report, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()


def sql_literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def sql_identifier(name):
    return '"' + name.replace('"', '""') + '"'


def csv_columns(source, settings):
    # Only the column names leave this reader. DuckDB uses an explicit schema
    # so it need not sample the contents of excluded columns to infer types.
    with gzip.open(source, "rb") as handle:
        first_line = handle.readline().decode(settings["encoding"])
    reader = csv.reader(
        [first_line], delimiter=settings["delimiter"], quotechar=settings["quote"], strict=True
    )
    columns = next(reader, [])
    if (
        not columns
        or len(columns) != len(set(columns))
        or any(SCHEMA_NAME.fullmatch(column) is None for column in columns)
    ):
        raise StepError("CSV 表头缺失或不符合源表字段格式。")
    return columns


def projection(columns, table, options):
    permitted = options.get("safe_columns", {}).get(table)
    excluded = options.get("excluded_columns", {}).get(table, [])
    if permitted is not None and excluded:
        raise StepError("同一表不能同时配置允许字段列表和排除字段列表。")
    specified = permitted if permitted is not None else excluded
    if set(specified).difference(columns):
        raise StepError("配置中的字段与 CSV 表头不一致。")
    selected = permitted if permitted is not None else [
        column for column in columns if column not in excluded
    ]
    if not selected or len(set(selected)) != len(selected):
        raise StepError("转换字段配置为空或包含重复字段。")
    return selected


def csv_relation(source, types, settings):
    schema = ", ".join(
        f"{sql_literal(column)}: {sql_literal(column_type)}"
        for column, column_type in types.items()
    )
    buffer_size = settings.get("buffer_size", int(settings["max_line_size"]) * 4)
    return (
        f"read_csv({sql_literal(source)}, header = true, auto_detect = false, "
        f"columns = {{{schema}}}, delim = {sql_literal(settings['delimiter'])}, "
        f"quote = {sql_literal(settings['quote'])}, escape = {sql_literal(settings['escape'])}, "
        f"max_line_size = {int(settings['max_line_size'])}, buffer_size = {int(buffer_size)}, "
        f"parallel = {str(settings.get('parallel', True)).lower()})"
    )


def parquet_count(connection, target, selected, types, sort_columns):
    schema = connection.execute(
        "DESCRIBE SELECT * FROM read_parquet(?)", [str(target)]
    ).fetchall()
    expected = [(column, types[column].upper()) for column in selected]
    if [(name, column_type) for name, column_type, *_ in schema] != expected:
        raise StepError("Parquet 字段校验失败。")
    row_count = connection.execute(
        "SELECT count(*) FROM read_parquet(?)", [str(target)]
    ).fetchone()[0]
    if sort_columns:
        if len(sort_columns) != 1 or types[sort_columns[0]].upper() not in {"INTEGER", "BIGINT"}:
            raise StepError("行组顺序核验要求单个整数排序字段。")
        group_rows, ordered = connection.execute(
            """
            WITH metadata AS (
                SELECT row_group_num_rows AS n,
                       stats_null_count AS nulls,
                       TRY_CAST(stats_min_value AS BIGINT) AS minimum,
                       TRY_CAST(stats_max_value AS BIGINT) AS maximum,
                       LAG(stats_null_count, 1, 0) OVER grp AS previous_nulls,
                       LAG(TRY_CAST(stats_max_value AS BIGINT)) OVER grp AS previous_maximum
                FROM parquet_metadata(?)
                WHERE path_in_schema = ?
                WINDOW grp AS (ORDER BY row_group_id)
            )
            SELECT COALESCE(SUM(n), 0),
                   COUNT(*) FILTER (
                       WHERE NOT COALESCE(
                           nulls BETWEEN 0 AND n AND
                           (nulls = n OR
                            (minimum <= maximum AND previous_nulls = 0
                             AND COALESCE(previous_maximum <= minimum, TRUE))),
                           FALSE
                       )
                   ) = 0
            FROM metadata
            """,
            [str(target), sort_columns[0]],
        ).fetchone()
        if not ordered or group_rows != row_count:
            raise StepError("Parquet 行组排序校验失败。")
    return row_count


def prepare_source(source, table, options, sort_columns):
    module = table.split(".", 1)[0]
    settings = options["csv"] | options["csv"].get("module_options", {}).get(module, {})
    columns = csv_columns(source, settings)
    selected = projection(columns, table, options)
    if set(sort_columns).difference(selected):
        raise StepError("排序字段未包含在转换字段列表中。")
    overrides = settings["column_types"] | settings.get("table_column_types", {}).get(table, {})
    types = {column: overrides.get(column, settings["default_type"]) for column in columns}
    return selected, types, settings


def reused_count(ctx, connection, source, target, completion, selected, types, sort_columns):
    if completion is None or not target.is_file():
        return None
    completed_before, expected_rows, expected_columns = completion
    try:
        if not source.stat().st_mtime <= target.stat().st_mtime < completed_before:
            return None
        rows = parquet_count(connection, target, selected, types, sort_columns)
    except (OSError, duckdb.Error, StepError):
        return None
    if (ctx.mask(rows), ctx.mask(len(selected))) != (expected_rows, expected_columns):
        return None
    return rows


def chart_value_expression(connection, settings, dictionary, inventory, exposure):
    designated = [
        *exposure["jhhlm_itemids"],
        exposure["activity_itemid"],
        exposure["mobility_goal_itemid"],
        *exposure["assist_device_itemids"],
    ]
    placeholders = ", ".join("?" for _ in designated)
    lookup_text = "lower(concat_ws(' ', label, category))"
    allowed = connection.execute(
        f"""
        SELECT DISTINCT itemid
        FROM read_parquet(?)
        WHERE lower(linksto) = ?
          AND NOT regexp_matches({lookup_text}, ?)
          AND (
              itemid IN ({placeholders})
              OR regexp_matches({lookup_text}, ?)
              OR regexp_matches({lookup_text}, ?)
          )
        """,
        [
            str(dictionary),
            settings["table"].split(".")[-1],
            inventory["chart_free_text_item_pattern"],
            *designated,
            inventory["code_status_pattern"],
            inventory["evd_pattern"],
        ],
    ).fetchall()
    condition = "FALSE"
    if allowed:
        item_ids = ", ".join(str(int(itemid)) for itemid, in allowed)
        condition = f'"itemid" IN ({item_ids})'
    return (
        f'CASE WHEN {condition} THEN "value" '
        'ELSE CAST("valuenum" AS VARCHAR) END AS "value"'
    )


def convert_table(connection, source, target, table, options, sort_columns, chart_value=None, plan=None):
    selected, types, settings = plan or prepare_source(source, table, options, sort_columns)
    if chart_value is not None and {"itemid", "value", "valuenum"}.difference(selected):
        raise StepError("图表事件缺少生成受限结构化取值所需的字段。")
    expressions = ", ".join(
        chart_value if column == "value" and chart_value is not None else sql_identifier(column)
        for column in selected
    )
    relation = csv_relation(source, types, settings)
    query = f"SELECT {expressions} FROM {relation}"
    if sort_columns:
        query += " ORDER BY " + ", ".join(
            f"{sql_identifier(column)} ASC NULLS LAST" for column in sort_columns
        )

    # Publish the replacement only after its footer and row count are verified.
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + options["partial_suffix"])
    if temporary == target:
        raise StepError("临时文件后缀配置不能为空。")
    try:
        temporary.unlink(missing_ok=True)
        row_count = connection.execute(
            f"COPY ({query}) TO {sql_literal(temporary)} "
            f"(FORMAT parquet, COMPRESSION {sql_literal(options['compression'])})"
        ).fetchone()[0]
        if row_count != parquet_count(connection, temporary, selected, types, sort_columns):
            raise StepError("CSV 转换与 Parquet 记录数校验不一致。")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return row_count, len(selected)


def action(ctx):
    options = ctx.task["conversion"]
    chart_settings = options["chart_values"]
    dictionary = (
        ctx.paths["parquet"] / chart_settings["dictionary_module"]
        / (chart_settings["dictionary_table"] + options["parquet_suffix"])
    )
    counts_path = ctx.paths["out_aggregate"] / options["rowcounts_file"]
    checkpoints = read_checkpoints(ctx.log_path)
    interval = options["heartbeat_seconds"]
    if interval <= 0:
        raise StepError("转换进度记录间隔配置必须大于零。")
    counts = []
    reused = 0
    ctx.details.extend([
        "逐表校验 Parquet 字段与记录数。",
        "",
        "| 模块 | 表 | 行数 | 列数 |",
        "| --- | --- | ---: | ---: |",
    ])

    with ctx.connect() as connection:
        connection.execute("SET preserve_insertion_order = false")
        for module, module_config in options["modules"].items():
            for table in module_config["tables"]:
                table_key = f"{module}.{table}"
                source = (
                    ctx.paths["raw"] / module_config["source"]
                    / (table + options["csv"]["input_suffix"])
                )
                target = ctx.paths["parquet"] / module / (table + options["parquet_suffix"])
                sort_columns = options["sort_columns"] if table == options["sort_table"] else []
                ctx.check_space()
                if not source.is_file():
                    raise StepError(f"{table_key} 缺少预期的原始 CSV gzip 文件。")
                started = monotonic()
                try:
                    plan = prepare_source(source, table_key, options, sort_columns)
                    selected, types, _ = plan
                    rows = reused_count(
                        ctx, connection, source, target, checkpoints.get(table_key),
                        selected, types, sort_columns,
                    )
                    columns = len(selected)
                    if rows is not None:
                        reused += 1
                        ctx.log_progress(f"{table_key} 已复核，沿用已校验的 Parquet。")
                    else:
                        ctx.log_progress(f"{table_key} 开始转换。")
                        with progress_heartbeat(ctx, table_key, started, interval):
                            chart_value = None
                            if table_key == chart_settings["table"]:
                                chart_value = chart_value_expression(
                                    connection, chart_settings, dictionary,
                                    ctx.task["inventory"], ctx.config["exposure"],
                                )
                            rows, columns = convert_table(
                                connection, source, target, table_key, options, sort_columns,
                                chart_value, plan,
                            )
                except StepError as error:
                    raise StepError(f"{table_key}：{error}") from None
                except OSError as error:
                    if error.errno == errno.ENOSPC or getattr(error, "winerror", None) == 112:
                        raise StepError(f"{table_key} 转换所需的磁盘空间不足。") from None
                    raise StepError(f"{table_key} 的输入或输出失败（{type(error).__name__}）。") from None
                except (UnicodeError, csv.Error, duckdb.Error) as error:
                    # CSV parser errors can embed a complete source row.
                    raise StepError(
                        f"{table_key} 的读取、转换或校验失败（{type(error).__name__}）。"
                    ) from None
                row = (module, table, ctx.mask(rows), ctx.mask(columns))
                counts.append(row)
                ctx.details.append("| " + " | ".join(map(str, row)) + " |")
                ctx.log_progress(
                    f"{table_key} 已通过校验。行数 {ctx.mask(rows)}，"
                    f"列数 {ctx.mask(columns)}，耗时 {monotonic() - started:.1f} 秒。"
                )

    ctx.write_csv(counts_path, ("module", "table", "rows", "columns"), counts)
    ctx.details.extend([
        "",
        f"汇总 CSV 已写入 `{options['rowcounts_file']}`。",
        f"沿用并复核通过的前次输出表数为 {ctx.mask(reused)}。",
        "恢复运行时缩小通用 CSV 读入缓冲区，以降低内存用量，并定期记录长时间转换的耗时。",
        "Note 表仅转换配置列出的元数据。POE 明细保留结构化字段名，省略混合型字段值。",
        "图表事件按 itemid 排序。原始取值仅保留经 d_items 核对的指定条目和匹配的 Code Status、EVD 条目，且排除叙述性条目标签。其余条目的 value 由 valuenum 生成。",
    ])


if __name__ == "__main__":
    raise SystemExit(run_step(Path(__file__).name, "1.3 转换 Parquet", action))

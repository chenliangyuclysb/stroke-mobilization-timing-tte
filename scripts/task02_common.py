"""Local file and report conventions for TASK_02."""

from datetime import timedelta
from pathlib import Path

from task01_common import Context as Task01Context
from task01_common import SpaceError, StepError, run_step as run_local_step, write_atomic


def sql_literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def sql_identifier(value):
    return '"' + value.replace('"', '""') + '"'


def review_assessment_nodes(config, admittime, intime, outtime, timeline_start, timeline_end):
    """Return admission-anchored nodes in the ICU stay and the visible review window."""
    grid = config["time_grid"]
    offset_hours, block_hours = grid["t0_min_hours_after_admission"], grid["block_hours"]
    if type(offset_hours) is not int or offset_hours < 0 or type(block_hours) is not int or block_hours <= 0:
        raise StepError("核查评估节点的时间网格配置无效。")
    anchor = admittime + timedelta(hours=offset_hours)
    step = timedelta(hours=block_hours)
    first_visible = max(anchor, intime, timeline_start)
    skipped, remainder = divmod(first_visible - anchor, step)
    index = skipped + bool(remainder)
    when = anchor + index * step
    nodes = []
    while when < outtime and when <= timeline_end:
        nodes.append((index + 1, when))
        index += 1
        when += step
    return nodes


class Context(Task01Context):
    def __init__(self, config_path, script_name, summary_key=None):
        super().__init__(config_path, script_name)
        self.conversion = self.task["conversion"]
        self.task = self.config["task_02"]
        self.summary_path = (
            self.aggregate(summary_key) if summary_key is not None
            else self.paths["out_aggregate"] / self.task["summary_file"]
        )

    def _file(self, directory, name):
        target = (self.paths[directory] / name).resolve()
        if not target.is_relative_to(self.paths[directory]):
            raise StepError("输出文件路径超出配置目录。")
        return target

    def parquet(self, module, table):
        return self._file("parquet", Path(module) / (table + self.conversion["parquet_suffix"]))

    def raw(self, module, table):
        source = self.conversion["modules"][module]["source"]
        suffix = self.conversion["csv"]["input_suffix"]
        return self._file("raw", Path(source) / (table + suffix))

    def derived(self, key):
        return self._file("derived", self.task["files"][key])

    def aggregate(self, key):
        return self._file("out_aggregate", self.task["files"][key])

    def review_file(self, key):
        return self._file("out_review_local", self.task["files"][key])

    def bind_parquet(self, db, view, path):
        if not path.is_file():
            raise StepError(f"缺少本地分析所需的文件 `{path.name}`。")
        db.execute(f"CREATE OR REPLACE TEMP VIEW {sql_identifier(view)} AS "
                   f"SELECT * FROM read_parquet({sql_literal(path)})")

    def copy_parquet(self, db, query, target):
        self.check_space()
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + self.conversion["partial_suffix"])
        partial.unlink(missing_ok=True)
        try:
            copied = db.execute(f"COPY ({query}) TO {sql_literal(partial)} "
                                f"(FORMAT parquet, COMPRESSION {sql_literal(self.conversion['compression'])})").fetchone()[0]
            actual = db.execute("SELECT count(*) FROM read_parquet(?)", [str(partial)]).fetchone()[0]
            if actual != copied:
                raise StepError("本地衍生 Parquet 行数核验失败。")
            partial.replace(target)
            return actual
        finally:
            partial.unlink(missing_ok=True)

    def write_section(self, title, outcome, started):
        if not self.summary_path.is_file():
            write_atomic(self.summary_path, lambda handle: handle.write("# TASK_02 队列与第一步时间线重建\n"))
        super().write_section(title, outcome, started)


def run_step(script_name, title, action, *, summary_key=None):
    return run_local_step(script_name, title, action, context_type=lambda path, name: Context(path, name, summary_key))

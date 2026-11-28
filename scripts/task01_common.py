"""Shared configuration, DuckDB and aggregate reporting for TASK_01."""

import csv
import ctypes
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
import shutil
import tempfile
import traceback

import yaml


class StepError(Exception):
    """A step error with a fixed, aggregate-safe message."""


class SpaceError(StepError):
    """The local operation needs more disk space."""


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(sep=" ", timespec="seconds")


def write_atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def installed_memory_bytes():
    if os.name != "nt":
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32),
            ("load", ctypes.c_uint32),
            ("total_physical", ctypes.c_uint64),
            ("available_physical", ctypes.c_uint64),
            ("total_page_file", ctypes.c_uint64),
            ("available_page_file", ctypes.c_uint64),
            ("total_virtual", ctypes.c_uint64),
            ("available_virtual", ctypes.c_uint64),
            ("available_extended_virtual", ctypes.c_uint64),
        ]

    status = MemoryStatus()
    status.size = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise StepError("无法获得本机可用物理内存容量配置。")
    return status.total_physical


class Context:
    def __init__(self, config_path, script_name):
        with config_path.open(encoding="utf-8-sig") as handle:
            self.config = yaml.safe_load(handle)
        self.task = self.config["task_01"]
        configured_paths = self.config["paths"]
        root = (config_path.parent.parent / configured_paths["root"]).resolve()
        self.paths = {
            key: (root / value).resolve()
            for key, value in configured_paths.items()
            if key not in {"root", "zips"}
        }
        self.paths["root"] = root
        self.paths["zips"] = {
            key: (root / value).resolve() for key, value in configured_paths["zips"].items()
        }
        project_paths = (
            path for key, path in self.paths.items() if key not in {"python", "zips"}
        )
        if any(not path.is_relative_to(root) for path in project_paths):
            raise StepError("配置路径超出项目根目录。")
        self.details = []
        self.log_path = self.paths["logs"] / f"{Path(script_name).stem}.log"
        self.summary_path = self.paths["out_aggregate"] / self.task["summary_file"]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def mask(self, count):
        threshold = self.config["privacy"]["min_cell"]
        return str(count) if count >= threshold else f"<{threshold}"

    def log_progress(self, message):
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{timestamp()}  {message}\n")

    def check_space(self, required_bytes=0):
        available = shutil.disk_usage(self.paths["root"]).free
        if available <= 0 or available < required_bytes:
            raise SpaceError(
                f"D 盘空间不足。可用 {available / 2**30:.2f} GiB，"
                f"当前操作需要 {required_bytes / 2**30:.2f} GiB。"
            )
        return available

    def connect(self):
        import duckdb

        settings = self.config["environment"]
        byte_budget = int(installed_memory_bytes() * settings["duckdb_memory_fraction"])
        threads = max(1, (os.cpu_count() or 1) - settings["duckdb_reserved_cores"])
        self.paths["duckdb_tmp"].mkdir(parents=True, exist_ok=True)
        connection = duckdb.connect(config={
            "memory_limit": f"{byte_budget}B",
            "temp_directory": str(self.paths["duckdb_tmp"]),
            "threads": threads,
        })
        try:
            connection.execute("SET enable_progress_bar = false")
        except Exception:
            connection.close()
            raise
        return connection

    def write_csv(self, path, columns, rows):
        def write(handle):
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)

        write_atomic(path, write)

    def write_section(self, title, outcome, started):
        existing = (
            self.summary_path.read_text(encoding="utf-8-sig")
            if self.summary_path.is_file()
            else "# TASK_01 环境与数据清点\n"
        )
        replacement = "\n".join([
            f"## {title}", "", f"开始 {started}。结束 {timestamp()}。{outcome}", "",
            *self.details,
        ]).rstrip()
        number = title.split()[0]
        pattern = rf"(?ms)^## {re.escape(number)}[ \t].*?(?=^## |\Z)"
        if re.search(pattern, existing):
            document = re.sub(pattern, lambda _: replacement + "\n\n", existing, count=1)
        else:
            document = f"{existing.rstrip()}\n\n{replacement}\n"
        write_atomic(self.summary_path, lambda handle: handle.write(document.rstrip() + "\n"))


def run_step(script_name, title, action, *, context_type=Context):
    """Run a local step while excluding exception payloads from reports and logs."""
    config_path = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
    try:
        ctx = context_type(config_path, script_name)
    except Exception as error:
        print(f"{title} 配置初始化失败（{type(error).__name__}）。")
        return 1

    started = timestamp()
    ctx.log_progress(f"{script_name} 开始运行。")
    try:
        lines = action(ctx)
        if lines:
            ctx.details.extend(lines)
        outcome = "通过。"
        code = 0
    except StepError as error:
        outcome = str(error)
        code = 1
    except Exception as error:
        frames = traceback.extract_tb(error.__traceback__)
        project_files = [frame for frame in frames if Path(frame.filename).parent == Path(__file__).parent]
        location = (
            f"，{Path(project_files[-1].filename).name} 第 {project_files[-1].lineno} 行"
            if project_files else ""
        )
        outcome = f"步骤运行失败（{type(error).__name__}{location}）。"
        code = 1
    ctx.write_section(title, outcome, started)
    ctx.log_progress(f"{script_name} {outcome}")
    print(f"{title} {outcome}")
    return code

"""Package English manuscript tables and figures from released aggregates."""

import csv
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from task01_common import run_step
from task03_common import Context as Task03Context
from task03_common import StepError, write_atomic
from task05_s3 import annotate_sensitivity, audit_s3


TABLES = (
    ("Table 1", "table_1_baseline", "Baseline characteristics by observed out-of-bed activity within 24 hours, with weighted absolute standardized mean differences across strategy clones."),
    ("Table 2", "table_2_primary_and_secondary", "Primary and secondary outcomes, with standardized risks and effect estimates where applicable."),
    ("Table 3", "table_3_safety", "Safety outcomes within 72 hours, including observed ICU time and results withheld for low event counts."),
    ("Supplementary Table S1", "table_s1_sensitivity", "Sensitivity analyses S1–S16, including design checks, methods and estimates."),
    ("Supplementary Table S2", "table_s2_subgroups_interaction", "Prespecified subgroup risk differences and interaction tests."),
    ("Supplementary Table S3a", "table_s3a_positivity", "Propensity-score quintiles and observed positivity checks."),
    ("Supplementary Table S3b", "table_s3b_effective_sample_size", "Kish effective sample size and relative effective sample size."),
    ("Supplementary Table S3c", "table_s3c_weight_distribution", "Arm-specific weight quantiles before and after truncation."),
    ("Supplementary Table S4a", "table_s4a_temporal_replication_design", "Descriptive design diagnostics in the temporal replication cohort."),
    ("Supplementary Table S4b", "table_s4b_temporal_replication_baseline", "Published baseline summaries for the temporal replication cohort."),
)
FIGURES = (
    ("Figure 1", "figure_1_target_record_flow", "Cohort and strategy-clone flow using the released TARGET and RECORD counts."),
    ("Figure 2", "figure_2_risk_difference_forest", "Primary, sensitivity and subgroup risk differences with 95% confidence intervals."),
    ("Figure 3", "figure_3_first_mobilization_cif", "Released cumulative incidence of first out-of-bed activity with ICU discharge and death as competing events."),
    ("Supplementary Figure S1", "figure_s1_love_plot", "Available absolute standardized mean differences after weighting."),
    ("Supplementary Figure S2", "figure_s2_propensity_overlap", "Archived privacy-screened propensity-score overlap plots."),
    ("Supplementary Figure S3", "figure_s3_weight_distribution", "Published weight quantiles before and after truncation by strategy."),
)


class Context(Task03Context):
    def __init__(self, config_path, name):
        super().__init__(config_path, name)
        self.task05 = self.config["task_05"]
        self.log_path = self._file("logs", self.task05["log_file"])
        self.summary_path = self._file("out_aggregate", self.task05["summary_file"])

    def write_section(self, title, outcome, started):
        lines = [f"# {title}", "", f"- {outcome}", *self.details]
        write_atomic(self.summary_path, lambda handle: handle.write("\n".join(lines) + "\n"))


def _readme(changed, mask):
    lines = [
        "# Manuscript tables and figures",
        "",
        "These files reproduce previously released aggregate results. The S3 censoring check compared classifications without fitting any models.",
        "",
        "| Manuscript item | Files | Content |",
        "|---|---|---|",
    ]
    for formats, entries in ((("csv", "md"), TABLES), (("png", "pdf"), FIGURES)):
        for title, stem, description in entries:
            links = " · ".join(f"[{stem}.{suffix}]({stem}.{suffix})" for suffix in formats)
            lines.append(f"| {title} | {links} | {description} |")
    lines += [
        "",
        "## Notes",
        "",
        f"- Strategy A clones with a different censoring status under S3: **{mask(changed)}**.",
        "- Counts below 10 appear as “<10”. Complementary suppression is used where released totals would otherwise disclose a small count. The cumulative incidence plot combines grid intervals until both the risk set and the new first-event count reach the suppression threshold.",
        "- Table 1 describes observed activity groups without weighting. Its SMD column compares final weighted Strategy A and B clones.",
        "- S16 design metrics and pre-weighting clone SMDs were not available in the released aggregates. The corresponding displays indicate the missing source values.",
        "- Supplementary Figure S2 reproduces the archived masked overlap images. Its PDF embeds raster panels at the original source resolution. The weight-distribution figure depicts the released quantiles.",
        "- All PNG files are exported at 300 dpi. The main outcome estimates use the D28 intervals. S16 uses its published penalized bootstrap intervals.",
        "- README.md is the index for this directory.",
    ]
    return "\n".join(lines) + "\n"


def expected_files():
    return {
        *(f"{stem}.{suffix}" for _, stem, _ in TABLES for suffix in ("csv", "md")),
        *(f"{stem}.{suffix}" for _, stem, _ in FIGURES for suffix in ("png", "pdf")),
        "README.md",
    }


def verify_package(directory, dpi):
    actual = {path.name for path in directory.iterdir() if path.is_file()}
    if actual != expected_files():
        raise StepError("TASK_05 文件清单和论文图表索引不一致。")
    for _, stem, _ in TABLES:
        with (directory / f"{stem}.csv").open(encoding="utf-8-sig", newline="") as handle:
            sheet = list(csv.reader(handle))
        if len(sheet) < 2 or any(len(row) != len(sheet[0]) for row in sheet):
            raise StepError(f"TASK_05 CSV 缺少内容或列数不一致（{stem}）。")
    for path in directory.iterdir():
        if path.suffix in {".csv", ".md"} and re.search(r"[\u3400-\u9fff]", path.read_text(encoding="utf-8-sig")):
            raise StepError(f"TASK_05 英文文件有未翻译内容（{path.name}）。")
        if path.suffix == ".pdf":
            with path.open("rb") as handle:
                if handle.read(5) != b"%PDF-":
                    raise StepError(f"TASK_05 PDF 格式异常（{path.name}）。")
        if path.suffix == ".png":
            with Image.open(path) as figure:
                resolution = figure.info.get("dpi")
                if resolution is None or any(abs(axis - dpi) > 1 for axis in resolution):
                    raise StepError(f"TASK_05 PNG 分辨率异常（{path.name}）。")
                figure.verify()


def action(ctx):
    from task05_clinical_tables import build_clinical_tables
    from task05_main_figures import build_main_figures
    from task05_supplement import build_supplement

    source = ctx.paths["out_aggregate"]
    destination = ctx._file("out_aggregate", ctx.task05["manuscript_directory"])
    dpi = ctx.task05["figure_dpi"]
    ctx.check_space()
    changed = audit_s3(ctx)
    annotate_sensitivity(ctx, changed)
    ctx.log_progress(f"S3 状态变化的 A 组克隆数 {ctx.mask(changed)}。")
    with TemporaryDirectory(prefix="task05_", dir=source) as temporary:
        staged = Path(temporary)
        build_clinical_tables(source, staged)
        build_main_figures(source, staged, dpi)
        build_supplement(source, staged, dpi)
        (staged / "README.md").write_text(_readme(changed, ctx.mask), encoding="utf-8")
        verify_package(staged, dpi)
        destination.mkdir(parents=True, exist_ok=True)
        for filename in sorted(expected_files()):
            (staged / filename).replace(destination / filename)
    return [
        f"- S3 规则改变的策略 A 克隆数 {ctx.mask(changed)}。",
        "- 英文图表及其来源见 [论文图表索引](manuscript/README.md)。",
    ]


if __name__ == "__main__":
    raise SystemExit(run_step(Path(__file__).name, "TASK_05 论文图表", action, context_type=Context))

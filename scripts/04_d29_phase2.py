"""Run the confirmed TASK_04 phase-two analyses in their approved order."""

from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path

from task01_common import run_step
from task03_common import Context as Task03Context
from task03_common import StepError, write_atomic
from task04_d29_endpoints import secondary
from task04_weights import fit_weights, load_design, verify_full_sample


primary = import_module("04_primary_analysis")


class Context(Task03Context):
    def __init__(self, config_path, name):
        super().__init__(config_path, name)
        self.analysis04 = self.config["task_04"]
        self.d29 = self.analysis04["d29"]
        self.files.update(self.analysis04["files"] | self.d29["files"])
        self.log_path = self._file("logs", self.files["log"])

    def write_section(self, title, outcome, started):
        # Individual completed analyses own their aggregate reports.
        pass


def save_report(ctx, key, title, lines):
    document = "\n".join((f"# {title}", "", *lines)).rstrip() + "\n"
    write_atomic(ctx.aggregate(key), lambda handle: handle.write(document))


def action(ctx, *, safety_runner=None, sensitivity_variants=None, through="summary"):
    primary.checked_sap(ctx)
    amendment = ctx._file("root", ctx.d29["files"]["amendment"])
    if not amendment.is_file() or ctx.d29["minimum_events"] != ctx.config["privacy"]["min_cell"]:
        raise StepError("缺少 D29 修订记录或低频参数不一致。")
    ctx.check_space()
    baseline, risk, settings, supplement = load_design(ctx)
    weights = fit_weights(baseline, risk, settings, supplement)
    verify_full_sample(ctx, weights)
    include_ordinal = bool(ctx.d29["endpoints"].get("ordinal_event_rule"))
    lines, secondary_rows = secondary(ctx, baseline, weights, include_ordinal=include_ordinal)
    save_report(ctx, "secondary", "TASK_04 次要结局", lines)
    ctx.log_progress("次要结局汇总已写入。")
    if not include_ordinal:
        raise StepError("有序出院去向的低事件数规则待研究者确认。")
    if through == "secondary":
        return
    if safety_runner is None:
        from task04_d29_safety import safety as safety_runner

    lines, safety_rows = safety_runner(ctx, baseline, weights)
    save_report(ctx, "safety", "TASK_04 72 小时安全性结局", lines)
    ctx.log_progress("安全性结局汇总已写入。")
    if through == "safety":
        return

    from task04_d29_subgroups import subgroups
    from task04_endpoint import load_outcome

    outcome = load_outcome(ctx, baseline)
    lines, subgroup_rows = subgroups(ctx, baseline, weights, outcome)
    save_report(ctx, "subgroups", "TASK_04 预设亚组与交互检验", lines)
    ctx.log_progress("亚组结果汇总已写入。")
    if through == "subgroups":
        return

    from task04_d29_sensitivity import run_sensitivities

    if sensitivity_variants is None:
        from task04_d30_imputation import run_s14
        from task04_d30_timeline_sensitivity import s4, s10, s11, s12
        from task04_d30_transfer import run_s2

        sensitivity_variants = {"S2": run_s2, "S4": s4, "S10": s10, "S11": s11, "S12": s12, "S14": run_s14}
    lines, sensitivity_rows, pending_analysis = run_sensitivities(
        ctx, baseline, risk, outcome, weights, settings, supplement, approved_variants=sensitivity_variants,
    )
    save_report(ctx, "sensitivity", "TASK_04 敏感性分析 S1–S15", lines)
    if pending_analysis is not None:
        raise StepError(f"{pending_analysis} 敏感性分析规则待研究者确认，已写入先前结果。")
    ctx.log_progress("S1–S15 汇总已写入。")

    from task04_d29_descriptive import describe, flow_for_manuscript
    from task04_d29_summary import evalue_report, summary_results

    save_report(ctx, "evalue", "TASK_04 主分析 E 值", evalue_report(ctx, baseline, weights, outcome))
    save_report(ctx, "descriptive", "TASK_04 描述性分析", describe(ctx, baseline, weights))
    save_report(ctx, "flow", "TASK_04 TARGET 与 RECORD 论文流程人数", flow_for_manuscript(ctx, baseline, weights, outcome))
    results = summary_results(ctx, secondary_rows, safety_rows, subgroup_rows, sensitivity_rows)
    save_report(ctx, "summary", "TASK_04 全部结局与敏感性分析汇总", results)
    ctx.log_progress("E 值、描述性结果、论文流程人数和总汇表已写入。")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=("secondary", "safety", "subgroups", "summary"), default="summary")
    stage = parser.parse_args().through
    raise SystemExit(run_step(Path(__file__).name, "TASK_04 D29/D30 第二阶段",
                              lambda ctx: action(ctx, through=stage), context_type=Context))

"""Diagnose and apply the approved D26 main-analysis bootstrap amendment."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import re

import numpy as np
import pandas as pd

from task01_common import run_step
from task03_common import Context as Task03Context
from task03_common import StepError, write_atomic
from task04_bootstrap import bootstrap
from task04_endpoint import estimate_outcome, load_outcome
from task04_weights import fit_weights, load_design, verify_full_sample


primary = import_module("04_primary_analysis")
MODELS = {
    "a_firth": "A 组 Firth",
    "b_denominator": "B 组 cloglog 分母",
    "b_numerator": "B 组分子",
    "outcome": "结局模型",
    "standardization": "标准化",
}
REASONS = {
    "nonconvergence": "不收敛",
    "rank_deficient": "奇异矩阵或秩不足",
    "separation": "完全或准完全分离",
    "nonfinite_weights": "权重出现 NaN 或无穷",
    "empty_level": "空水平",
    "other": "其他",
}
METRICS = ("策略 A 标准化风险", "策略 B 标准化风险", "风险差（A − B）", "风险比（A / B）")
DIAGNOSTIC_TITLE = "# TASK_04 D26 Bootstrap 失败诊断"
VALIDATION_TITLE = "## 修正后的验证"


class Context(Task03Context):
    def __init__(self, config_path, name, mode):
        super().__init__(config_path, name)
        self.mode = mode
        self.config_path = config_path
        self.analysis04 = self.config["task_04"]
        self.d26 = self.analysis04["d26"]
        self.files.update(self.analysis04["files"] | self.d26["files"])
        self.log_path = self._file("logs", self.files["d26_log"])
        self.gate_path = self._file("logs", self.files["d26_gate"])

    def write_section(self, title, outcome, started):
        # Only completed stages write their reports. Technical errors stay in the aggregate log.
        pass


def save(path, lines):
    write_atomic(path, lambda file: file.write("\n".join(lines).rstrip() + "\n"))


def failure_rows(ctx, histogram):
    columns = ("模型", *REASONS.values())
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for model, label in MODELS.items():
        counts = [ctx.mask(histogram.get((model, reason), 0)) for reason in REASONS]
        lines.append("| " + " | ".join((label, *counts)) + " |")
    return lines


def bootstrap_run(ctx, baseline, risk, outcome, settings, supplement, *, numerical=None):
    params = primary.parameters(ctx)
    count = params["bootstrap_replicates"]
    samples, failures, histogram = bootstrap(
        baseline, risk, outcome, settings, supplement, repetitions=count,
        seed=params["bootstrap_seed"], workers=params["bootstrap_workers"], log=ctx.log_progress,
        privacy_threshold=ctx.config["privacy"]["min_cell"], diagnostics=True, numerical=numerical,
    )
    if (samples.shape != (count, len(METRICS)) or not np.isfinite(samples).all()
            or sum(histogram.values()) != failures
            or any(model not in MODELS or reason not in REASONS for model, reason in histogram)):
        raise StepError("D26 Bootstrap 的有效重复或失败分类计数未通过校验。")
    return samples, failures, histogram


def simulated(ctx, baseline):
    params = primary.parameters(ctx)
    rng = np.random.default_rng(params["simulation_seed"])
    return pd.Series(rng.binomial(1, params["simulation_probability"], size=len(baseline)), index=baseline.index)


def historical_failures(report):
    fields = r"Bootstrap 不收敛次数[　 ]+(\d+|<10)\s*$"
    match = re.search(r"(?m)^- 原流程 " + fields, report) or re.search(r"(?m)^- " + fields, report)
    if not match or match[1] == "<10":
        raise StepError("既有 Bootstrap 汇总缺少可复核的失败总数。")
    return int(match[1])


def historic_point_and_interval(report):
    rows = []
    for metric in METRICS:
        match = re.search(r"(?m)^\| " + re.escape(metric) + r" \| ([^|]+) \| ([^|]+) \|", report)
        if not match:
            raise StepError("既有主分析汇总缺少预期的点估计或区间。")
        rows.append(tuple(field.strip() for field in match.groups()))
    return rows


def verify_point(ctx, baseline, original_weights, repaired_weights, outcome, report):
    original = estimate_outcome(baseline, original_weights, outcome)
    repaired = estimate_outcome(baseline, repaired_weights, outcome)
    stored = tuple(row[0] for row in historic_point_and_interval(report))
    reproduced = (f"{original[0]:.2%}", f"{original[1]:.2%}",
                  f"{100 * original[2]:.2f} 个百分点", f"{original[3]:.3f}")
    precision = ctx.d26["point_decimals"]
    matches = all(f"{x:.{precision}f}" == f"{y:.{precision}f}" for x, y in zip(original[:4], repaired[:4]))
    if stored != reproduced or not matches or original[4:] != repaired[4:]:
        raise StepError("D26 原始样本点估计或纳入人数与既有主分析汇总不一致。")
    return repaired


def proof(ctx, sap_digest, report):
    checksum = sha256(primary.pipeline_proof(ctx, sap_digest).encode("ascii"))
    checksum.update(Path(__file__).read_bytes())
    checksum.update(report.encode("utf-8"))
    return checksum.hexdigest()


def diagnostic(ctx, baseline, risk, weights, settings, supplement):
    outcome = simulated(ctx, baseline)
    estimate_outcome(baseline, weights, outcome)
    ctx.log_progress("开始复跑原流程的假结局 Bootstrap。")
    samples, failures, histogram = bootstrap_run(ctx, baseline, risk, outcome, settings, supplement)
    lines = [DIAGNOSTIC_TITLE, "", "## 原流程假结局", "", *failure_rows(ctx, histogram), "",
             f"- 有效重复　{ctx.mask(len(samples))}", f"- 拟合失败　{ctx.mask(failures)}",
             f"- 总尝试　{ctx.mask(len(samples) + failures)}"]
    save(ctx.aggregate("d26_failures"), lines)


def validation(ctx, sap_digest, baseline, risk, original, repaired, settings, supplement, report):
    diagnostics = ctx.aggregate("d26_failures")
    if not diagnostics.is_file():
        raise StepError("缺少原流程假结局 Bootstrap 失败诊断。")
    original_diagnostics = diagnostics.read_text(encoding="utf-8").split(VALIDATION_TITLE, 1)[0].rstrip()
    counts = tuple(re.search(rf"(?m)^- {label}　(\d+)\s*$", original_diagnostics)
                   for label in ("有效重复", "拟合失败", "总尝试"))
    if (any(match is None for match in counts) or int(counts[0][1]) != primary.parameters(ctx)["bootstrap_replicates"]
            or int(counts[0][1]) + int(counts[1][1]) != int(counts[2][1])):
        raise StepError("原流程假结局 Bootstrap 的汇总计数未通过校验。")
    verify_point(ctx, baseline, original, repaired, load_outcome(ctx, baseline), report)
    ctx.log_progress("原始样本点估计逐项通过四位小数复核。开始修正后的假结局 Bootstrap。")
    outcome = simulated(ctx, baseline)
    estimate_outcome(baseline, repaired, outcome)
    samples, failures, histogram = bootstrap_run(
        ctx, baseline, risk, outcome, settings, supplement, numerical=ctx.d26["numerical"],
    )
    attempts = len(samples) + failures
    rate = failures / attempts
    passed = rate <= ctx.d26["maximum_failure_rate"]
    rate_display = f"{rate:.2%}" if failures >= ctx.config["privacy"]["min_cell"] else "低频遮盖"
    lines = [original_diagnostics, "", VALIDATION_TITLE, "",
             "- 原始样本的两项标准化风险、风险差、风险比均通过四位小数复核。",
             f"- 假结局有效重复　{ctx.mask(len(samples))}",
             f"- 假结局拟合失败　{ctx.mask(failures)}", f"- 总尝试　{ctx.mask(attempts)}",
             f"- 假结局失败率　{rate_display}",
             f"- 失败率门槛　{'通过' if passed else '未通过'}", "", *failure_rows(ctx, histogram)]
    if not passed:
        lines.extend(["", "假结局失败率超过 D26 门槛，未重跑真实结局 Bootstrap。既有主分析置信区间作废。"])
    save(diagnostics, lines)
    if passed:
        save(ctx.gate_path, [proof(ctx, sap_digest, report)])


def real(ctx, sap_digest, baseline, risk, original, repaired, settings, supplement, report):
    if (not ctx.gate_path.is_file()
            or ctx.gate_path.read_text(encoding="utf-8").strip() != proof(ctx, sap_digest, report)):
        raise StepError("当前代码、配置和主分析报告缺少通过 D26 门槛的验证记录。")
    historical = historic_point_and_interval(report)
    old_failures = historical_failures(report)
    outcome = load_outcome(ctx, baseline)
    fit = verify_point(ctx, baseline, original, repaired, outcome, report)
    ctx.log_progress("D26 门槛通过。开始真实结局 Bootstrap。")
    replicates, failures, _ = bootstrap_run(
        ctx, baseline, risk, outcome, settings, supplement, numerical=ctx.d26["numerical"],
    )
    ctx.failures = failures
    count = len(replicates)
    original_rate = old_failures / (count + old_failures)
    new_rate = (f"{failures / (count + failures):.2%}"
                if failures >= ctx.config["privacy"]["min_cell"] else "低频遮盖")
    lines = primary.format_result(ctx, fit, replicates, primary.parameters(ctx)["interval_percentiles"])
    lines[:2] = ["| 指标 | 估计值 | 原流程 95% CI（作废） | D26 95% CI |", "|---|---:|---:|---:|"]
    for index, (_, interval) in enumerate(historical, start=2):
        fields = lines[index].split(" | ")
        fields.insert(2, interval)
        lines[index] = " | ".join(fields)
    lines.extend(["", f"- 原流程 Bootstrap 不收敛次数　{ctx.mask(old_failures)}",
                  f"- 原流程 Bootstrap 失败率　{original_rate:.2%}",
                  f"- D26 Bootstrap 失败率　{new_rate}"])
    save(ctx.aggregate("primary"), ["# TASK_04 24 h 主分析", "", *lines])


def action(ctx):
    if ctx.mode in ("diagnostic", "validation"):
        ctx.gate_path.unlink(missing_ok=True)
    sap_digest = primary.checked_sap(ctx)
    if ctx.d26["maximum_failure_rate"] != 0.05 or ctx.d26["point_decimals"] != 4:
        raise StepError("D26 的验证参数与研究者批准的要求不一致。")
    ctx.check_space()
    baseline, risk, settings, supplement = load_design(ctx)
    weights = fit_weights(baseline, risk, settings, supplement)
    verify_full_sample(ctx, weights)
    if ctx.mode == "diagnostic":
        diagnostic(ctx, baseline, risk, weights, settings, supplement)
    else:
        report = ctx.aggregate("primary").read_text(encoding="utf-8")
        repaired = fit_weights(baseline, risk, settings, supplement, numerical=ctx.d26["numerical"]["weights"])
        stage = validation if ctx.mode == "validation" else real
        stage(ctx, sap_digest, baseline, risk, weights, repaired, settings, supplement, report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("diagnostic", "validation", "real"))
    mode = parser.parse_args().mode
    label = {"diagnostic": "TASK_04 D26 原流程复跑", "validation": "TASK_04 D26 修正验证",
             "real": "TASK_04 D26 真实结局"}[mode]
    raise SystemExit(run_step(Path(__file__).name, label, action,
                              context_type=lambda path, name: Context(path, name, mode)))

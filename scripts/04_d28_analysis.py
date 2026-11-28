"""Run the D28 primary intervals and the separately gated S16 sensitivity analysis."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import subprocess

import numpy as np

from task01_common import run_step
from task03_common import Context as Task03Context
from task03_common import StepError
from task04_endpoint import estimate_outcome, load_outcome
from task04_weights import fit_weights, load_design, verify_full_sample


primary = import_module("04_primary_analysis")
prior = import_module("04_d26_bootstrap")
S16_TITLE = "## 敏感性分析 S16"
MAIN_INTERVAL = "主 95% CI（患者聚类三明治）"
FORMATS = ("{:.2%}", "{:.2%}", "{:.2f} 个百分点", "{:.3f}")


class Context(Task03Context):
    def __init__(self, config_path, name, mode):
        super().__init__(config_path, name)
        self.mode = mode
        self.config_path = config_path
        self.analysis04 = self.config["task_04"]
        self.d28 = self.analysis04["d28"]
        self.files.update(self.analysis04["files"] | self.d28["files"])
        self.log_path = self._file("logs", self.files[f"d28_{mode}_log"])
        self.gate_path = self._file("logs", self.files["s16_gate"])
        self.amendment = self._file("root", self.files["amendment"])

    def write_section(self, title, outcome, started):
        # Each stage validates its calculations before replacing the shared report.
        pass


def display(values):
    a, b, difference, ratio = values[:4]
    return tuple(fmt.format(value) for fmt, value in zip(FORMATS, (a, b, 100 * difference, ratio), strict=True))


def interval_display(bounds):
    lower, upper = map(display, bounds)
    return tuple(f"{left} 至 {right}" for left, right in zip(lower, upper, strict=True))


def historical_report(ctx):
    root = ctx.paths["root"]
    relative = ctx.aggregate("primary").relative_to(root).as_posix()
    result = subprocess.run(
        ["git", "cat-file", "blob", f"{ctx.d28['historical_primary_commit']}:{relative}"],
        cwd=root, capture_output=True, check=False,
    )
    if result.returncode:
        raise StepError("缺少原始主分析报告的 Git 版本。")
    return result.stdout.decode("utf-8-sig")


def main_report(ctx, baseline, risk, settings, supplement, report):
    from task04_d28_interval import estimate_main_intervals

    historical = historical_report(ctx)
    locked_rows = prior.historic_point_and_interval(historical)
    weights = fit_weights(baseline, risk, settings, supplement)
    verify_full_sample(ctx, weights)
    outcome = load_outcome(ctx, baseline)
    original = estimate_outcome(baseline, weights, outcome)
    fit, bounds = estimate_main_intervals(baseline, weights, outcome, confidence_level=ctx.d28["confidence_level"])
    if (display(original) != tuple(row[0] for row in locked_rows)
            or tuple(f"{v:.4f}" for v in fit[:4]) != tuple(f"{v:.4f}" for v in original[:4])
            or fit[4:] != original[4:] or bounds.shape != (2, 4) or not np.isfinite(bounds).all()
            or np.any(bounds[0] > original[:4]) or np.any(bounds[1] < original[:4])):
        raise StepError("D28 的原始点估计或主区间复核失败。")

    lines = ["# TASK_04 24 h 主分析", "", f"| 指标 | 锁定点估计 | {MAIN_INTERVAL} | v1.0 Bootstrap 95% CI（作废） |",
             "|---|---:|---:|---:|"]
    for metric, new_interval, (point, old_interval) in zip(prior.METRICS, interval_display(bounds), locked_rows, strict=True):
        lines.append(f"| {metric} | {point} | {new_interval} | {old_interval} |")
    clones, patients, unknown = fit[4:]
    failed = prior.historical_failures(historical)
    attempts = primary.parameters(ctx)["bootstrap_replicates"] + failed
    lines.extend(["", f"- 纳入结局模型的克隆数　{ctx.mask(clones)}",
                  f"- 纳入结局模型的患者数　{ctx.mask(patients)}",
                  f"- 出院去向未知的患者数　{ctx.mask(unknown)}", "",
                  "同一患者的克隆计入同一聚类。最终权重、组内截断和观测基线标准化分布视为固定。"
                  "标准化风险和风险差用 delta 法，风险比在对数尺度作 delta 法后回变换。",
                  f"v1.0 Bootstrap 的 {ctx.mask(failed)} / {ctx.mask(attempts)} 次尝试拟合失败后被补抽（{failed / attempts:.2%}），"
                  "旧区间全部作废。", "", "[补充统计方法](04_supplementary_methods.md)"])
    main = "\n".join(lines).rstrip()
    old_main, heading, existing_s16 = report.partition(f"\n{S16_TITLE}\n")
    if heading and main == old_main.rstrip():
        lines += ["", S16_TITLE, existing_s16.rstrip()]
    else:
        ctx.gate_path.unlink(missing_ok=True)
        lines += ["", S16_TITLE, "", "等待假结局验证。"]
    prior.save(ctx.aggregate("primary"), lines)
    ctx.log_progress("锁定点估计已复核，患者聚类主区间已写入汇总。")


def split_main(report):
    main, heading, extra = report.partition(f"\n{S16_TITLE}\n")
    if not heading or MAIN_INTERVAL not in main:
        raise StepError("缺少已完成的 D28 主区间。")
    return main.rstrip(), extra.strip()


def gate_proof(ctx, sap_digest, content):
    checksum = sha256(primary.pipeline_proof(ctx, sap_digest).encode("ascii"))
    script_root = Path(__file__).parent
    files = (Path(__file__), ctx.amendment,
             *(script_root / name for name in ("task04_jeffreys.py", "task04_s16.py")))
    for path in files:
        checksum.update(sha256(path.read_bytes()).digest())
    checksum.update(content.encode("utf-8"))
    return checksum.hexdigest()


def s16_bootstrap(ctx, baseline, risk, outcome, settings, supplement, *, fake):
    from task04_bootstrap import bootstrap

    params = primary.parameters(ctx)
    count = params["bootstrap_replicates"]
    samples, failures, histogram = bootstrap(
        baseline, risk, outcome, settings, supplement, repetitions=count,
        seed=params["bootstrap_seed"], workers=params["bootstrap_workers"],
        log=ctx.log_progress, privacy_threshold=ctx.config["privacy"]["min_cell"], diagnostics=True,
        s16_options=ctx.d28["penalized_options"], fixed_attempts=fake,
    )
    valid_count = count - failures if fake else count
    if samples.shape != (valid_count, 4) or not np.isfinite(samples).all() or sum(histogram.values()) != failures:
        raise StepError("S16 的重复样本或失败计数未通过校验。")
    return samples, failures


def failure_line(ctx, count, failures, *, fake):
    minimum = ctx.config["privacy"]["min_cell"]
    attempts = count if fake else count + failures
    if failures < minimum:
        rate = f"<{minimum / count:.2%}"
        return f"失败率 {rate}（失败次数 {ctx.mask(failures)}）"
    return f"失败率 {failures / attempts:.2%}（{ctx.mask(failures)} / {ctx.mask(attempts)} 次尝试）"


def simulation(ctx, sap_digest, baseline, risk, settings, supplement, main):
    ctx.gate_path.unlink(missing_ok=True)
    outcome = prior.simulated(ctx, baseline)
    ctx.log_progress("开始 S16 的 500 次假结局尝试。")
    samples, failures = s16_bootstrap(ctx, baseline, risk, outcome, settings, supplement, fake=True)
    count = len(samples) + failures
    passed = failures / count <= ctx.d28["maximum_failure_rate"]
    summary = f"- 假结局共 {count} 次尝试，{failure_line(ctx, count, failures, fake=True)}。"
    result = "假结局验证通过，待运行真实结局。" if passed else "S16 不可估计。假结局失败率超过 5% 门槛。"
    prior.save(ctx.aggregate("primary"), [main, "", S16_TITLE, "", summary, "", result])
    if passed:
        prior.save(ctx.gate_path, [gate_proof(ctx, sap_digest, f"{main}\n{summary}")])


def real(ctx, sap_digest, baseline, risk, settings, supplement, main, extra):
    from task04_s16 import estimate_s16

    summary = next((line for line in extra.splitlines() if line.startswith("- 假结局共 ")), None)
    if (summary is None or not ctx.gate_path.is_file()
            or ctx.gate_path.read_text(encoding="utf-8").strip() != gate_proof(ctx, sap_digest, f"{main}\n{summary}")):
        raise StepError("S16 缺少当前代码、主区间和假结局结果对应的通过记录。")
    outcome = load_outcome(ctx, baseline)
    ctx.log_progress("S16 假结局验证通过，开始真实结局拟合。")
    fit = estimate_s16(baseline, risk, outcome, settings, supplement, penalized_options=ctx.d28["penalized_options"])
    samples, failures = s16_bootstrap(ctx, baseline, risk, outcome, settings, supplement, fake=False)
    bounds = np.percentile(samples, primary.parameters(ctx)["interval_percentiles"], axis=0)
    rows = ["| 指标 | S16 点估计 | 95% Bootstrap 百分位 CI |", "|---|---:|---:|"]
    for metric, point, interval in zip(prior.METRICS, display(fit), interval_display(bounds), strict=True):
        rows.append(f"| {metric} | {point} | {interval} |")
    real_status = f"- 真实结局取得 {ctx.mask(len(samples))} 次有效重复，{failure_line(ctx, len(samples), failures, fake=False)}。"
    prior.save(ctx.aggregate("primary"), [main, "", S16_TITLE, "", summary, real_status, "", *rows])


def action(ctx):
    sap_digest = primary.checked_sap(ctx)
    if (not ctx.amendment.is_file() or not ctx.aggregate("supplementary_methods").is_file()
            or ctx.d28["confidence_level"] != 0.95 or ctx.d28["maximum_failure_rate"] != 0.05):
        raise StepError("D28 修订记录、补充方法或分析参数不完整。")
    report = ctx.aggregate("primary").read_text(encoding="utf-8")
    ctx.check_space()
    baseline, risk, settings, supplement = load_design(ctx)
    if ctx.mode == "main":
        main_report(ctx, baseline, risk, settings, supplement, report)
        return
    main, extra = split_main(report)
    if ctx.mode == "simulation":
        simulation(ctx, sap_digest, baseline, risk, settings, supplement, main)
    else:
        real(ctx, sap_digest, baseline, risk, settings, supplement, main, extra)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("main", "simulation", "real"))
    mode = parser.parse_args().mode
    title = {"main": "TASK_04 D28 主区间", "simulation": "TASK_04 S16 假结局验证", "real": "TASK_04 S16 真实结局"}[mode]
    raise SystemExit(run_step(Path(__file__).name, title, action,
                              context_type=lambda path, name: Context(path, name, mode)))

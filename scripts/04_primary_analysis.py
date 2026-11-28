"""Run the locked SAP's simulated or real TASK_04 primary analysis locally."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from time import monotonic

import numpy as np
import pandas as pd

from task01_common import run_step as local_run
from task03_common import Context as Task03Context
from task03_common import StepError, write_atomic


PIPELINE_SCRIPTS = (
    "04_primary_analysis.py", "task04_weights.py", "task04_endpoint.py", "task04_bootstrap.py",
    "03e_design_diagnostics.py", "task03_d15.py", "task03_firth.py", "task03_common.py",
    "task02_common.py", "task01_common.py",
)


class Context(Task03Context):
    def __init__(self, config_path, script_name, mode):
        super().__init__(config_path, script_name)
        self.mode = mode
        self.analysis04 = self.config["task_04"]
        self.files.update(self.analysis04["files"])
        self.log_path = self._file("logs", self.files[f"{mode}_log"])
        self.summary_path = self.aggregate(mode)
        self.config_path = config_path
        self.gate_path = self._file("logs", self.files["simulation_gate"])
        self.started_monotonic = monotonic()
        self.failures = None
        self.proof = None

    def write_section(self, title, outcome, started):
        passed = outcome == "通过。"
        if self.mode == "simulation":
            elapsed = round(monotonic() - self.started_monotonic)
            hours, remainder = divmod(elapsed, 3600)
            minutes, seconds = divmod(remainder, 60)
            displayed_fails = "未完成统计" if self.failures is None else self.mask(self.failures)
            fields = [
                f"- 流程状态　{'已跑通' if passed else '未跑通'}",
                f"- 运行时长　{hours:02d}:{minutes:02d}:{seconds:02d}",
                f"- Bootstrap 不收敛次数　{displayed_fails}",
            ]
        else:
            fields = self.details if passed else [f"{outcome}"]
        write_atomic(self.summary_path, lambda file: file.write(f"# {title}\n\n" + "\n".join(fields) + "\n"))
        if self.mode == "simulation" and passed:
            write_atomic(self.gate_path, lambda file: file.write(self.proof + "\n"))


def checked_sap(ctx):
    root = ctx.paths["root"]
    relative = ctx.analysis04["files"]["locked_sap"]
    path = (root / relative).resolve()
    manifest = ctx.aggregate("sap_lock")
    if not path.is_relative_to(root) or not path.is_file() or not manifest.is_file():
        raise StepError("缺少锁定 SAP 或 Git 锁定记录。")
    record = manifest.read_text(encoding="utf-8")
    commit = re.search(r"Git 提交 `([0-9a-f]{40})`", record)
    digest = re.search(r"SHA-256 `([0-9a-f]{64})`", record)
    if not commit or not digest:
        raise StepError("SAP 锁定记录缺少提交号或 SHA-256。")
    source = path.read_bytes()
    if sha256(source).hexdigest() != digest[1]:
        raise StepError("工作区锁定 SAP 的 SHA-256 校验失败。")
    git = subprocess.run(
        ["git", "cat-file", "blob", f"{commit[1]}:{relative}"],
        cwd=root, capture_output=True, check=False,
    )
    if git.returncode or git.stdout != source:
        raise StepError("Git 提交中的 SAP 与锁定文件不一致。")
    return digest[1]


def pipeline_proof(ctx, sap_digest):
    checksum = sha256(sap_digest.encode("ascii"))
    base = Path(__file__).resolve().parent
    dependencies = [ctx.config_path, *(base / name for name in PIPELINE_SCRIPTS)]
    for index, path in enumerate(dependencies):
        if not path.is_file():
            raise StepError("缺少主分析脚本或配置。")
        checksum.update(str(index).encode("ascii"))
        checksum.update(b":")
        checksum.update(sha256(path.read_bytes()).digest())
    return checksum.hexdigest()


def parameters(ctx):
    result = ctx.analysis04["analysis"]
    if (result["bootstrap_replicates"] != 500 or result["simulation_probability"] != 0.30
            or result["interval_percentiles"] != [2.5, 97.5]):
        raise StepError("第一阶段参数与已批准的 SAP 或假结局要求不一致。")
    return result


def format_result(ctx, fit, bootstrap, interval):
    bounds = np.percentile(bootstrap, interval, axis=0)
    names = ("策略 A 标准化风险", "策略 B 标准化风险", "风险差（A − B）", "风险比（A / B）")
    display = (
        lambda x: f"{x:.2%}", lambda x: f"{x:.2%}",
        lambda x: f"{100 * x:.2f} 个百分点", lambda x: f"{x:.3f}",
    )
    lines = ["| 指标 | 估计值 | 95% CI |", "|---|---:|---:|"]
    for index, (name, fmt) in enumerate(zip(names, display, strict=True)):
        lines.append(f"| {name} | {fmt(fit[index])} | {fmt(bounds[0, index])} 至 {fmt(bounds[1, index])} |")
    clones, patients, unknown = fit[4:]
    lines.extend([
        "",
        f"- 纳入结局模型的克隆数　{ctx.mask(clones)}",
        f"- 纳入结局模型的患者数　{ctx.mask(patients)}",
        f"- 出院去向未知的患者数　{ctx.mask(unknown)}",
        f"- Bootstrap 不收敛次数　{ctx.mask(ctx.failures)}",
        "",
        "区间为 500 次成功的患者级 bootstrap 的百分位区间。"
        "标准化采用定稿主队列的基线分布，出院去向未知者参与权重估计及标准化。",
    ])
    return lines


def run_analysis(ctx):
    if ctx.mode == "simulation":
        ctx.gate_path.unlink(missing_ok=True)
    sap_digest = checked_sap(ctx)
    proof = pipeline_proof(ctx, sap_digest)
    if ctx.mode == "primary":
        simulation = ctx.aggregate("simulation")
        if (not ctx.gate_path.is_file() or ctx.gate_path.read_text(encoding="utf-8").strip() != proof
                or not simulation.is_file() or "流程状态　已跑通" not in simulation.read_text(encoding="utf-8")):
            raise StepError("缺少用于当前 SAP、脚本和配置的完整假结局通过记录。")

    from task04_bootstrap import bootstrap
    from task04_endpoint import estimate_outcome, load_outcome
    from task04_weights import fit_weights, load_design, verify_full_sample

    config = parameters(ctx)
    ctx.check_space()
    baseline, risk, settings, supplement = load_design(ctx)
    weights = fit_weights(baseline, risk, settings, supplement)
    verify_full_sample(ctx, weights)
    if ctx.mode == "simulation":
        rng = np.random.default_rng(config["simulation_seed"])
        outcome = pd.Series(rng.binomial(1, config["simulation_probability"], size=len(baseline)), index=baseline.index)
    else:
        outcome = load_outcome(ctx, baseline)
    fit = estimate_outcome(baseline, weights, outcome)
    ctx.log_progress("全队列权重已复核。开始患者级 bootstrap。")
    replicates, ctx.failures = bootstrap(
        baseline, risk, outcome, settings, supplement,
        repetitions=config["bootstrap_replicates"], seed=config["bootstrap_seed"], workers=config["bootstrap_workers"],
        log=ctx.log_progress, privacy_threshold=ctx.config["privacy"]["min_cell"],
    )
    if replicates.shape != (config["bootstrap_replicates"], 4) or not np.isfinite(replicates).all():
        raise StepError("Bootstrap 缺少要求数量的有效四项估计。")
    if ctx.mode == "simulation":
        ctx.proof = proof
        return []
    return format_result(ctx, fit, replicates, config["interval_percentiles"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("simulation", "primary"))
    mode = parser.parse_args().mode
    label = "TASK_04 假结局流程验证" if mode == "simulation" else "TASK_04 24 h 主分析"
    raise SystemExit(local_run(Path(__file__).name, label, run_analysis,
                               context_type=lambda path, name: Context(path, name, mode)))

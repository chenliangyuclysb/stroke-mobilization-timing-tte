"""Build the local TASK_02 cohort and publish the aggregate eligibility flow."""

from argparse import ArgumentParser
from pathlib import Path

from task02_cohort import cohort_aggregates, make_cohort, write_flow
from task02_common import run_step


def action(ctx):
    with ctx.connect() as db:
        cohort_count = make_cohort(ctx, db)
        ctx.copy_parquet(db, "SELECT * FROM cohort_final", ctx.derived("cohort"))
        write_flow(ctx, db, cohort_count)
    ctx.details.extend([
        f"队列含 {ctx.mask(cohort_count)} 名患者，每人保留一次符合规则的住院。",
        "已核验患者、住院和 ICU 住院键的唯一性。入选和排除人数见流程表。",
        "可能院内或围手术期卒中按结构化入院类型与来源标记，关键词复核留待 TASK_03。",
    ])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--skip-outcomes", action="store_true")
    arguments = parser.parse_args()
    if arguments.aggregate_only:
        return run_step(
            Path(__file__).name, "2.0.2 队列相关汇总",
            lambda ctx: cohort_aggregates(ctx, include_outcomes=not arguments.skip_outcomes),
        )
    if arguments.skip_outcomes:
        parser.error("--skip-outcomes 仅用于 --aggregate-only。")
    return run_step(Path(__file__).name, "2.1 队列", action)


if __name__ == "__main__":
    raise SystemExit(main())

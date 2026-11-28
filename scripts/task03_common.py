"""Local execution and safe output paths for TASK_03."""

from task02_common import Context as Task02Context
from task02_common import StepError, sql_identifier, sql_literal, write_atomic
from task01_common import run_step as run_with_context


class Context(Task02Context):
    def __init__(self, config_path, script_name, summary_key=None):
        super().__init__(config_path, script_name)
        prior_files = self.task['files']
        self.task = self.config['task_03']
        self.files = prior_files | self.task['files']
        self.summary_path = (self.aggregate(summary_key) if summary_key is not None
                             else self._file('out_aggregate', self.task['summary_file']))

    def derived(self, key):
        return self._file('derived', self.files[key])

    def aggregate(self, key):
        return self._file('out_aggregate', self.files[key])

    def review_file(self, key):
        return self._file('out_review_local', self.files[key])

    def copy_parquet(self, db, query, target):
        restricted = set(self.task['restricted_analysis_columns'])
        headers = db.execute(f'DESCRIBE ({query})').fetchall()
        if restricted.intersection(row[0].casefold() for row in headers):
            raise StepError('阶段一分析表包含结局字段，停止写入。')
        return super().copy_parquet(db, query, target)

    def write_section(self, title, outcome, started):
        if not self.summary_path.is_file():
            write_atomic(self.summary_path, lambda handle: handle.write('# TASK_03 全队列预审计\n'))
        super().write_section(title, outcome, started)


def run_step(script_name, title, action, *, summary_key=None):
    return run_with_context(script_name, title, action, context_type=lambda path, name: Context(path, name, summary_key))

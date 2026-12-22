"""The report of a Worker run."""

import json
import os

from common.markdown import as_code, table_lines
from common.progress_reporter import ProgressReporter
from common.result import Result


class RunReport:
    """How every target of a run ended, from the saved plan and results."""

    def __init__(self, scenario, plan):
        self.scenario = scenario
        self.plan = plan
        self.run_id = os.environ["GITHUB_RUN_ID"]
        self.attempt = os.environ["GITHUB_RUN_ATTEMPT"]
        # A plan without `head` was saved before it was checked.
        self.was_planned = "head" in plan and "refused" not in plan
        planned = plan["targets"] if self.was_planned else []
        self.targets = [scenario.target_type.from_dict(target) for target in planned]
        self.results = {target.id: Result.load(target) for target in self.targets}

    @property
    def achieved(self):
        """Whether every target met its goal."""
        return self.was_planned and all(result and result.goal_met for result in self.results.values())

    def to_markdown(self):
        lines = self._target_lines() if self.was_planned else self._refusal_lines()
        return "\n".join([f"# {self.scenario.title}", "", *lines]) + "\n"

    def _refusal_lines(self):
        reason = self.plan.get("refused") or "planning failed before the plan was saved; see the run's log"
        return [f"No target was started in run {self.run_id}, attempt {self.attempt}: {as_code(reason)}"]

    def _target_lines(self):
        notice = [self.scenario.notice, ""] if self.scenario.notice else []
        return [
            *notice,
            f"- Run: {self.run_id}, attempt {self.attempt}",
            f"- Commit: `{self.plan['head']}`",
            f"- Continues run: {self.plan.get('continues') or 'none'}",
            f"- Why: {as_code(self.plan.get('reason') or 'dispatched by a person')}",
            f"- Every goal met: {json.dumps(self.achieved)}",
            "",
            *table_lines([self._row(target) for target in self.targets]),
            "",
            self._next_steps(),
        ]

    def _row(self, target):
        result = self.results[target.id]
        return {
            "Target": target.id,
            "Status": result.status if result else "missing",
            **self.scenario.report_columns(target, result),
            "Resume from": as_code(ProgressReporter().last_checkpoint(target.id)),
        }

    def _next_steps(self):
        issue = self.plan.get("issue", "")
        targets = json.dumps([target.to_dict() for target in self.targets], separators=(",", ":"))
        start_over = (
            f"Start over with `gh workflow run {self.scenario.worker_workflow}.yml -f issue={issue} "
            f"-f targets='{targets}'`."
        )
        if all(result and result.outcome.is_final for result in self.results.values()):
            return start_over
        # On a thread only the commands are named, because a rerun from outside ignores a pause.
        retry = (
            f"`/shepherd retry {self.run_id}`, or `/shepherd resume {self.run_id}` after a pause"
            if issue
            else f"`gh run rerun {self.run_id} --failed`"
        )
        return f"Run the unfinished targets again with {retry}. {start_over}"

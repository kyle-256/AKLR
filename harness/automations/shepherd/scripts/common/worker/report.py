"""What a run achieved, for people and for the jobs that follow."""

import json

from common.worker.contract import Status

NEXT_STEP = {
    Status.SUCCESS: "done",
    Status.UNMET: "finished without meeting its goal, needs a decision",
    Status.STOPPED: "stopped on purpose, not retried, needs a decision",
    Status.FAILURE: "failed, rerun with the command below",
    Status.INTERRUPTED: "interrupted, rerun with the command below",
    Status.MISSING: "no result uploaded, rerun with the command below",
}


class Report:
    """A run's plan next to the latest result of each target."""

    def __init__(self, scenario, plan, results, run_id, attempt):
        self.scenario = scenario
        self.plan = plan
        self.results = results
        self.run_id = run_id
        self.attempt = attempt
        self.statuses = {target.id: self._status(target) for target in plan.targets}

    @classmethod
    def from_artifacts(cls, scenario, artifacts, head):
        plan = artifacts.plan(scenario, head)
        return cls(scenario, plan, artifacts.results(plan), artifacts.run_id, artifacts.attempt)

    @property
    def status(self):
        return Status.overall(self.statuses.values())

    @property
    def complete(self):
        """Whether every target finished, so that a rerun would do nothing."""
        return all(
            target.id in self.results and self.results[target.id].outcome.finished
            for target in self.plan.targets
        )

    @property
    def deliver(self):
        return self.plan.deliver and self.status == Status.SUCCESS

    @property
    def artifact(self):
        """The report's artifact name. The suffix tells Shepherd to decide what follows, without a download."""
        unmet = any(status.needs_decision for status in self.statuses.values())
        return f"report-{self.run_id}-{self.attempt}{'-unmet' if unmet else ''}"

    def outputs(self):
        return {
            "issue": self.plan.issue,
            "deliver": self.deliver,
            "complete": self.complete,
            "status": self.status.value,
            "artifact": self.artifact,
        }

    @staticmethod
    def rejected_outputs():
        return {"issue": "", "deliver": False, "complete": False, "status": "rejected", "artifact": ""}

    def to_markdown(self):
        return "\n".join([*self._header(), "", *self._table(), "", *self._rerun()]) + "\n"

    def _status(self, target):
        return self.results[target.id].status if target.id in self.results else Status.MISSING

    def _header(self):
        plan = self.plan
        notice = [self.scenario.notice, ""] if self.scenario.notice else []
        return [
            f"# {self.scenario.report_title}",
            "",
            *notice,
            f"- Request: {plan.request}",
            f"- Planned by run: {plan.planned_by or 'none, dispatched directly'}",
            f"- Continues run: {plan.continues or 'none'}",
            f"- Head: `{plan.head}`",
            f"- Run: {self.run_id}, attempt {self.attempt}",
            f"- Issue: {f'#{plan.issue}' if plan.issue else 'none'}",
            f"- Status: {self.status.value}",
            f"- Complete: {json.dumps(self.complete)}",
            f"- Deliver: {json.dumps(self.deliver)}",
        ]

    def _table(self):
        rows = [self._row(target) for target in self.plan.targets]
        lines = [rows[0].keys(), ["---"] * len(rows[0]), *(row.values() for row in rows)]
        return [f"| {' | '.join(map(str, cells))} |" for cells in lines]

    def _row(self, target):
        result = self.results.get(target.id)
        status = self.statuses[target.id]
        return {
            "Target": target.id,
            "Status": status.value,
            "Attempt": result.produced_by.attempt if result else "-",
            "Group": target.group,
            **self.scenario.columns(target, result),
            "Next step": NEXT_STEP[status],
        }

    def _rerun(self):
        targets = json.dumps([target.to_request() for target in self.plan.targets], separators=(",", ":"))
        return [
            "## Rerun",
            "",
            "Each target shows its result from the latest attempt that uploaded one.",
            "",
            f"- Resume unfinished groups: `gh run rerun {self.run_id} --failed`",
            f"- Start a new run of the same plan: `gh workflow run {self.scenario.workflow}.yml "
            f"-f issue={self.plan.issue} -f targets='{targets}' -f deliver={json.dumps(self.plan.deliver)}`",
        ]

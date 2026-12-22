"""The class a scenario extends to plan, record and report its targets."""

import argparse
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

from common.contract import ContractError, Result, Target, require
from common.progress import ProgressReporter
from common.text import as_code

MAX_TARGETS = 64
PLAN = Path("plan.json")
RESULTS = Path("results")


def set_outputs(**values):
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.writelines(f"{name}={json.dumps(value)}\n" for name, value in values.items())


class Scenario:
    """A scenario's targets and how they are arranged and reported.

    `main` gives the scenario's script the commands `plan` and `report`. How the targets are executed is up to the
    scenario's Worker script, which reads them with `job_targets`, skips those `finished` and calls `record`.
    """

    # Set by the scenario: the title of its reports, its Worker workflow and its subclass of Target.
    title: str
    workflow: str
    target_type = Target
    # A sentence under the report's title, if it needs one.
    notice = ""

    def arrange(self, targets):
        """The targets with their planned fields filled in. By default each one gets a job of its own."""
        return [replace(target, group=index) for index, target in enumerate(targets)]

    def columns(self, target, result):
        """The scenario's report columns for a target, by heading. `result` is None when there is none."""
        return {}

    # The Worker script

    def job_targets(self):
        """The targets of this job of the matrix, from GROUP_TARGETS."""
        return [self.target_type(**target) for target in json.loads(os.environ["GROUP_TARGETS"])]

    def finished(self, target):
        """Whether an earlier attempt finished exactly this target. The workflow restores its results first."""
        result = self._result(target)
        return result is not None and result.outcome.finished

    def record(self, target, outcome, goal_met=None, details=None):
        """Save how a target ended, as soon as it ends."""
        result = Result(target=target, outcome=outcome, goal_met=goal_met, details=details or {})
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"{target.id}.json").write_text(json.dumps(result.to_json(), indent=2) + "\n")
        ProgressReporter().report(target.id, result.status)

    # The commands

    def plan(self):
        """Write plan.json from the dispatch inputs and output the Worker's matrix.

        A refused plan is written too, with the reason, for the report and for Shepherd to correct it.
        """
        inputs = json.loads(os.environ["INPUTS"])
        plan = {**inputs, "workflow": self.workflow, "head": os.environ["GITHUB_SHA"]}
        try:
            targets = self._planned_targets(inputs["targets"])
        except ValueError as error:
            PLAN.write_text(json.dumps({**plan, "refused": str(error)}, indent=2) + "\n")
            raise ContractError(error) from error
        planned = [asdict(target) for target in targets]
        PLAN.write_text(json.dumps({**plan, "targets": planned}, indent=2) + "\n")
        groups = sorted({target.group for target in targets})
        jobs = [{"group": group, "targets": [t for t in planned if t["group"] == group]} for group in groups]
        set_outputs(matrix={"include": jobs})

    def _planned_targets(self, stated):
        requested = json.loads(stated)
        require(
            isinstance(requested, list) and 1 <= len(requested) <= MAX_TARGETS,
            f"targets must be a JSON array of 1 to {MAX_TARGETS} targets",
        )
        targets = self.arrange([self.target_type.from_request(target) for target in requested])
        ids = [target.id for target in targets]
        require(len(set(ids)) == len(ids), f"target ids must be unique: {ids}")
        return targets

    def report(self):
        """Write report.md, and output whether every target reached its goal."""
        plan = json.loads(PLAN.read_text()) if PLAN.is_file() else {}
        if not plan or "refused" in plan:
            return self._report_no_plan(plan)
        targets = [self.target_type(**target) for target in plan["targets"]]
        results = {target.id: self._result(target) for target in targets}
        achieved = all(result and result.goal_met for result in results.values())
        rows = [self._row(target, results[target.id]) for target in targets]
        table = [rows[0].keys(), ["---"] * len(rows[0]), *(row.values() for row in rows)]
        requested = json.dumps([target.to_request() for target in targets], separators=(",", ":"))
        lines = [
            f"# {self.title}",
            "",
            *([self.notice, ""] if self.notice else []),
            f"- Run: {os.environ['GITHUB_RUN_ID']}, attempt {os.environ['GITHUB_RUN_ATTEMPT']}",
            f"- Commit: `{plan['head']}`",
            f"- Continues run: {plan.get('continues') or 'none'}",
            f"- Why: {as_code(plan.get('reason') or 'dispatched by a person')}",
            f"- Every goal met: {json.dumps(achieved)}",
            "",
            *(f"| {' | '.join(map(str, cells))} |" for cells in table),
            "",
            f"Resume unfinished targets with `gh run rerun {os.environ['GITHUB_RUN_ID']} --failed`, or start over with "
            f"`gh workflow run {self.workflow}.yml -f issue={plan.get('issue', '')} -f targets='{requested}'`.",
        ]
        Path("report.md").write_text("\n".join(lines) + "\n")
        set_outputs(achieved=achieved)

    def _report_no_plan(self, plan):
        reason = as_code(
            plan.get("refused") or "planning failed before the plan was saved; see the run's log"
        )
        run = f"{os.environ['GITHUB_RUN_ID']}, attempt {os.environ['GITHUB_RUN_ATTEMPT']}"
        lines = [f"# {self.title}", "", f"No target was started in run {run}: {reason}"]
        Path("report.md").write_text("\n".join(lines) + "\n")
        set_outputs(achieved=False)

    def main(self, argv=None):
        parser = argparse.ArgumentParser(description=self.title)
        parser.add_argument("command", choices=["plan", "report"])
        command = parser.parse_args(argv).command
        try:
            {"plan": self.plan, "report": self.report}[command]()
        except ContractError as error:
            sys.exit(f"{command}: {error}")

    def _result(self, target):
        """The target's saved result; None when there is none or it was saved for another plan."""
        path = RESULTS / f"{target.id}.json"
        if not path.is_file():
            return None
        result = Result.from_json(json.loads(path.read_text()), self.target_type)
        return result if result.target == target else None

    def _checkpoint(self, target):
        path = RESULTS / "checkpoints" / target.id
        return path.read_text() if path.is_file() else None

    def _row(self, target, result):
        return {
            "Target": target.id,
            "Status": result.status if result else "missing",
            **self.columns(target, result),
            "Resume from": as_code(self._checkpoint(target)),
        }

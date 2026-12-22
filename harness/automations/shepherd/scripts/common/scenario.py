"""The base class of every scenario."""

import argparse
import json
import os
import sys
from pathlib import Path

from common.progress_reporter import ProgressReporter
from common.report import RunReport
from common.result import Result
from common.target import Target

MAX_TARGETS = 64
PLAN_FILE = Path("plan.json")
REPORT_FILE = Path("report.md")


class Scenario:
    """Declares a scenario's targets and gives its Worker script and workflow what they need to run them."""

    # Declared by the scenario.
    title: str
    worker_workflow: str
    target_type = Target
    # A sentence shown under the report's title.
    notice = ""

    def group_targets(self, targets):
        """Split the targets into groups. A group shares one job; by default every target has its own.

        Raise ValueError to refuse the plan.
        """
        return [[target] for target in targets]

    def report_columns(self, target, result):
        """More columns for the target's row in the report, by heading. `result` is None when it has none."""
        return {}

    # For the Worker script.

    def assigned_targets(self):
        """The targets of the current job."""
        return [self.target_type.from_dict(target) for target in json.loads(os.environ["GROUP_TARGETS"])]

    def is_finished(self, target):
        """Whether an earlier attempt already finished the target."""
        result = Result.load(target)
        return result is not None and result.outcome.is_final

    def save_result(self, result):
        """Save and publish how a target ended. Call it as soon as the target ends."""
        result.save()
        ProgressReporter().stage(result.target.id, result.status)

    # For the workflow, which runs the scenario's module with the command `plan` or `report`.

    def main(self, argv=None):
        parser = argparse.ArgumentParser(description=self.title)
        parser.add_argument("command", choices=["plan", "report"])
        if parser.parse_args(argv).command == "plan":
            self._write_plan()
        else:
            self._write_report()

    def _write_plan(self):
        """Save the checked plan and output the matrix. A refused plan is saved with the reason."""
        inputs = json.loads(os.environ["INPUTS"])
        plan = {**inputs, "workflow": self.worker_workflow, "head": os.environ["GITHUB_SHA"]}
        try:
            targets = self._parse_targets(inputs["targets"])
            groups = self.group_targets(targets)
        except ValueError as error:
            write_json(PLAN_FILE, {**plan, "refused": str(error)})
            sys.exit(f"The plan was refused: {error}")
        write_json(PLAN_FILE, {**plan, "targets": [target.to_dict() for target in targets]})
        jobs = [
            {"group": index, "targets": [target.to_dict() for target in group]}
            for index, group in enumerate(groups)
        ]
        set_output("matrix", {"include": jobs})

    def _parse_targets(self, text):
        requested = json.loads(text)
        if not isinstance(requested, list) or not 1 <= len(requested) <= MAX_TARGETS:
            raise ValueError(f"targets must be a JSON array of 1 to {MAX_TARGETS} targets")
        targets = [self.target_type.from_dict(target) for target in requested]
        ids = [target.id for target in targets]
        if len(set(ids)) != len(ids):
            raise ValueError(f"target ids must be unique: {ids}")
        return targets

    def _write_report(self):
        """Write the report and output whether every target met its goal."""
        plan = json.loads(PLAN_FILE.read_text()) if PLAN_FILE.is_file() else {}
        report = RunReport(self, plan)
        REPORT_FILE.write_text(report.to_markdown())
        set_output("achieved", report.achieved)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def set_output(name, value):
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"{name}={json.dumps(value)}\n")

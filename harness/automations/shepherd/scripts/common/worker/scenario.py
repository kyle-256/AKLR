"""The one class a dynamic scenario extends."""

import argparse
import json
import os
import sys
from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path

from common.worker.artifacts import RunArtifacts
from common.worker.contract import ContractError, Plan, Target, require
from common.worker.job import add_summary, read_json_variable, set_outputs
from common.worker.report import Report

SCENARIOS = Path(__file__).resolve().parents[3] / "scenarios.json"
MAX_TARGETS = 64


class Scenario(ABC):
    """What distinguishes a scenario's plan and report from every other scenario's.

    `main` gives its script the commands of the workflow's plan and report jobs. How the targets are executed is
    not part of it: that is the scenario's own Worker script.
    """

    # The scenario's target class, a subclass of Target.
    target_type = Target
    # A sentence under the report's title, if it needs one.
    notice = ""

    @property
    @abstractmethod
    def name(self):
        """The scenario's name in scenarios.json."""

    @property
    @abstractmethod
    def report_title(self):
        """The title of its reports."""

    def arrange(self, targets):
        """The targets with their planned fields filled in. By default each one gets a job of its own."""
        return [replace(target, group=index) for index, target in enumerate(targets)]

    def check(self, targets):
        """Raise ContractError when arranged targets do not fit together. Subclasses call super().check() first."""
        ids = [target.id for target in targets]
        require(len(set(ids)) == len(ids), f"target ids must be unique, found a duplicate in {ids}")

    def columns(self, target, result):
        """The scenario's report columns for a target, by heading. `result` is None when there is none."""
        return {}

    @property
    def workflow(self):
        return json.loads(SCENARIOS.read_text())[self.name]["workflow"]

    def requested_targets(self, data):
        return self._targets(data, self.target_type.from_request)

    def planned_targets(self, data):
        targets = self._targets(data, self.target_type.from_json)
        self.check(targets)
        return targets

    def plan(self):
        """Write plan.json from the workflow's inputs, and output `request` and the Worker's `matrix`."""
        targets = self.arrange(self.requested_targets(read_json_variable("TARGETS")))
        self.check(targets)
        deliver = os.environ["DELIVER"]
        require(deliver in ("true", "false"), f"DELIVER must be 'true' or 'false': {deliver!r}")
        plan = Plan(
            request=os.environ["REQUEST"],
            planned_by=self._calling_run(),
            continues=os.environ["CONTINUES"],
            issue=os.environ["ISSUE"],
            deliver=deliver == "true",
            head=os.environ["GITHUB_SHA"],
            targets=targets,
        )
        Path("plan.json").write_text(json.dumps(plan.to_json(), indent=2) + "\n")
        set_outputs({"request": plan.request, "matrix": plan.matrix()})
        return 0

    def report(self, artifacts, path):
        """Write the report, the step summary and the outputs of Report.outputs().

        Evidence that breaks the contract gives status=rejected and exit code 1.
        """
        try:
            run = RunArtifacts(artifacts, os.environ["GITHUB_RUN_ID"], int(os.environ["GITHUB_RUN_ATTEMPT"]))
            report = Report.from_artifacts(self, run, os.environ["GITHUB_SHA"])
            markdown, outputs, exit_code = report.to_markdown(), report.outputs(), 0
        except ContractError as error:
            print(f"rejected: {error}", file=sys.stderr)
            markdown = f"# {self.report_title}\n\nRejected: {error}\n"
            outputs, exit_code = Report.rejected_outputs(), 1
        Path(path).write_text(markdown)
        add_summary(markdown)
        set_outputs(outputs)
        return exit_code

    def main(self, argv=None):
        parser = argparse.ArgumentParser(description=self.report_title)
        commands = parser.add_subparsers(dest="command", required=True)
        commands.add_parser("plan", help="check the dispatch inputs, write plan.json and output the matrix")
        report = commands.add_parser("report", help="check the run's artifacts and write its report")
        report.add_argument("--artifacts", default="artifacts", help="directory they were downloaded to")
        report.add_argument("--report", default="report.md", help="report file to write")
        arguments = parser.parse_args(argv)
        if arguments.command == "plan":
            return self.plan()
        return self.report(arguments.artifacts, arguments.report)

    @staticmethod
    def _targets(data, parse):
        require(
            isinstance(data, list) and 1 <= len(data) <= MAX_TARGETS,
            f"targets must be a JSON array of 1 to {MAX_TARGETS} targets",
        )
        return [parse(item) for item in data]

    @staticmethod
    def _calling_run():
        """The Shepherd run in the context gh-aw passes; empty when a person dispatched the Worker."""
        if not os.environ["AW_CONTEXT"]:
            return ""
        context = read_json_variable("AW_CONTEXT")
        require(
            isinstance(context, dict) and context.get("run_id"),
            f"AW_CONTEXT must name the calling run: {context!r}",
        )
        return context["run_id"]

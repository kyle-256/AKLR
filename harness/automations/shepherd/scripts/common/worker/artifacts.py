"""Reading a run's artifacts back.

    plan-<run_id>-<attempt>/plan.json
    result-<run_id>-<attempt>-<group>/<target id>.json
    report-<run_id>-<attempt>[-unmet]/report.md

A rerun adds artifacts and never replaces those of an earlier attempt.
"""

import json
import re
from pathlib import Path

from common.worker.contract import ContractError, Plan, Result, RunAttempt, require

PLAN = re.compile(r"plan-([1-9][0-9]*)-([1-9][0-9]*)")
RESULT = re.compile(r"result-([1-9][0-9]*)-([1-9][0-9]*)-(0|[1-9][0-9]*)")


def read_json(path):
    where = f"{path.parent.name}/{path.name}"
    require(path.is_file() and not path.is_symlink(), f"{where} is not a regular file")
    try:
        return json.loads(path.read_text())
    except ValueError as error:
        raise ContractError(f"{where} is not JSON") from error


class RunArtifacts:
    """The plan and results that one run uploaded up to one attempt, downloaded to `root`."""

    def __init__(self, root, run_id, attempt):
        self.root = Path(root)
        self.run_id = run_id
        self.attempt = attempt

    def plan(self, scenario, head):
        """The run's plan. Raises ContractError when its attempts disagree or it is for another commit."""
        # download-artifact flattens the plan when it is the only artifact.
        paths = [self.root / "plan.json"] if self._holds_only_the_plan() else self._plan_files()
        require(paths, f"no plan artifact for run {self.run_id}")
        plans = [read_json(path) for path in paths]
        require(all(plan == plans[0] for plan in plans), f"the plan artifacts of run {self.run_id} differ")
        plan = Plan.from_json(plans[0], scenario.planned_targets)
        require(plan.head == head, f"the plan is not for this run's commit {head}")
        return plan

    def results(self, plan):
        """Each target's result from the latest attempt that uploaded one, by target id."""
        targets = {target.id: target for target in plan.targets}
        results = {}
        for (attempt, group), directory in sorted(self._directories(RESULT).items()):
            for path in sorted(directory.iterdir()):
                where = f"{directory.name}/{path.name}"
                target = targets.get(path.stem) if path.suffix == ".json" else None
                require(target, f"{where} is not a planned target")
                require(group == target.group, f"{where} is not in planned group {target.group}")
                result = Result.from_json(read_json(path), type(target))
                producer = RunAttempt(request=plan.request, run_id=self.run_id, attempt=attempt)
                require(
                    result.target == target and result.produced_by == producer,
                    f"{where} does not match its artifact and plan",
                )
                results[target.id] = result
        return results

    def finished_before(self, target, request):
        """Whether an earlier attempt finished the target. A result that is not valid does not count."""
        for path in sorted(self.root.glob(f"result-{self.run_id}-*-*/{target.id}.json")):
            name = RESULT.fullmatch(path.parent.name)
            if not name or int(name[2]) >= self.attempt:
                continue
            try:
                result = Result.from_json(read_json(path), type(target))
            except ContractError:
                continue
            producer = RunAttempt(request=request, run_id=self.run_id, attempt=int(name[2]))
            if result.target == target and result.produced_by == producer and result.outcome.finished:
                return True
        return False

    def _holds_only_the_plan(self):
        return self.root.is_dir() and list(self.root.iterdir()) == [self.root / "plan.json"]

    def _plan_files(self):
        directories = self._directories(PLAN).values()
        for directory in directories:
            names = [path.name for path in directory.iterdir()]
            require(names == ["plan.json"], f"{directory.name} does not hold exactly plan.json")
        return [directory / "plan.json" for directory in directories]

    def _directories(self, wanted):
        """The artifacts whose name matches `wanted`, by the numbers after the run id. Any foreign one is an error."""
        if self._holds_only_the_plan():
            return {}
        require(self.root.is_dir(), f"no artifact directory {self.root}")
        found = {}
        for entry in sorted(self.root.iterdir()):
            name = PLAN.fullmatch(entry.name) or RESULT.fullmatch(entry.name)
            require(name and entry.is_dir() and not entry.is_symlink(), f"unexpected artifact {entry.name!r}")
            require(name[1] == self.run_id, f"{entry.name} is not from run {self.run_id}")
            require(int(name[2]) <= self.attempt, f"{entry.name} is from an attempt after {self.attempt}")
            if name.re is wanted:
                found[tuple(map(int, name.groups()[1:]))] = entry
        return found

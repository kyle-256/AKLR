"""Confirm on a GPU that the workload calls the interface an agent wrote, and take the schemas its kernels need.

The agent's code runs here, in a job without secrets. Nothing is committed unless the workload calls it.
"""

import json
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.progress.reporter import ProgressReporter, replace_file
from common.scenario import RESULTS_DIRECTORY, Outcome, Result
from inference.inference_worker import describe
from inference.plugin_scenario import PluginScenario
from inference.version import VERSION, StepFailed, Version, run_in_version, save_patch
from inference.workload_cli import VersionFailed, WorkloadCli

AGENT_PATCH = Path("plugin/plugin.patch")
CALLS = "calls.json"
ALLOWED = ("aklr/plugins/", "tests/plugins/")
# AKLR's findings that a kernel's outputs or its speed were judged, so it ran.
JUDGED = {"wrong_outputs", "numeric_mismatch", "regressed", "not_faster", "no_qualifying_workload"}
BASELINE_KERNEL = """from aklr.core.contract.registry import ContractRegistry


def run(**call):
    return ContractRegistry.default().get("{contract}").baseline.baseline(**call)
"""


class PluginCheck:
    def __init__(self, target, directory):
        self.target = target
        self.directory = directory
        self.progress = ProgressReporter()

    def run(self):
        if not AGENT_PATCH.is_file():
            raise StepFailed("the agent wrote no interface; its answer is in the summary of the run")
        subprocess.run(["git", "apply", "--index", AGENT_PATCH.resolve()], cwd=VERSION, check=True)
        changed = run_git("diff", "--cached", "--no-renames", "--name-only").splitlines()
        if refused := [path for path in changed if not path.startswith(ALLOWED)]:
            raise StepFailed(f"the agent changed files outside the plugins: {', '.join(refused)}")
        framework = self.target.workload.split("/")[2]
        own_tests = [path for path in changed if Path(path).match("test_*.py") and (VERSION / path).is_file()]
        self._stage("hook tests")
        run_in_version("hook tests", "pytest", "-q", f"tests/plugins/{framework}/test_hook.py", *own_tests)
        self._stage("running the workload")
        workload = WorkloadCli(self.target, self.directory)
        added = workload.export_schemas(self._commit(), self.target.language, changed)
        if not added:
            replace_file(RESULTS_DIRECTORY / CALLS, json.dumps(workload.calls, indent=2))
            raise StepFailed(
                f"no call reached the new interface with a Point to export; {CALLS} has those that AKLR saw"
            )
        self._stage("running the baseline")
        for schema in added:
            check_baseline(schema, self.directory / "validation" / Path(schema).stem)
        return added

    def _stage(self, name):
        self.progress.stage(self.target.id, name)

    def _commit(self):
        """The version with the interface, committed so that the benchmarks can check it out."""
        identity = ["-c", "user.name=AKLR shepherd", "-c", "user.email=shepherd@users.noreply.github.com"]
        tree = run_git("write-tree")
        return Version(run_git(*identity, "commit-tree", tree, "-p", "HEAD", "-m", "interface"))


def check_baseline(schema, report):
    """Raise StepFailed when AKLR's validation cannot run the op's Baseline, which every kernel is compared with.

    It validates a kernel that calls the Baseline. Whether that one is accurate or fast says nothing here.
    """
    text = (VERSION / schema).read_text()
    kernel = BASELINE_KERNEL.format(contract=json.loads(text)["contract_id"])
    # AKLR accepts only its own layout of a schema's text, so everything else stays as it is.
    sources = textwrap.indent(
        json.dumps([{"path": "kernel.py", "content": kernel}], indent=2), "    "
    ).strip()
    for old, new in {
        r'"language": "\w+"': '"language": "flydsl"',
        r'"entry_point": "[^"]+"': '"entry_point": "kernel.py::run"',
        r'"sources": \[\]': f'"sources": {sources}',
    }.items():
        text = re.sub(old, lambda _, new=new: new, text, count=1)
    file = VERSION / Path(schema).with_name("baseline.json")
    file.write_text(text)
    try:
        # A fault of the machine is reported like one of the Baseline, but does not repeat.
        problem = validation_problem(file, report / "first") and validation_problem(file, report / "second")
    finally:
        file.unlink()
    if problem:
        raise StepFailed(f"AKLR's validation cannot run the baseline of {schema}: {problem}")


def validation_problem(file, report):
    """Why AKLR's validation could not run the kernel in the schema file, or None."""
    command = [sys.executable, "-m", "aklr", "validate", "--validators", "bench", "--num-trials", "1"]
    done = subprocess.run([*command, "--out", report.resolve(), file.relative_to(VERSION)], cwd=VERSION)
    if not (report / "report.json").is_file():
        return f"it ended with {done.returncode} and without a report; the job's log has its output"
    (bench,) = json.loads((report / "report.json").read_text())["validators"]
    findings = [*bench["findings"], *bench["demotions"]]
    problems = [finding["detail"] for finding in findings if finding["code"] not in JUDGED]
    return next(iter([*problems, *bench.get("skipped_schemas", {}).values()]), None)


def run_git(*arguments):
    done = subprocess.run(["git", *arguments], cwd=VERSION, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def simulate(target):
    if target.simulate == "unmet":
        raise StepFailed("simulated unmet")
    schema = f"aklr/plugins/simulated/impls/{target.id}.json"
    (VERSION / schema).parent.mkdir(parents=True, exist_ok=True)
    (VERSION / schema).write_text("{}\n")
    return {schema: []}


def check(target):
    try:
        with tempfile.TemporaryDirectory(prefix="aklr-plugin-") as directory:
            schemas = simulate(target) if target.simulate else PluginCheck(target, Path(directory)).run()
    except (StepFailed, VersionFailed) as error:
        return Result(
            target=target, outcome=Outcome.SUCCESS, goal_met=False, details={"reason": describe(error)}
        )
    except Exception as error:
        return Result(target=target, outcome=Outcome.FAILURE, details={"reason": describe(error)})
    # Only these: the installation leaves files of its own in the checkout.
    save_patch(VERSION, schemas)
    details = {
        "schemas": schemas,
        "reason": "the workload calls it",
        "summary": f"interface for {target.hotspot['call_site']}",
    }
    return Result(target=target, outcome=Outcome.SUCCESS, goal_met=True, details=details)


def main():
    outcomes = []
    for target in PluginScenario().unfinished_targets():
        result = check(target)
        result.save()
        print(f"{target.id}: {result.status}, {result.details['reason']}", flush=True)
        outcomes.append(result.outcome)
    return 0 if all(outcome.is_final for outcome in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())

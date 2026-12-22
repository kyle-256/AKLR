"""Optimize one schema's kernel with the commands of harness/skills/forge-loop-campaign, then validate it.

The agent and the code it writes run as the target's own user, who can read neither the model's key nor another
target. The kernel is validated afterwards by a second user, in a fresh clone that the agent never touched.
"""

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path, PurePosixPath

from common.progress.reporter import ProgressReporter
from common.scenario import RESULTS_DIRECTORY, Outcome, Result
from kernel.isolated_user import IsolatedUser
from kernel.kernel_scenario import ROOT, find_schema

WORK_DIRECTORY = Path("/tmp/aklr-kernel")
# Written by install_tools.sh.
REVIEW_GUIDES = Path("/opt/aklr-kernel/review_guides")
MODEL = "claude-opus-5-5"
POLL_SECONDS = 30
HOUR = 3600
# A loop that crashes this often without finishing a round is given up.
MAX_CRASHES = 2
MIN_LOOP_HOURS = 0.5
DELIVERED_FILE = re.compile(r"aklr/plugins/[\w/.-]+/impls/\w+/\w+/[0-9a-f]+\.json")
WHY_THE_LOOP_ENDED = {
    "directions_exhausted": "no direction left to try",
    "budget_exhausted": "the time limit was reached",
    "force_stop": "the goal was reached",
}


class CampaignError(RuntimeError):
    """A step failed, so the target has no result."""


class KernelCampaign:
    def __init__(self, target, devices, model_url):
        self.target = target
        self.devices = devices
        self.progress = ProgressReporter()
        self.logs = RESULTS_DIRECTORY / "logs" / target.id
        self.schema_file = find_schema(target.schema)
        directory = WORK_DIRECTORY / target.id
        gpus = {"HIP_VISIBLE_DEVICES": ",".join(map(str, devices)), "GPU_ARCHS": "gfx950"}
        model = {
            "ANTHROPIC_BASE_URL": model_url,
            # The proxy replaces it.
            "ANTHROPIC_API_KEY": "none",
            "ANTHROPIC_SMALL_FAST_MODEL": MODEL,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL,
        }
        self.agent = IsolatedUser(f"kernel-agent-{devices[0]}", directory / "agent", {**gpus, **model})
        self.validator = IsolatedUser(f"kernel-validator-{devices[0]}", directory / "validator", gpus)
        self.task = self.agent.directory / "run"
        self.workspace = self.task / "workspace"
        self.experiments = self.workspace / "forge_experiments"
        self.state_file = Path("checkpoints") / f"{target.id}.state.tar.gz"

    def run(self):
        self.logs.mkdir(parents=True, exist_ok=True)
        WORK_DIRECTORY.mkdir(exist_ok=True)
        self.agent.prepare()
        try:
            state = self._restore()
            if state is None:
                self._prepare()
            is_same_run = state is not None and state["run"] == os.environ["GITHUB_RUN_ID"]
            # A later run has a time limit of its own. A retry goes on where this run's loop ended.
            hours_used = state["hours_used"] if is_same_run else 0.0
            ending = (state["ending"] if is_same_run else None) or self._optimize(hours_used)
            if not self._rounds(kept=True):
                return self._result(Outcome.STOPPED, f"{ending}, and no candidate was faster than the start")
            kernel = self._finalize()
        finally:
            self.agent.stop_everything()
        return self._validate(kernel, ending)

    def _result(self, outcome, reason, goal_met=None, points=()):
        details = {"devices": self.devices, "reason": reason, "points": list(points)}
        return Result(target=self.target, outcome=outcome, goal_met=goal_met, details=details)

    def _step(self, stage, command, hours=1.0, is_required=True):
        """Run one command of the campaign as the agent's user, logged under its stage."""
        self.progress.stage(self.target.id, stage)
        code, _ = self.agent.run(command, hours, log=self.logs / f"{stage.replace(' ', '_')}.log")
        self.agent.stop_everything()
        if code and is_required:
            raise CampaignError(f"{stage} ended with {code}")
        return code == 0

    # The skill's step 1.

    def _prepare(self):
        schema = self.agent.clone / self.schema_file.relative_to(ROOT)
        options = ["--schema-file", schema, "--run-dir", self.task, "--kernel-backend", self.target.backend]
        self._step("preparing", ["python", "harness/scripts/forge_task", "prepare", *options])

    # Steps 2 to 4.

    def _optimize(self, hours_used):
        """Run forge-loop until it ends by itself, resumed after a crash. Returns why it ended."""
        crashes = 0
        while True:
            rounds = len(self._rounds())
            hours_left = self.target.hours - hours_used
            if hours_left < MIN_LOOP_HOURS:
                return WHY_THE_LOOP_ENDED["budget_exhausted"]
            started = time.time()
            self._run_loop(hours_left, hours_used)
            hours_used += (time.time() - started) / HOUR
            reason = self._loop_ending()
            ending = WHY_THE_LOOP_ENDED.get(reason)
            self._save_state(hours_used, ending)
            if ending:
                return ending
            crashes = crashes + 1 if len(self._rounds()) == rounds else 0
            if crashes == MAX_CRASHES:
                raise CampaignError(f"forge-loop crashed twice without finishing a round: {reason}")

    def _run_loop(self, hours, hours_used):
        """One forge-loop process. The state is saved whenever a round ends."""
        # The run's record exists once the loop has started.
        is_started = bool(self.agent.read(self.experiments / "run.json"))
        script = self.task / ("forge_loop_resume.sh" if is_started else "forge_loop.sh")
        # No --gpu: it would replace the devices this target was given.
        options = ["--max-hours", round(hours, 2), "--model", MODEL, "--lanes", 1]
        options += ["--no-experience-kb", "--no-kb-warmstart", "--no-pr-kb"]
        # Left by an earlier loop: its request to stop and why it ended.
        self.agent.run(["rm", "-f", self.workspace / ".stop", self.experiments / "run_state.json"])
        started = time.time()
        reported = len(self._rounds())
        self.progress.stage(self.target.id, f"optimizing, {reported} rounds done")
        with open(self.logs / "forge_loop.log", "a") as log:
            process = self.agent.start([script, *options], stdout=log, stderr=log)
            while process.poll() is None:
                time.sleep(POLL_SECONDS)
                rounds = self._rounds()
                if len(rounds) > reported:
                    reported = len(rounds)
                    self._save_state(hours_used + (time.time() - started) / HOUR)
                    self.progress.stage(self.target.id, describe_rounds(rounds))
                    if self._has_reached_goal():
                        self.agent.run(["touch", self.workspace / ".stop"])
        self.agent.stop_everything()

    def _rounds(self, kept=False):
        lines = self.agent.read(self.experiments / "kernelforge/rounds.jsonl").splitlines()
        rounds = [json.loads(line) for line in lines]
        return [entry for entry in rounds if entry["kept"]] if kept else rounds

    def _has_reached_goal(self):
        """Whether the loop measured the goal's speedup on every Point, so that it can stop."""
        dashboard = self.agent.read(self.experiments / "dashboard.json")
        points = json.loads(dashboard)["cases"] if dashboard else []
        return self.target.speedup is not None and bool(points) and is_reached(self.target.speedup, points)

    def _loop_ending(self):
        state = self.agent.read(self.experiments / "run_state.json")
        return json.loads(state)["termination_reason"] if state else "it did not start"

    # Steps 5 and 6.

    def _finalize(self):
        """Review the kept change, stress it and return the kernel's file as (path, text)."""
        forge = ["python", "-m", "kernelforge.cli"]
        workspace = ["--workspace", self.workspace]
        # What each kept round is worth, for the review. Without it the review still runs.
        self._step("ablating", [*forge, "forge-ablate", *workspace], hours=2.5, is_required=False)
        ruff = f"python -m ruff {{}} --config {self.agent.clone}/pyproject.toml"
        lint = ["--lint", ruff.format("check --no-fix"), "--lint", ruff.format("format --check")]
        is_flydsl = self.target.backend == "flydsl"
        guides = sorted(REVIEW_GUIDES.glob("*.md")) if is_flydsl else []
        review = [option for guide in guides for option in ("--review-guide", guide)]
        finalize = [*forge, "forge-finalize", *workspace, "--model", MODEL, *lint, *review]
        self._step("reviewing", finalize, hours=3)
        self._step("stress testing", ["python", self.workspace / "driver.py", "--stress"])
        if is_flydsl:
            self._distill(forge, workspace)
        return self._publish()

    def _distill(self, forge, workspace):
        """What the run taught, as a patch of the kernel book for a person to review. The kernel does not need it."""
        patch = self.task / "knowledge_patch"
        book = self.agent.clone / "harness/skills/kernel-optimization-book"
        lint = "python maintenance/book_lint.py --errors-only --repo-root {repo}"
        options = ["--model", MODEL, "--skill-dir", book, "--out", patch, "--reference", self.agent.clone]
        options += ["--guide", "CONTRIBUTING.md", "--lint", lint]
        self._step("distilling", [*forge, "forge-distill", *workspace, *options], is_required=False)
        text = self.agent.read(patch / "knowledge_patch.diff")
        if text:
            (self.logs / "knowledge_patch.diff").write_text(text)

    def _publish(self):
        self.progress.stage(self.target.id, "publishing")
        code, output = self.agent.run(["python", "harness/scripts/forge_task", "publish", self.task])
        published = re.search(r"^published: (\S+)$", output, re.MULTILINE)
        path = published[1] if published else ""
        expected_directory = self.schema_file.relative_to(ROOT).parents[2]
        is_expected = PurePosixPath(path).is_relative_to(expected_directory) and ".." not in path
        if code or not is_expected or not DELIVERED_FILE.fullmatch(path):
            raise CampaignError(f"forge_task publish ended with {code}: {output[-300:]}")
        return path, self.agent.read(self.agent.clone / path)

    # The independent check.

    def _validate(self, kernel, ending):
        self.progress.stage(self.target.id, "validating")
        path, text = kernel
        validator = self.validator
        validator.prepare()
        base = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        validator.write(validator.clone / path, text)
        report_directory = validator.directory / "report"
        validate = ["python", "-m", "aklr", "validate", "--base", base, "--out", report_directory, path]
        log = self.logs / "validating.log"
        try:
            for command in (["git", "add", path], ["git", "commit", "-qm", "candidate"]):
                if validator.run(command, log=log)[0]:
                    raise CampaignError("the candidate could not be committed")
            is_exported = validator.run(["python", "-m", "aklr", "export", "check"], log=log)[0] == 0
            is_valid = validator.run(validate, hours=2, log=log)[0] == 0
            report = validator.read(report_directory / "report.json")
        finally:
            validator.stop_everything()
        if not report:
            raise CampaignError("aklr validate wrote no report")
        points = read_points(json.loads(report), path)
        is_accurate = bool(points) and all(point["accuracy"] == "passed" for point in points)
        if not (is_exported and is_valid and is_accurate):
            return self._result(Outcome.SUCCESS, f"{ending}, but AKLR rejected the kernel", False, points)
        saved = RESULTS_DIRECTORY / "kernels" / path
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(text)
        return self._result(Outcome.SUCCESS, ending, self._meets_goal(points, ending), points)

    def _meets_goal(self, points, ending):
        if self.target.speedup is None:
            return ending == WHY_THE_LOOP_ENDED["directions_exhausted"]
        return is_reached(self.target.speedup, points)

    # Resuming.

    def _fingerprint(self):
        """What a saved state depends on. After a change of any of these the campaign starts over."""
        inputs = [
            self.schema_file.read_bytes(),
            (ROOT / "stack.json").read_bytes(),
            self.target.backend.encode(),
        ]
        return hashlib.sha256(b"\0".join(inputs)).hexdigest()

    def _save_state(self, hours_used, ending=None):
        """Save the task for a later attempt or run to resume. A round may be running: the loop then repeats it."""
        saved = self.progress.results / self.state_file
        saved.parent.mkdir(parents=True, exist_ok=True)
        unfinished = saved.with_suffix(".tmp")
        with open(unfinished, "wb") as archive:
            exclude = ["--exclude=run/aklr_validate", "--exclude=__pycache__"]
            process = self.agent.start(
                ["tar", "-czf", "-", *exclude, "-C", self.agent.directory, "run"], stdout=archive
            )
            # 1: a file changed while it was read.
            if process.wait() not in (0, 1):
                print(f"{self.target.id}: the state was not saved", flush=True)
                unfinished.unlink()
                return
        unfinished.replace(saved)
        description = {
            "fingerprint": self._fingerprint(),
            "run": os.environ["GITHUB_RUN_ID"],
            "hours_used": hours_used,
            "ending": ending,
        }
        saved.with_suffix(".json").write_text(json.dumps(description))
        self.progress.checkpoint(self.target.id, f"round {len(self._rounds())} of run {description['run']}")

    def _restore(self):
        """Restore the newest saved state. Returns its description, or None when there is no usable one."""
        for directory in (self.progress.results, self.progress.earlier_checkpoints.parent):
            saved = directory / self.state_file
            described = saved.with_suffix(".json")
            if not saved.is_file() or not described.is_file():
                continue
            description = json.loads(described.read_text())
            if description["fingerprint"] != self._fingerprint():
                print(f"{self.target.id}: the schema or the stack changed; starting over", flush=True)
                continue
            with open(saved, "rb") as archive:
                process = self.agent.start(["tar", "-xzf", "-", "-C", self.agent.directory], stdin=archive)
                if process.wait():
                    raise CampaignError("the saved state could not be restored")
            return description
        return None


def is_reached(speedup, points):
    return all(point["speedup"] and point["speedup"] >= speedup for point in points)


def describe_rounds(rounds):
    kept = [entry for entry in rounds if entry["kept"] and entry["mean_case_speedup"]]
    best = f"best {kept[-1]['mean_case_speedup']:.3f}x" if kept else "none kept"
    return f"optimizing, {len(rounds)} rounds done, {best}"


def read_points(report, path):
    """Each Point's axes, accuracy and speedup over the baseline in the report of `aklr validate`."""
    bench = next((entry for entry in report["validators"] if entry["name"] == "bench"), {})
    evaluations = (bench.get("evaluations") or {}).get(path) or {}
    return [
        {key: evaluation.get(key) for key in ("axes", "accuracy", "speedup")}
        for evaluation in evaluations.values()
    ]

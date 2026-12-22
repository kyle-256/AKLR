"""Which Worker runs serve a request, so that each request is delegated once and continued only when it should be.

gh-aw's concurrency puts requests in line but does not tell a repeated one, and its skip-if-match searches issues, not
runs. GitHub's runs, artifacts and comments are the only state: nothing is stored here.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import cached_property
from pathlib import Path

from common.github_api import GitHubApi
from common.text import as_code

MAX_CONTINUATIONS = 3
SHEPHERD = "shepherd.lock.yml"
EVENTS = Path(__file__).resolve().parents[2] / "workflows/shepherd-events.yml"
# GitHub lets a run be rerun for 30 days after it was created and an attempt last 35.
RERUN_WINDOW = timedelta(days=30)
HISTORY = RERUN_WINDOW + timedelta(days=35)
BOT = "github-actions[bot]"
# The run-name of every Worker workflow, and of Shepherd, which adds the Worker attempt it was woken for.
TITLE = re.compile(r"[^#]+ #(\d+) \(((?:comment|run)-\d+)\)(?: resumes (\d+-\d+))?")
CONTROL = re.compile(r"/shepherd (pause|resume|cancel|retry) ([1-9]\d*)")


def worker_workflows():
    """The Worker workflow of every scenario: those whose runs shepherd-events.yml listens to."""
    names = re.search(r"^    workflows: \[(.+)\]$", EVENTS.read_text(), re.M)[1]
    return [f"{name.strip()}.yml" for name in names.split(",")]


def read_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


class Refused(Exception):
    """Why a request or a command may not go on."""


@dataclass(frozen=True)
class Delegation:
    """One Worker run that serves a request."""

    id: int
    attempt: int
    request: str
    # 0 when the request has no issue.
    issue: int
    finished: bool
    conclusion: str | None
    by_shepherd: bool
    created: datetime
    # When this attempt started: a rerun keeps the time the run was created.
    started: datetime

    @property
    def attempt_id(self):
        return f"{self.id}-{self.attempt}"


class Delegations:
    """The delegations of one repository, as they were when this object was created."""

    def __init__(self, github):
        self.github = github
        self.all = []
        self._artifact_names = {}
        for title, run in (found for workflow in worker_workflows() for found in self._runs(workflow)):
            self.all.append(
                Delegation(
                    id=run["id"],
                    attempt=run["run_attempt"],
                    request=title[2],
                    issue=int(title[1]),
                    finished=run["status"] == "completed",
                    conclusion=run["conclusion"],
                    by_shepherd=run["actor"]["type"] == "Bot",
                    created=read_time(run["created_at"]),
                    started=read_time(run["run_started_at"]),
                )
            )
        self.all.sort(key=lambda delegation: delegation.id)

    @cached_property
    def wakes(self):
        """The Shepherd runs that were woken for each Worker attempt."""
        wakes = {}
        for title, run in self._runs(SHEPHERD):
            if title[3]:
                wakes.setdefault(title[3], []).append(run["id"])
        return wakes

    def status(self, delegation):
        """How the run stands, for people."""
        if not delegation.finished:
            return "running"
        if self._refused(delegation):
            return f"refused: {self._refusal(delegation)}"
        if delegation.conclusion == "cancelled":
            until = (delegation.created + RERUN_WINDOW).strftime("%Y-%m-%d")
            controls = {"pause": f"paused, can be resumed until {until}", "cancel": "cancelled"}
            return controls.get(self._last_control(delegation), "cancelled by a time limit or on GitHub")
        if delegation.conclusion != "success":
            return "failed"
        return "every goal met" if self._met_goals(delegation) else "goals open"

    def of_request(self, request):
        """The request's delegations, oldest first, without the runs that `admit` refused."""
        return [
            delegation
            for delegation in self.all
            if delegation.request == request and not self._refused(delegation)
        ]

    def admit(self, request, issue, continues, run_id):
        """How often the request may still be continued, asked by run `run_id`; 0 when a person has to decide.

        Raises Refused for a repeated request and for one that a person stopped, even while Shepherd was planning it.
        """
        earlier = [delegation for delegation in self.of_request(request) if delegation.id < run_id]
        latest = str(earlier[-1].id) if earlier else ""
        if continues != latest:
            raise Refused(
                f"{request} was already delegated to run {latest}"
                if latest
                else f"{request} has no run {continues}"
            )
        if earlier and not earlier[-1].finished:
            raise Refused(f"run {latest} has not finished")
        stopped = self._stopped(issue, earlier[-1] if earlier else None)
        if stopped:
            raise Refused(stopped)
        if earlier and earlier[-1].conclusion == "cancelled":
            # A time limit, or a person on GitHub's page: nothing tells them apart.
            return 0
        return MAX_CONTINUATIONS + 1 - len(earlier)

    def save_checkpoints(self, request, run_id, directory):
        """Collect the last checkpoint that any earlier delegation of the request saved for each target."""
        directory.mkdir(exist_ok=True)
        for delegation in self.of_request(request):
            saved = any(name.startswith("result-") for name in self._artifacts(delegation))
            if delegation.id >= run_id or not saved:
                continue
            with tempfile.TemporaryDirectory() as results:
                try:
                    self.github.download(delegation.id, "result-*", results)
                except subprocess.CalledProcessError as error:
                    print(f"::warning::no checkpoint of run {delegation.id} is used: {error.stderr}")
                for checkpoint in Path(results).glob("*/checkpoints/*"):
                    shutil.copy(checkpoint, directory)

    def admit_wake(self, continues, run_id):
        """Raises Refused when the Shepherd run `run_id` has nothing to decide about the Worker run `continues`."""
        delegation = self._by_id(continues)
        settled = self.settled(delegation)
        if settled:
            raise Refused(f"run {continues} needs no decision: {settled}")
        if any(wake < run_id for wake in self.wakes.get(delegation.attempt_id, [])):
            raise Refused(f"Shepherd was already woken for {delegation.attempt_id}")

    def settled(self, delegation):
        """Why Shepherd has nothing to decide about a delegation; None when it has."""
        if not delegation.finished:
            return "it has not finished"
        if not delegation.by_shepherd:
            return "a person dispatched it and decides what follows"
        if self._met_goals(delegation):
            return "it met its goals"
        if self.of_request(delegation.request)[-1:] != [delegation]:
            return "it is not the request's latest delegation"
        if delegation.conclusion == "cancelled" and not delegation.issue:
            return "it was cancelled and has no issue to ask on"
        return self._stopped(delegation.issue, delegation)

    def _stopped(self, issue, delegation):
        """Why a person's decision keeps the request from going on after its latest delegation, if it has one."""
        if issue and self.github.get(f"issues/{issue}")["state"] != "open":
            return f"#{issue} is closed"
        if delegation and self._last_control(delegation) in ("pause", "cancel"):
            return f"a person stopped run {delegation.id}"
        return None

    def wake(self):
        """Wake Shepherd once for each attempt of the last week that needs a decision; return those that failed.

        It reads every recent run, not only the one that just ended, so it makes up for a lost event.
        """
        failed = []
        since = datetime.now(timezone.utc) - timedelta(days=7)
        for delegation in self.all:
            if delegation.started < since or delegation.attempt_id in self.wakes:
                continue
            try:
                if not self.settled(delegation):
                    self._dispatch_shepherd(delegation)
            except subprocess.CalledProcessError as error:
                failed.append(f"run {delegation.id}: {error.stderr}")
        return failed

    def control(self, comment, issue):
        """Apply a person's `/shepherd pause|resume|cancel|retry <run_id>`. Raises Refused with the reason to reply."""
        command = CONTROL.fullmatch(comment["body"].strip())
        if not command:
            raise Refused("use `/shepherd pause|resume|cancel|retry <run_id>`")
        action, run_id = command.groups()
        delegation = self._by_id(run_id)
        if delegation.issue != issue:
            raise Refused(f"run {run_id} is not a Worker run of this thread")
        later = [other.id for other in self.of_request(delegation.request) if other.id > delegation.id]
        if later:
            raise Refused(f"run {run_id} was continued by run {later[-1]}; control that one")
        last = self._last_control(delegation, before=comment["id"])
        if last == "cancel":
            raise Refused(f"run {run_id} was cancelled, which is final; start a new request")
        if action in ("pause", "cancel"):
            # A pause of a run that ended keeps Shepherd from continuing it.
            if action == "pause" and delegation.finished and self._met_goals(delegation):
                raise Refused(f"run {run_id} has finished and met its goals")
            if not delegation.finished:
                self.github.send("POST", f"actions/runs/{run_id}/cancel", {})
        else:
            if (action == "resume") != (last == "pause"):
                raise Refused(f"run {run_id} is {'paused: resume it' if last == 'pause' else 'not paused'}")
            # A run may succeed with a goal open. Resuming it repeats no finished target and wakes Shepherd again.
            rerun = "rerun" if delegation.conclusion == "success" else "rerun-failed-jobs"
            if (
                not delegation.finished
                or self._met_goals(delegation)
                or (action, rerun) == ("retry", "rerun")
            ):
                raise Refused(
                    f"run {run_id} has nothing to rerun: {delegation.conclusion or 'it is still running'}"
                )
            self.github.send("POST", f"actions/runs/{run_id}/{rerun}", {})
        # The reaction marks the command as applied; _last_control reads it.
        self.github.send("POST", f"issues/comments/{comment['id']}/reactions", {"content": "+1"})

    def _last_control(self, delegation, before=float("inf")):
        """The last command applied to a run: a pause and a cancel both end it as `cancelled`."""
        applied = None
        if not delegation.issue:
            return applied
        for comment in self.github.list(f"issues/{delegation.issue}/comments?per_page=100"):
            command = CONTROL.fullmatch(comment["body"].strip())
            if (
                command
                and command[2] == str(delegation.id)
                and comment["id"] < before
                and comment["created_at"] == comment["updated_at"]
                and self._was_applied(comment)
            ):
                applied = command[1]
        return applied

    def _was_applied(self, comment):
        reactions = self.github.list(f"issues/comments/{comment['id']}/reactions")
        return any(reaction["user"]["login"] == BOT and reaction["content"] == "+1" for reaction in reactions)

    def _by_id(self, run_id):
        for delegation in self.all:
            if str(delegation.id) == run_id:
                return delegation
        raise Refused(f"run {run_id} is not a recent Worker run on main")

    def _runs(self, workflow):
        """The workflow's dispatched runs on main whose title names a request, each after its parsed title."""
        since = (datetime.now(timezone.utc) - HISTORY).strftime("%Y-%m-%d")
        path = (
            f"actions/workflows/{workflow}/runs?event=workflow_dispatch&branch=main&per_page=100"
            f"&created=%3E%3D{since}"
        )
        titles = [
            (TITLE.fullmatch(run["display_title"]), run) for run in self.github.list(path, "workflow_runs")
        ]
        return [(title, run) for title, run in titles if title]

    def _refused(self, delegation):
        """Whether `admit` refused every attempt; a run that failed before it could ask was not refused."""
        refusals = [name for name in self._artifacts(delegation) if name.startswith("refused-")]
        return delegation.finished and len(refusals) == delegation.attempt

    def _refusal(self, delegation):
        with tempfile.TemporaryDirectory() as directory:
            try:
                self.github.download(delegation.id, f"refused-{delegation.attempt}", directory)
                return as_code(next(Path(directory).glob("*/refused.txt")).read_text())
            except (subprocess.CalledProcessError, StopIteration):
                return "see the run's summary"

    def _met_goals(self, delegation):
        left_open = f"goals-open-{delegation.attempt}" in self._artifacts(delegation)
        return delegation.conclusion == "success" and not left_open

    def _artifacts(self, delegation):
        if delegation.id not in self._artifact_names:
            artifacts = self.github.list(f"actions/runs/{delegation.id}/artifacts?per_page=100", "artifacts")
            self._artifact_names[delegation.id] = {artifact["name"] for artifact in artifacts}
        return self._artifact_names[delegation.id]

    def _dispatch_shepherd(self, delegation):
        inputs = {
            "issue": str(delegation.issue or ""),
            "request": delegation.request,
            "resume_run": str(delegation.id),
            "resume_attempt": str(delegation.attempt),
        }
        self.github.send(
            "POST", f"actions/workflows/{SHEPHERD}/dispatches", {"ref": "main", "inputs": inputs}
        )


def control_from_event(github):
    """Apply the command of the issue_comment event and tell its author when it was refused."""
    with open(os.environ["GITHUB_EVENT_PATH"]) as file:
        event = json.load(file)
    comment, issue = event["comment"], event["issue"]["number"]
    author = comment["user"]["login"]
    if github.get(f"collaborators/{author}/permission")["permission"] not in ("admin", "write"):
        sys.exit(f"{author} has no write permission")
    try:
        Delegations(github).control(comment, issue)
    except (Refused, subprocess.CalledProcessError) as error:
        reason = f"GitHub refused it, {error.stderr.strip()}" if hasattr(error, "stderr") else error
        github.send("POST", f"issues/{issue}/comments", {"body": f"@{author} Not applied: {reason}."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("wake", help="wake Shepherd for the runs that need a decision")
    commands.add_parser("control", help="apply the command in the event's comment")
    admit = commands.add_parser(
        "admit", help="refuse a repeated request; print how often it may be continued"
    )
    admit.add_argument("--request", required=True)
    admit.add_argument("--issue", default="")
    admit.add_argument("--continues", default="", help="the Worker run it continues")
    admit.add_argument("--by", choices=["shepherd", "worker"], required=True, help="who asks")
    arguments = parser.parse_args()

    github = GitHubApi(os.environ["GITHUB_REPOSITORY"])
    if arguments.command == "control":
        control_from_event(github)
    elif arguments.command == "wake":
        failed = Delegations(github).wake()
        if failed:
            sys.exit("\n".join(failed))
    else:
        run_id = int(os.environ["GITHUB_RUN_ID"])
        delegations = Delegations(github)
        try:
            left = delegations.admit(
                arguments.request, int(arguments.issue or 0), arguments.continues, run_id
            )
            if arguments.by == "shepherd" and arguments.continues:
                delegations.admit_wake(arguments.continues, run_id)
            # Shepherd is still woken when none is left, to ask a person.
            if arguments.by == "worker" and left < 1:
                raise Refused(f"{arguments.request} may only be continued by a person")
        except Refused as reason:
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
                summary.write(f"Refused: {reason}.\n")
            # The caller decides how its run ends; actions/plan first marks it as no delegation, with the reason.
            Path("refused.txt").write_text(str(reason))
            with open(os.environ["GITHUB_OUTPUT"], "a") as output:
                output.write("refused=true\n")
            sys.exit(0 if arguments.by == "worker" else f"Refused: {reason}")
        if arguments.by == "worker":
            delegations.save_checkpoints(arguments.request, run_id, Path("checkpoints"))
        print(left)


if __name__ == "__main__":
    main()

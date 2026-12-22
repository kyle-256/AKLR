"""A person's `/shepherd pause|resume|cancel|retry <run_id>`, applied without a model.

A pause and a cancel both end a run as `cancelled`. The command's comment, with the bot's +1, records which it was.
"""

import json
import os
import re
import subprocess
import sys

from common.github_repository import GitHubRepository
from common.worker_run_history import RefusedError, WorkerRunHistory

BOT = "github-actions[bot]"
COMMAND = re.compile(r"/shepherd (?P<action>pause|resume|cancel|retry) (?P<run_id>[1-9]\d*)")


class RunControls:
    def __init__(self, repository, history):
        self.repository = repository
        self.history = history

    def apply(self, comment, issue):
        """Apply the comment's command. Raises RefusedError with the reason to reply."""
        command = parse_command(comment)
        if not command:
            raise RefusedError("use `/shepherd pause|resume|cancel|retry <run_id>`")
        run = self.history.find(command["run_id"])
        self._check_controllable(run, issue)
        last_action = self.last_action(run, before=comment["id"])
        if last_action == "cancel":
            raise RefusedError(f"run {run.id} was cancelled, which is final; start a new request")

        if command["action"] in ("pause", "cancel"):
            self._stop(run, command["action"])
        else:
            self._rerun(run, command["action"], is_paused=last_action == "pause")
        self.repository.send("POST", f"issues/comments/{comment['id']}/reactions", {"content": "+1"})

    def last_action(self, run, before=float("inf")):
        """The last action applied to the run by a comment older than `before`, or None."""
        if not run.issue:
            return None
        last_action = None
        for comment in self.repository.list(f"issues/{run.issue}/comments?per_page=100"):
            command = parse_command(comment)
            if not command or command["run_id"] != str(run.id) or comment["id"] >= before:
                continue
            is_edited = comment["created_at"] != comment["updated_at"]
            if not is_edited and self._was_applied(comment):
                last_action = command["action"]
        return last_action

    def _check_controllable(self, run, issue):
        if run.issue != issue:
            raise RefusedError(f"run {run.id} is not a Worker run of this thread")
        latest = max((other.id for other in self.history.of_request(run.request)), default=run.id)
        if latest > run.id:
            raise RefusedError(f"run {run.id} was continued by run {latest}; control that one")

    def _stop(self, run, action):
        """Stop a running run. For a finished one the command alone keeps Shepherd from continuing it."""
        if not run.is_finished:
            self.repository.send("POST", f"actions/runs/{run.id}/cancel", {})
        elif action == "pause" and self.history.met_goals(run):
            raise RefusedError(f"run {run.id} has finished and met its goals")

    def _rerun(self, run, action, is_paused):
        if action == "resume" and not is_paused:
            raise RefusedError(f"run {run.id} is not paused")
        if action == "retry" and is_paused:
            raise RefusedError(f"run {run.id} is paused: resume it")
        if not run.is_finished:
            raise RefusedError(f"run {run.id} is still running")
        if run.conclusion != "success":
            self.repository.send("POST", f"actions/runs/{run.id}/rerun-failed-jobs", {})
        elif action == "resume" and not self.history.met_goals(run):
            self._rerun_finish_job(run)
        else:
            raise RefusedError(f"run {run.id} has nothing to rerun: every job succeeded")

    def _rerun_finish_job(self, run):
        """Report the open goals again, which wakes Shepherd, without running a target or taking a GPU."""
        jobs = self.repository.list(f"actions/runs/{run.id}/jobs?filter=latest&per_page=100", "jobs")
        # test_scenarios.py checks that every Worker workflow has this job.
        finish = next(job for job in jobs if job["name"] == "finish")
        self.repository.send("POST", f"actions/jobs/{finish['id']}/rerun", {})

    def _was_applied(self, comment):
        reactions = self.repository.list(f"issues/comments/{comment['id']}/reactions")
        return any(reaction["user"]["login"] == BOT and reaction["content"] == "+1" for reaction in reactions)


def parse_command(comment):
    return COMMAND.fullmatch(comment["body"].strip())


def main():
    """Apply the command of the issue_comment event and tell its author when it was refused."""
    with open(os.environ["GITHUB_EVENT_PATH"]) as file:
        event = json.load(file)
    comment, issue = event["comment"], event["issue"]["number"]
    author = comment["user"]["login"]
    repository = GitHubRepository(os.environ["GITHUB_REPOSITORY"])
    if repository.get(f"collaborators/{author}/permission")["permission"] not in ("admin", "write"):
        sys.exit(f"{author} has no write permission")
    try:
        RunControls(repository, WorkerRunHistory(repository)).apply(comment, issue)
        return
    except RefusedError as error:
        reason = str(error)
    except subprocess.CalledProcessError as error:
        reason = f"GitHub refused it, {error.stderr.strip()}"
    repository.send("POST", f"issues/{issue}/comments", {"body": f"@{author} Not applied: {reason}."})


if __name__ == "__main__":
    main()

"""The Worker runs of a repository. GitHub's runs and artifacts are the only record: nothing is stored here."""

import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

EVENTS_WORKFLOW = Path(__file__).resolve().parents[2] / "workflows/shepherd-events.yml"
# The run-name of every Worker workflow and of Shepherd, which adds the Worker attempt it was woken for.
RUN_TITLE = re.compile(
    r"[^#]+ #(?P<issue>\d+) \((?P<request>(?:comment|run)-\d+)\)(?: resumes (?P<resumes>\d+-\d+))?"
)
# GitHub lets a run be rerun for 30 days after it was created, and an attempt last 35.
RERUN_PERIOD = timedelta(days=30)
HISTORY_PERIOD = RERUN_PERIOD + timedelta(days=35)


class RefusedError(Exception):
    """A request or a command that may not go on, with the reason."""


@dataclass(frozen=True)
class WorkerRun:
    """The latest attempt of one Worker run."""

    id: int
    attempt: int
    # 0 when the request has no issue.
    issue: int
    # Where the request is written: comment-<id> or run-<id>.
    request: str
    is_finished: bool
    # None until the run finished.
    conclusion: str | None
    dispatched_by_shepherd: bool
    created_at: datetime
    # When the latest attempt started.
    started_at: datetime

    @property
    def attempt_id(self):
        return f"{self.id}-{self.attempt}"

    @property
    def rerun_deadline(self):
        return self.created_at + RERUN_PERIOD


@dataclass(frozen=True)
class RequestRun:
    """A run as GitHub describes it, with what its title says about the request."""

    run: dict
    issue: int
    request: str
    # The Worker attempt that Shepherd was woken for, or None.
    resumes: str | None


class WorkerRunHistory:
    """The recent Worker runs on main, oldest first, as they were when this object was created."""

    def __init__(self, repository):
        self.repository = repository
        runs = [
            self._worker_run(entry)
            for workflow in worker_workflows()
            for entry in list_request_runs(repository, workflow)
        ]
        self.runs = sorted(runs, key=lambda run: run.id)
        self._artifacts_of_runs = {}

    def find(self, run_id):
        for run in self.runs:
            if str(run.id) == run_id:
                return run
        raise RefusedError(f"run {run_id} is not a recent Worker run on main")

    def of_request(self, request):
        """The runs that serve the request, without those that were refused before they started."""
        return [run for run in self.runs if run.request == request and not self.was_refused(run)]

    def runs_before(self, run_id, request, issue):
        """The runs before `run_id` on the same issue, or of the same request when it has none."""
        return [
            run
            for run in self.runs
            if run.id < run_id and (run.issue == issue if issue else run.request == request)
        ]

    def met_goals(self, run):
        # actions/finish leaves the artifact when an attempt succeeded with a goal open.
        has_open_goals = f"goals-open-{run.attempt}" in self._artifacts(run)
        return run.conclusion == "success" and not has_open_goals

    def was_refused(self, run):
        """Whether actions/plan refused every attempt of the run."""
        refusals = [name for name in self._artifacts(run) if name.startswith("refused-")]
        return run.is_finished and len(refusals) == run.attempt

    def refusal_reason(self, run):
        artifact = self._artifacts(run)[f"refused-{run.attempt}"]
        with tempfile.TemporaryDirectory() as directory:
            try:
                self.repository.download_artifact(artifact, directory)
                return Path(directory, "refused.txt").read_text()
            except (subprocess.CalledProcessError, OSError, zipfile.BadZipFile):
                return "see the run's summary"

    def _artifacts(self, run):
        """The run's artifacts by name."""
        if run.id not in self._artifacts_of_runs:
            artifacts = self.repository.list_artifacts(run.id)
            self._artifacts_of_runs[run.id] = {artifact["name"]: artifact for artifact in artifacts}
        return self._artifacts_of_runs[run.id]

    @staticmethod
    def _worker_run(entry):
        run = entry.run
        return WorkerRun(
            id=run["id"],
            attempt=run["run_attempt"],
            issue=entry.issue,
            request=entry.request,
            is_finished=run["status"] == "completed",
            conclusion=run["conclusion"],
            dispatched_by_shepherd=run["actor"]["type"] == "Bot",
            created_at=parse_time(run["created_at"]),
            started_at=parse_time(run["run_started_at"]),
        )


def worker_workflows():
    """The Worker workflow of every scenario: those shepherd-events.yml listens to."""
    names = re.search(r"^    workflows: \[(.+)\]$", EVENTS_WORKFLOW.read_text(), re.M)[1]
    return [f"{name.strip()}.yml" for name in names.split(",")]


def list_request_runs(repository, workflow):
    """The workflow's recent runs on main whose title names a request."""
    since = (datetime.now(timezone.utc) - HISTORY_PERIOD).strftime("%Y-%m-%d")
    query = f"event=workflow_dispatch&branch=main&per_page=100&created=%3E%3D{since}"
    request_runs = []
    for run in repository.list(f"actions/workflows/{workflow}/runs?{query}", "workflow_runs"):
        title = RUN_TITLE.fullmatch(run["display_title"])
        if title:
            issue = int(title["issue"])
            request_runs.append(RequestRun(run, issue, title["request"], title["resumes"]))
    return request_runs


def parse_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))

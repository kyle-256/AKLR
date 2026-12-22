"""Recording how the targets of one Worker job end."""

import json
import os
from pathlib import Path

from common.worker.artifacts import RunArtifacts
from common.worker.contract import Result, RunAttempt, require
from common.worker.progress import ProgressReporter


class ResultRecorder:
    """Writes results/<target id>.json for the current attempt, and knows what earlier attempts finished."""

    def __init__(self, attempt, results="results", artifacts="artifacts"):
        self.attempt = attempt
        self.results = Path(results)
        self.artifacts = RunArtifacts(artifacts, attempt.run_id, attempt.attempt)

    @classmethod
    def from_environment(cls):
        """For the attempt this job runs in; the workflow sets REQUEST, Actions the rest."""
        number = os.environ["GITHUB_RUN_ATTEMPT"]
        require(number.isdecimal(), f"GITHUB_RUN_ATTEMPT is not a number: {number!r}")
        return cls(
            RunAttempt(request=os.environ["REQUEST"], run_id=os.environ["GITHUB_RUN_ID"], attempt=int(number))
        )

    def finished_before(self, target):
        """Whether an earlier attempt of this run finished the target, so that this one skips it."""
        return self.artifacts.finished_before(target, self.attempt.request)

    def record(self, target, outcome, goal_met=None, details=None):
        """Save the target's result. Call it as soon as the target ends, whatever the others still do."""
        result = Result(
            target=target,
            produced_by=self.attempt,
            outcome=outcome,
            goal_met=goal_met,
            details=details or {},
        )
        self.results.mkdir(exist_ok=True)
        (self.results / f"{target.id}.json").write_text(json.dumps(result.to_json(), indent=2) + "\n")
        ProgressReporter().report(target.id, result.status.value)
        return result

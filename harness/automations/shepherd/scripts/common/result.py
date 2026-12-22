"""How a target ended."""

import json
import os
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from common.target import Target

RESULTS_DIRECTORY = Path("results")


class Outcome(str, Enum):
    """How the execution ended. Whether the goal was met is a separate fact, `Result.goal_met`."""

    SUCCESS = "success"
    STOPPED = "stopped"
    INTERRUPTED = "interrupted"
    FAILURE = "failure"

    @property
    def is_final(self):
        """Whether a rerun skips the target."""
        return self in (Outcome.SUCCESS, Outcome.STOPPED)


@dataclass(frozen=True, kw_only=True)
class Result:
    target: Target
    outcome: Outcome
    # A boolean for a success, None for every other outcome.
    goal_met: bool | None = None
    # Metrics, evidence and stop reason. Only the scenario reads them.
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        is_success = self.outcome == Outcome.SUCCESS
        is_valid = isinstance(self.goal_met, bool) if is_success else self.goal_met is None
        if not is_valid:
            raise ValueError(
                f"goal_met must be a boolean for a success and None otherwise: {self.goal_met!r}"
            )

    @property
    def status(self):
        """The outcome, except that a success that missed its goal is `unmet`."""
        return "unmet" if self.goal_met is False else self.outcome.value

    @classmethod
    def load(cls, target):
        """The target's saved result, or None when there is none for exactly this target."""
        path = cls._path(target)
        if not path.is_file():
            return None
        data = json.loads(path.read_text())
        if data["target"] != target.to_dict():
            return None
        return cls(**{**data, "target": target, "outcome": Outcome(data["outcome"])})

    def save(self):
        path = self._path(self.target)
        path.parent.mkdir(exist_ok=True)
        # Replaced in one step, because a snapshot may be taken at any time.
        unfinished = path.with_suffix(".tmp")
        unfinished.write_text(json.dumps(asdict(self), indent=2) + "\n")
        os.replace(unfinished, path)

    @staticmethod
    def _path(target):
        return RESULTS_DIRECTORY / f"{target.id}.json"

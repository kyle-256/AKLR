"""The facts a Worker run exchanges: what was planned for each target and how each target ended."""

import re
from dataclasses import MISSING, asdict, dataclass, field, fields
from enum import Enum


class ContractError(ValueError):
    """A plan, target or result that breaks the contract."""


def require(condition, reason):
    if not condition:
        raise ContractError(reason)


class Outcome(str, Enum):
    """How an execution ended. It does not say whether the target reached its goal."""

    SUCCESS = "success"
    STOPPED = "stopped"
    INTERRUPTED = "interrupted"
    FAILURE = "failure"

    @property
    def finished(self):
        """Whether a rerun leaves the target alone."""
        return self in (Outcome.SUCCESS, Outcome.STOPPED)


def planned(default):
    """A target field that Scenario.arrange fills in and a request may not state."""
    return field(default=default, metadata={"planned": True})


@dataclass(frozen=True, kw_only=True)
class Target:
    """One unit of work. A scenario subclasses it, adds fields and extends `check`."""

    id: str
    # The job of the Worker's matrix that runs the target.
    group: int = planned(0)

    def __post_init__(self):
        self.check()

    def check(self):
        """Raise ContractError when a field is invalid. Subclasses call super().check() first."""
        valid = isinstance(self.id, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", self.id)
        require(valid, f"target id must be a lowercase slug of at most 64 characters: {self.id!r}")

    @classmethod
    def from_request(cls, data):
        """A target as a person or Shepherd states it: fields with a default may be left out."""
        stated = [item for item in fields(cls) if not item.metadata.get("planned")]
        required = {item.name for item in stated if item.default is MISSING}
        known = {item.name for item in stated}
        require(
            isinstance(data, dict) and required <= set(data) <= known,
            f"a target must state {sorted(required)} and may state {sorted(known)}: {data!r}",
        )
        return cls(**data)

    def to_request(self):
        return {
            item.name: getattr(self, item.name) for item in fields(self) if not item.metadata.get("planned")
        }


@dataclass(frozen=True, kw_only=True)
class Result:
    """How one target ended. Execution and goal are separate facts: a success can miss its goal."""

    target: Target
    outcome: Outcome
    # Whether the target reached its goal, which the scenario judges. A boolean for a success, else None.
    goal_met: bool | None = None
    # Metrics, evidence, stop reason and checkpoint, which only the scenario reads.
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        judged = type(self.goal_met) is bool if self.outcome == Outcome.SUCCESS else self.goal_met is None
        require(judged, f"goal_met must be a boolean exactly for a success: {self.goal_met!r}")

    @classmethod
    def from_json(cls, data, target_type):
        try:
            target, outcome = target_type(**data["target"]), Outcome(data["outcome"])
            return cls(**{**data, "target": target, "outcome": outcome})
        except (KeyError, TypeError, ValueError) as error:
            raise ContractError(f"not a result: {data!r}") from error

    def to_json(self):
        return asdict(self)

    @property
    def status(self):
        return "unmet" if self.goal_met is False else self.outcome.value

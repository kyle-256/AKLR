"""The facts that Worker runs exchange, as objects that cannot hold an invalid value.

    Plan        what one run was asked to do: the request, who planned it, and its targets
    Target      one unit of work, which every scenario extends with its own fields
    RunAttempt  the request, run and attempt that produced a result
    Result      how one target ended in one attempt
    Outcome     how an execution ended; Status adds whether the goal was met and whether there is a result

Each has `from_json`, which raises ContractError for anything it does not know, and `to_json`. Reading and
writing files is left to artifacts.py and recorder.py.
"""

import re
from dataclasses import MISSING, asdict, dataclass, field, fields
from enum import Enum

TARGET_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
REQUEST = re.compile(r"(?:comment|run)-[1-9][0-9]{0,18}")
ISSUE = re.compile(r"[1-9][0-9]{0,9}")
RUN_ID = re.compile(r"[1-9][0-9]*")
COMMIT = re.compile(r"[0-9a-f]{40}")


class ContractError(ValueError):
    """A plan, target or result that breaks the contract, or evidence that is not this run's."""


def require(condition, reason):
    if not condition:
        raise ContractError(reason)


def require_text(name, value, pattern, *, optional=False):
    valid = isinstance(value, str) and (pattern.fullmatch(value) or (optional and not value))
    require(valid, f"{name} is not valid: {value!r}")


def require_fields(kind, data, names):
    require(isinstance(data, dict), f"a {kind} must be an object: {data!r}")
    require(set(data) == set(names), f"a {kind} must have exactly the fields {sorted(names)}: {data!r}")


class Outcome(str, Enum):
    """How an execution ended. It does not say whether the target reached its goal."""

    SUCCESS = "success"
    FAILURE = "failure"
    INTERRUPTED = "interrupted"
    STOPPED = "stopped"

    @property
    def finished(self):
        """Whether a rerun leaves the target alone."""
        return self in (Outcome.SUCCESS, Outcome.STOPPED)


class Status(str, Enum):
    """Where a target stands, from the one that most needs attention to the one that needs none."""

    FAILURE = "failure"
    INTERRUPTED = "interrupted"
    MISSING = "missing"
    UNMET = "unmet"
    STOPPED = "stopped"
    SUCCESS = "success"

    @property
    def needs_decision(self):
        """Whether the target finished without reaching its goal, so that only a new plan can."""
        return self in (Status.UNMET, Status.STOPPED)

    @classmethod
    def overall(cls, statuses):
        return next(status for status in cls if status in statuses)


def planned(default):
    """A target field that `Scenario.arrange` fills in and a request may not state."""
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
        require_text("target id", self.id, TARGET_ID)
        require(
            type(self.group) is int and self.group >= 0,
            f"target {self.id} group is not valid: {self.group!r}",
        )

    @classmethod
    def requested_fields(cls):
        return [item.name for item in fields(cls) if not item.metadata.get("planned")]

    @classmethod
    def from_request(cls, data):
        """A target as a person or Shepherd states it: fields with a default may be left out."""
        require(isinstance(data, dict), f"a target must be an object: {data!r}")
        unknown = set(data) - set(cls.requested_fields())
        require(not unknown, f"a target may only state {cls.requested_fields()}: {data!r}")
        required = {
            item.name for item in fields(cls) if item.default is MISSING and item.default_factory is MISSING
        }
        require(required <= set(data), f"a target must state {sorted(required)}: {data!r}")
        return cls(**data)

    @classmethod
    def from_json(cls, data):
        """A target as a plan or result holds it, with every field."""
        require_fields("target", data, [item.name for item in fields(cls)])
        return cls(**data)

    def to_json(self):
        return asdict(self)

    def to_request(self):
        return {name: getattr(self, name) for name in self.requested_fields()}


@dataclass(frozen=True, kw_only=True)
class Plan:
    """What one Worker run was asked to do. It is saved before the run takes any resource."""

    request: str
    # The Shepherd run that dispatched this one, and the run of the same request it continues. Either may be empty.
    planned_by: str
    continues: str
    issue: str
    deliver: bool
    head: str
    targets: list

    def __post_init__(self):
        require_text("plan request", self.request, REQUEST)
        require_text("plan planned_by", self.planned_by, RUN_ID, optional=True)
        require_text("plan continues", self.continues, RUN_ID, optional=True)
        require_text("plan issue", self.issue, ISSUE, optional=True)
        require(type(self.deliver) is bool, f"plan deliver is not a boolean: {self.deliver!r}")
        require_text("plan head", self.head, COMMIT)

    @classmethod
    def from_json(cls, data, parse_targets):
        """`parse_targets` turns the list of targets into the scenario's, as Scenario.planned_targets does."""
        require_fields("plan", data, [item.name for item in fields(cls)])
        return cls(**{**data, "targets": parse_targets(data["targets"])})

    def to_json(self):
        return asdict(self)

    def matrix(self):
        """The Worker's job matrix: one job for each group, with the targets it runs."""
        groups = {}
        for target in self.targets:
            groups.setdefault(target.group, []).append(target.to_json())
        return {"include": [{"group": group, "targets": groups[group]} for group in sorted(groups)]}


@dataclass(frozen=True, kw_only=True)
class RunAttempt:
    """One attempt of one Worker run, for one request."""

    request: str
    run_id: str
    attempt: int

    def __post_init__(self):
        require_text("request", self.request, REQUEST)
        require_text("run_id", self.run_id, RUN_ID)
        require(type(self.attempt) is int and self.attempt > 0, f"attempt is not valid: {self.attempt!r}")

    @classmethod
    def from_json(cls, data):
        require_fields("run attempt", data, [item.name for item in fields(cls)])
        return cls(**data)


@dataclass(frozen=True, kw_only=True)
class Result:
    """How one target ended in one attempt."""

    target: Target
    produced_by: RunAttempt
    outcome: Outcome
    # Whether the target reached its goal, which the scenario judges. A boolean for a success, else None.
    goal_met: bool | None = None
    # Metrics and evidence that only the scenario reads.
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        judged = type(self.goal_met) is bool if self.outcome == Outcome.SUCCESS else self.goal_met is None
        require(judged, f"goal_met must be a boolean exactly for a success: {self.goal_met!r}")
        require(isinstance(self.details, dict), f"details must be an object: {self.details!r}")

    @property
    def status(self):
        return Status.UNMET if self.goal_met is False else Status(self.outcome.value)

    @classmethod
    def from_json(cls, data, target_type):
        require_fields("result", data, [item.name for item in fields(cls)])
        try:
            outcome = Outcome(data["outcome"])
        except ValueError as error:
            raise ContractError(f"unknown outcome {data['outcome']!r}") from error
        return cls(
            target=target_type.from_json(data["target"]),
            produced_by=RunAttempt.from_json(data["produced_by"]),
            outcome=outcome,
            goal_met=data["goal_met"],
            details=data["details"],
        )

    def to_json(self):
        return asdict(self)

"""What a Worker workflow uses to plan, record and report its targets.

A scenario declares a `Target` and a `Scenario`; the plan and report commands come with them. Its Worker script
executes the targets however it likes, and records them with `ResultRecorder` and `ProgressReporter`.
"""

from common.worker.contract import (
    ContractError,
    Outcome,
    Plan,
    Result,
    RunAttempt,
    Status,
    Target,
    planned,
)
from common.worker.job import read_json_variable
from common.worker.progress import ProgressReporter
from common.worker.recorder import ResultRecorder
from common.worker.scenario import Scenario

__all__ = [
    "ContractError",
    "Outcome",
    "Plan",
    "ProgressReporter",
    "Result",
    "ResultRecorder",
    "RunAttempt",
    "Scenario",
    "Status",
    "Target",
    "planned",
    "read_json_variable",
]

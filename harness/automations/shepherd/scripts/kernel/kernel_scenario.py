"""The kernel scenario: its targets, how they share GPU nodes, and its report."""

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "harness/scripts"))

from common.github import as_code
from common.scenario import Outcome, Scenario, Target
from forge_task import schema as forge_schema

NODE_DEVICES = 8
MAX_HOURS = 12
BACKENDS = ("flydsl", "triton", "gluon", "tlx")
SCHEMA_NAME = re.compile(r"[A-Za-z0-9_]+")
SIMULATED_OUTCOMES = (*(outcome.value for outcome in Outcome), "unmet")


def find_schema(name):
    """The file of the schema, which has no kernel. Raises ValueError when there is none, or more than one."""
    return forge_schema.find(ROOT, name)


def check_schema(target):
    """Raise ValueError when the target's schema cannot start, or needs no kernel."""
    path = find_schema(target.schema)
    schema = read_schema(path, target.points)
    if target.points and len(schema["workloads"]) != len(target.points):
        raise ValueError(f"target {target.id}: {target.schema} has no Point for some of {target.points}")
    if list_points(schema) <= served_points(path):
        raise ValueError(f"AKLR already has a kernel for every Point of target {target.id}: {target.schema}")
    if target.starting_kernel:
        start = (ROOT / target.starting_kernel).resolve()
        kernel = start / "kernel.py" if start.is_dir() else start
        if not start.is_relative_to(ROOT) or not kernel.is_file():
            raise ValueError(f"target {target.id} starting_kernel is not in AKLR: {target.starting_kernel}")
    elif schema["op_type"] != "gemm" or not set(schema["inputs"]) <= {"a", "b", "bias"}:
        # forge_task has a starting kernel of its own only for these.
        raise ValueError(f"target {target.id} needs a starting_kernel: {target.schema} is not a plain GEMM")


def read_schema(path, points=None):
    """The schema with only the workloads at the given Points, or with all of them."""
    schema = json.loads(path.read_text())
    if points:
        schema["workloads"] = [workload for workload in schema["workloads"] if workload["axes"] in points]
    return schema


def list_points(schema):
    return {json.dumps(workload["axes"], sort_keys=True) for workload in schema["workloads"]}


def served_points(path):
    """The Points that the kernels of the schema's own name serve, in any language."""
    schemas = [
        json.loads(other.read_text()) for other in path.parents[2].glob(f"*/{path.parent.name}/*.json")
    ]
    return {point for schema in schemas if schema["kernel"]["sources"] for point in list_points(schema)}


def is_list_of_points(value):
    if not isinstance(value, list) or not value:
        return False
    is_repeated = any(point in value[:index] for index, point in enumerate(value))
    return all(isinstance(point, dict) for point in value) and not is_repeated


@dataclass(frozen=True, kw_only=True)
class KernelTarget(Target):
    # The AKLR schema, without a kernel, to write one for.
    schema: str = ""
    # The Points of the schema to write the kernel for, by their axes. None: all of them.
    points: list | None = None
    backend: str = "flydsl"
    # The kernel to start from, kernel.py or its directory in this repository. Only a plain GEMM needs none.
    starting_kernel: str | None = None
    # The GPUs the target uses on one node.
    ranks: int = 1
    # The time limit of the optimization loop.
    hours: float = MAX_HOURS
    # The speedup over the baseline that every Point must reach. None: optimize until no direction is left.
    speedup: float | None = None
    # Ends the target this way on a test worker, without a schema, an agent or a kernel.
    simulate: str | None = None

    def validate(self):
        super().validate()
        if self.simulate is None:
            self._check(
                isinstance(self.schema, str) and SCHEMA_NAME.fullmatch(self.schema), "schema", "a name"
            )
        else:
            self._check(self.simulate in SIMULATED_OUTCOMES, "simulate", f"one of {SIMULATED_OUTCOMES}")
        self._check(
            self.starting_kernel is None or isinstance(self.starting_kernel, str),
            "starting_kernel",
            "a path in the repository, or null",
        )
        self._check(self.points is None or is_list_of_points(self.points), "points", "distinct axes, or null")
        self._check(self.backend in BACKENDS, "backend", f"one of {BACKENDS}")
        self._check(
            type(self.ranks) is int and 1 <= self.ranks <= NODE_DEVICES,
            "ranks",
            f"an integer from 1 to {NODE_DEVICES}",
        )
        self._check(
            type(self.hours) in (int, float) and 1 <= self.hours <= MAX_HOURS,
            "hours",
            f"from 1 to {MAX_HOURS}",
        )
        self._check(
            self.speedup is None or (type(self.speedup) in (int, float) and 1 <= self.speedup < 100),
            "speedup",
            "a factor from 1, or null",
        )

    def _check(self, is_valid, name, expected):
        if not is_valid:
            raise ValueError(f"target {self.id} {name} must be {expected}: {getattr(self, name)!r}")


class KernelScenario(Scenario):
    title = "Kernel campaign report"
    worker_workflow = "kernel-campaign"
    target_type = KernelTarget

    def group_targets(self, targets):
        """Fill one node after the other, in the order of the targets."""
        for target in targets:
            if target.simulate is None:
                check_schema(target)
        groups = [[]]
        for target in targets:
            used_devices = sum(other.ranks for other in groups[-1])
            if used_devices + target.ranks > NODE_DEVICES:
                groups.append([])
            groups[-1].append(target)
        return groups

    def report_columns(self, target, result):
        details = result.details if result else {}
        speedups = [point["speedup"] for point in details.get("points", []) if point["speedup"]]
        return {
            "Schema": "simulated, no kernel" if target.simulate else as_code(target.schema),
            "Points": len(target.points) if target.points else "all",
            "Goal": f"every Point {target.speedup}x" if target.speedup else "as fast as possible",
            "Slowest / fastest Point": f"{min(speedups):.3f}x / {max(speedups):.3f}x" if speedups else "-",
            "Why it ended": as_code(details.get("reason") or "-"),
        }

    def report_details(self, target, result):
        """Every Point's accuracy and speedup over the baseline, from the independent validation."""
        points = result.details.get("points", []) if result else []
        return [
            {
                "Target": target.id,
                "Point": as_code(json.dumps(point["axes"])),
                "Accuracy": point["accuracy"],
                "Speedup": f"{point['speedup']:.3f}x" if point["speedup"] else "-",
            }
            for point in points
        ]


if __name__ == "__main__":
    KernelScenario().main()

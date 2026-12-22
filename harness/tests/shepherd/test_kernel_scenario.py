import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from common.scenario import Outcome, Result
from kernel import kernel_scenario
from kernel.kernel_scenario import KernelScenario, KernelTarget


def plan(monkeypatch, tmp_path, targets):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INPUTS", json.dumps({"issue": "12", "targets": json.dumps(targets)}))
    monkeypatch.setenv("GITHUB_SHA", "0" * 40)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    KernelScenario().main(["plan"])
    matrix = json.loads((tmp_path / "output").read_text().splitlines()[-1].removeprefix("matrix="))
    return [[target["id"] for target in job["targets"]] for job in matrix["include"]]


def test_plan_fills_nodes_of_eight_devices_in_the_order_of_the_targets(monkeypatch, tmp_path):
    ranks = {"a": 4, "b": 2, "c": 4, "d": 1}
    targets = [{"id": name, "ranks": count, "simulate": "success"} for name, count in ranks.items()]
    assert plan(monkeypatch, tmp_path, targets) == [["a", "b"], ["c", "d"]]


def write_schema(root, op_type, name, points, sources=(), inputs=("a", "b")):
    path = root / f"aklr/plugins/aiter/{op_type}/impls/flydsl/{name}/{len(points)}{len(sources)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    workloads = [{"axes": {"m": point}} for point in points]
    schema = {
        "op_type": op_type,
        "inputs": dict.fromkeys(inputs),
        "workloads": workloads,
        "kernel": {"sources": sources},
    }
    path.write_text(json.dumps(schema))


def test_plan_refuses_a_schema_that_cannot_start(monkeypatch, tmp_path):
    monkeypatch.setattr(kernel_scenario, "ROOT", tmp_path)
    write_schema(tmp_path, "gemm", "plain", [1, 8])
    write_schema(tmp_path, "gemm", "plain", [1], sources=["kernel.py"])
    write_schema(tmp_path, "gemm", "wide", [1, 512])
    simulated = KernelTarget(id="a", simulate="success", points=[{"m": 1}])
    assert KernelScenario().report_columns(simulated, None)["Points"] == "all"
    split = KernelTarget(id="a", schema="wide", points=[{"m": 1}])
    assert KernelScenario().report_columns(split, None)["Points"] == "1 of 2"
    write_schema(tmp_path, "gemm", "scaled", [1], inputs=("a", "b", "a_scale"))
    write_schema(tmp_path, "moe", "moe", [1])
    (tmp_path / "start").mkdir()
    (tmp_path / "start/kernel.py").touch()

    def plan_one(**fields):
        return plan(monkeypatch, tmp_path, [{"id": "a", **fields}])

    assert plan_one(schema="plain") == [["a"]]
    assert plan_one(schema="aklr/plugins/aiter/gemm/impls/flydsl/wide/20.json") == [["a"]]
    regimes = [{"id": f"m{m}", "schema": "wide", "points": [{"m": m}]} for m in (1, 512)]
    assert plan(monkeypatch, tmp_path, regimes) == [["m1", "m512"]]
    for start in ("start", "start/kernel.py"):
        assert plan_one(schema="moe", starting_kernel=start) == [["a"]]
    for fields, reason in (
        ({"schema": "unknown"}, "no kernel-less schema"),
        ({"schema": "aklr/plugins/aiter/gemm/impls/flydsl/plain/11.json"}, "not a schema without"),
        ({"schema": "plain", "points": [{"m": 2}]}, "has no Point"),
        ({"schema": "scaled"}, "needs a starting_kernel"),
        ({"schema": "moe"}, "needs a starting_kernel"),
        ({"schema": "moe", "starting_kernel": "none"}, "not in AKLR"),
        ({"schema": "moe", "starting_kernel": "/etc/passwd"}, "not in AKLR"),
    ):
        with pytest.raises(SystemExit, match=reason):
            plan_one(**fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"schema": ""},
        {"schema": "../x"},
        {"schema": "aklr/plugins/../x.json"},
        {"backend": "hip"},
        {"starting_kernel": 1},
        {"points": []},
        {"points": [1]},
        {"points": [{"m": 1}, {"m": 1}]},
        {"ranks": 0},
        {"ranks": 9},
        {"ranks": True},
        {"hours": 0.5},
        {"hours": 13},
        {"speedup": 0.9},
        {"speedup": "2"},
        {"simulate": "skip"},
        {"devices": [0]},
    ],
)
def test_a_target_outside_the_interface_is_refused(fields):
    with pytest.raises(ValueError, match=next(iter(fields))):
        KernelTarget.from_dict({"id": "a", "schema": "gemm", **fields})


def test_the_report_shows_the_slowest_point_and_every_point_as_evidence():
    target = KernelTarget(id="a", schema="gemm", speedup=1.1)
    points = [
        {"axes": {"m": 1}, "accuracy": "passed", "speedup": 1.05},
        {"axes": {"m": 8}, "accuracy": "passed", "speedup": 1.4},
    ]
    result = Result(
        target=target, outcome=Outcome.SUCCESS, goal_met=False, details={"points": points, "reason": "time"}
    )
    columns = KernelScenario().report_columns(target, result)
    assert columns["Slowest / fastest Point"] == "1.050x / 1.400x"
    assert columns["Points"] == "all"
    assert columns["Goal"] == "every Point 1.1x"
    assert [row["Speedup"] for row in KernelScenario().report_details(target, result)] == ["1.050x", "1.400x"]
    assert KernelScenario().report_details(target, None) == []

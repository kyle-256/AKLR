import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from common.scenario import Outcome, Result
from kernel.kernel_scenario import ROOT, KernelScenario, KernelTarget

SCHEMA = next(
    path.parent.name
    for path in sorted(ROOT.glob("aklr/plugins/**/impls/flydsl/*/*.json"))
    if not json.loads(path.read_text())["kernel"]["sources"]
)


def plan(monkeypatch, tmp_path, targets):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INPUTS", json.dumps({"issue": "12", "targets": json.dumps(targets)}))
    monkeypatch.setenv("GITHUB_SHA", "0" * 40)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    KernelScenario().main(["plan"])
    matrix = json.loads((tmp_path / "output").read_text().removeprefix("matrix="))
    return [[target["id"] for target in job["targets"]] for job in matrix["include"]]


def test_plan_fills_nodes_of_eight_devices_in_the_order_of_the_targets(monkeypatch, tmp_path):
    ranks = {"a": 4, "b": 2, "c": 4, "d": 1}
    targets = [{"id": name, "ranks": count, "simulate": "success"} for name, count in ranks.items()]
    assert plan(monkeypatch, tmp_path, targets) == [["a", "b"], ["c", "d"]]


def test_plan_accepts_a_schema_without_a_kernel_and_refuses_an_unknown_one(monkeypatch, tmp_path):
    assert plan(monkeypatch, tmp_path, [{"id": "a", "schema": SCHEMA}]) == [["a"]]
    with pytest.raises(SystemExit, match="no kernel-less schema"):
        plan(monkeypatch, tmp_path, [{"id": "a", "schema": "no_such_schema"}])


@pytest.mark.parametrize(
    "fields",
    [
        {"schema": ""},
        {"schema": "../x"},
        {"backend": "hip"},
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
    assert columns["Goal"] == "every Point 1.1x"
    assert [row["Speedup"] for row in KernelScenario().report_details(target, result)] == ["1.050x", "1.400x"]
    assert KernelScenario().report_details(target, None) == []

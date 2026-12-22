"""The shared contract, driven by a scenario that has nothing to do with kernels."""

import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/common"))
contract = importlib.import_module("contract")

HEAD = "a" * 40
KEYS = {"id", "model"}


def check_targets(targets):
    contract.checked_targets(targets, KEYS | {"group"}, {})


SCENARIO = {
    "title": "Example report",
    "notice": "An example.",
    "workflow": "example-worker",
    "target_inputs": ("id", "model"),
    "check_targets": check_targets,
    "columns": {"Throughput": lambda target, result: result.get("details", {}).get("throughput", "-")},
}


@pytest.fixture
def job(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    environment = {
        "REQUEST": "comment-77",
        "AW_CONTEXT": "",
        "CONTINUES": "",
        "ISSUE": "7",
        "DELIVER": "false",
        "GITHUB_SHA": HEAD,
        "GITHUB_RUN_ID": "456",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
    }
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    return tmp_path


def upload(job, name, source):
    (job / "artifacts").mkdir(exist_ok=True)
    (job / source).rename(job / "artifacts" / name)


def test_a_scenario_plans_runs_resumes_and_reports_through_the_contract(job, monkeypatch):
    targets = contract.checked_targets([{"id": "one", "model": "m"}, {"id": "two", "model": "m"}], KEYS, {})
    contract.save_plan([{**target, "group": 0} for target in targets])
    assert (job / "output").read_text() == "request=comment-77\n"
    (job / "plan").mkdir()
    (job / "plan.json").rename(job / "plan/plan.json")
    upload(job, "plan-456-1", "plan")

    first = contract.current_attempt()
    contract.save_result(targets[0], "success", first, goal_met=False, details={"throughput": 1500})
    contract.save_result(targets[1], "interrupted", first)
    upload(job, "result-456-1-0", "results")

    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    second = contract.current_attempt()
    assert [contract.finished_before(target, second) for target in targets] == [True, False]
    contract.save_result(targets[1], "success", second, goal_met=True)
    upload(job, "result-456-2-0", "results")

    report, summary = contract.summarize(job / "artifacts", "456", 2, HEAD, SCENARIO)

    assert summary == {
        "issue": "7",
        "deliver": False,
        "complete": True,
        "status": "unmet",
        "artifact": "report-456-2-unmet",
    }
    assert "| Target | Status | Attempt | Group | Throughput | Next step |\n" in report
    assert "| one | unmet | 1 | 0 | 1500 | finished without meeting its goal, needs a decision |\n" in report
    assert "| two | success | 2 | 0 | - | done |\n" in report
    assert "gh workflow run example-worker.yml -f issue=7" in report


def test_details_must_be_an_object(job):
    target = {"id": "one", "model": "m"}
    attempt = contract.current_attempt()
    result = {**target, "outcome": "success", "goal_met": True, **attempt}
    assert contract.matches({**result, "details": {}}, target, attempt)
    assert not contract.matches({**result, "details": "fast"}, target, attempt)


def test_a_planned_target_needs_a_group(job):
    plan = {
        "request": "run-1",
        "planned_by": "",
        "continues": "",
        "issue": "",
        "deliver": False,
        "head": HEAD,
    }
    with pytest.raises(contract.Rejected, match="group"):
        contract.check_plan({**plan, "targets": [{"id": "one"}]}, HEAD, lambda targets: None)


def test_the_plan_is_plain_json(job):
    contract.save_plan([{"id": "one", "model": "m", "group": 0}])
    assert set(json.loads((job / "plan.json").read_text())) == contract.PLAN_FIELDS


@pytest.mark.parametrize("outcome, goal_met", [("success", None), ("success", "yes"), ("failure", False)])
def test_exactly_a_success_says_whether_it_met_its_goal(job, outcome, goal_met):
    target, attempt = {"id": "one", "model": "m"}, contract.current_attempt()
    with pytest.raises(ValueError, match="goal_met"):
        contract.save_result(target, outcome, attempt, goal_met)
    result = {**target, "outcome": outcome, **attempt}
    if goal_met is not None:
        result["goal_met"] = goal_met
    assert not contract.matches(result, target, attempt)

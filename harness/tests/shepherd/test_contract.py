"""The shared Worker code, driven by a scenario that only declares a target field and a report column."""

import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))
worker = importlib.import_module("common.worker")
Outcome = worker.Outcome

HEAD = "a" * 40


@dataclass(frozen=True, kw_only=True)
class ExampleTarget(worker.Target):
    model: str


class ExampleScenario(worker.Scenario):
    name = "example"
    workflow = "example-worker"
    report_title = "Example report"
    target_type = ExampleTarget

    def columns(self, target, result):
        return {"Throughput": result.details.get("throughput", "-") if result else "-"}


@pytest.fixture
def job(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    environment = {
        "TARGETS": '[{"id": "one", "model": "m"}, {"id": "two", "model": "m"}]',
        "REQUEST": "comment-77",
        "AW_CONTEXT": "",
        "CONTINUES": "",
        "ISSUE": "7",
        "DELIVER": "false",
        "GITHUB_SHA": HEAD,
        "GITHUB_RUN_ID": "456",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    return tmp_path


def outputs(job):
    text = (job / "output").read_text()
    (job / "output").unlink()
    return dict(line.split("=", 1) for line in text.splitlines())


def upload(job, name, source):
    (job / "artifacts").mkdir(exist_ok=True)
    (job / source).rename(job / "artifacts" / name)


def test_a_scenario_plans_runs_resumes_and_reports(job, monkeypatch):
    scenario = ExampleScenario()
    assert scenario.main(["plan"]) == 0
    planned = outputs(job)
    assert planned["request"] == "comment-77"
    jobs = json.loads(planned["matrix"])["include"]
    assert [(job["group"], [target["id"] for target in job["targets"]]) for job in jobs] == [
        (0, ["one"]),
        (1, ["two"]),
    ]
    (job / "plan").mkdir()
    (job / "plan.json").rename(job / "plan/plan.json")
    upload(job, "plan-456-1", "plan")
    [one], [two] = (scenario.planned_targets(entry["targets"]) for entry in jobs)

    first = worker.ResultRecorder.from_environment()
    first.record(one, Outcome.SUCCESS, goal_met=False, details={"throughput": 1500})
    upload(job, "result-456-1-0", "results")
    first.record(two, Outcome.INTERRUPTED)
    upload(job, "result-456-1-1", "results")

    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    second = worker.ResultRecorder.from_environment()
    assert [second.finished_before(target) for target in (one, two)] == [True, False]
    second.record(two, Outcome.SUCCESS, goal_met=True)
    upload(job, "result-456-2-1", "results")

    assert scenario.main(["report"]) == 0
    assert outputs(job) == {
        "issue": "7",
        "deliver": "false",
        "complete": "true",
        "status": "unmet",
        "artifact": "report-456-2-unmet",
    }
    report = (job / "report.md").read_text()
    assert "| Target | Status | Attempt | Group | Throughput | Next step |\n" in report
    assert "| one | unmet | 1 | 0 | 1500 | finished without meeting its goal, needs a decision |\n" in report
    assert "| two | success | 2 | 1 | - | done |\n" in report
    assert "gh workflow run example-worker.yml -f issue=7" in report


@pytest.mark.parametrize(
    "target, error",
    [
        ({"id": "one"}, "must state"),
        ({"id": "one", "model": "m", "group": 0}, "may only state"),
        ({"id": "one", "model": "m", "other": 1}, "may only state"),
    ],
)
def test_a_request_states_exactly_the_fields_the_scenario_declares(target, error):
    with pytest.raises(worker.ContractError, match=error):
        ExampleScenario().requested_targets([target])


@pytest.mark.parametrize(
    "outcome, goal_met", [(Outcome.SUCCESS, None), (Outcome.SUCCESS, "yes"), (Outcome.FAILURE, False)]
)
def test_exactly_a_success_says_whether_it_met_its_goal(job, outcome, goal_met):
    recorder = worker.ResultRecorder.from_environment()
    with pytest.raises(worker.ContractError, match="goal_met"):
        recorder.record(ExampleTarget(id="one", model="m"), outcome, goal_met)
    assert not (job / "results").exists()


def test_a_result_survives_json_and_nothing_else_is_accepted(job):
    target = ExampleTarget(id="one", model="m")
    recorder = worker.ResultRecorder.from_environment()
    result = recorder.record(target, Outcome.SUCCESS, goal_met=True, details={"throughput": 1})
    data = json.loads((job / "results/one.json").read_text())
    assert worker.Result.from_json(data, ExampleTarget) == result
    for change in ({"details": "fast"}, {"outcome": "passed"}, {"note": "trust me"}):
        with pytest.raises(worker.ContractError):
            worker.Result.from_json({**data, **change}, ExampleTarget)

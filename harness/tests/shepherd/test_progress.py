"""What a Worker script reports, line by line."""

import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))
worker = importlib.import_module("common.worker")


def test_each_call_appends_one_event_and_a_saved_result_reports_itself(monkeypatch, tmp_path):
    log = tmp_path / "events.jsonl"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SHEPHERD_PROGRESS", str(log))
    reporter = worker.ProgressReporter()

    reporter.stage("one", "benchmarking")
    reporter.checkpoint("one", "round-3")
    attempt = worker.RunAttempt(request="run-1", run_id="1", attempt=1)
    worker.ResultRecorder(attempt).record(worker.Target(id="one"), worker.Outcome.SUCCESS, goal_met=False)

    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert all(event.pop("at").endswith("Z") for event in events)
    assert events == [
        {"target": "one", "stage": "benchmarking"},
        {"target": "one", "checkpoint": "round-3"},
        {"target": "one", "status": "unmet"},
    ]


def test_reporting_outside_a_worker_job_does_nothing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SHEPHERD_PROGRESS", raising=False)
    worker.ProgressReporter().stage("one", "benchmarking")
    assert list(tmp_path.iterdir()) == []

import importlib
import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))
kernel_scenario = importlib.import_module("kernel.kernel_scenario")
kernel_worker = importlib.import_module("kernel.kernel_worker")

HEAD = "0123456789abcdef0123456789abcdef01234567"

FAKE_WORKER = """
import json, os, sys, time
from pathlib import Path

target = json.loads(sys.argv[1])
started = Path(sys.argv[0]).parent / "started"
started.mkdir(exist_ok=True)
(started / target["id"]).write_text(os.environ["HIP_VISIBLE_DEVICES"] + "|" + os.environ.get("ROCR_VISIBLE_DEVICES", ""))
deadline = time.monotonic() + 10
while len(list(started.iterdir())) < {expected_concurrent} and time.monotonic() < deadline:
    time.sleep(0.01)
if len(list(started.iterdir())) < {expected_concurrent}:
    sys.exit(1)
sys.exit({{"success": 0, "failure": 1, "interrupted": 75, "stopped": 76, "unmet": 77}}[target["outcome"]])
"""


def plan_env(monkeypatch, tmp_path, targets, issue="12", deliver="false", request="comment-77", context=""):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ISSUE", issue)
    monkeypatch.setenv("TARGETS", targets if isinstance(targets, str) else json.dumps(targets))
    monkeypatch.setenv("DELIVER", deliver)
    monkeypatch.setenv("REQUEST", request)
    monkeypatch.setenv("AW_CONTEXT", context)
    monkeypatch.setenv("CONTINUES", "")
    monkeypatch.setenv("GITHUB_SHA", HEAD)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))


def group_target(target_id, devices, outcome="success", group=0):
    return {"id": target_id, "group": group, "ranks": len(devices), "outcome": outcome, "devices": devices}


def result(target, outcome, attempt, goal_met=None):
    return {
        "target": target,
        "produced_by": {"request": "comment-77", "run_id": "456", "attempt": attempt},
        "outcome": outcome,
        "goal_met": goal_met,
        "details": {},
    }


def run_env(monkeypatch, tmp_path, group_targets, attempt, expected_concurrent):
    worker_dir = tmp_path / "worker"
    worker_dir.mkdir()
    fake_worker = worker_dir / "fake_worker.py"
    fake_worker.write_text(FAKE_WORKER.format(expected_concurrent=expected_concurrent))
    monkeypatch.setattr(kernel_worker, "TARGET_COMMAND", [sys.executable, str(fake_worker)])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROUP_TARGETS", json.dumps(group_targets))
    monkeypatch.setenv("REQUEST", "comment-77")
    monkeypatch.setenv("GITHUB_RUN_ID", "456")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", str(attempt))
    for name in ("ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        monkeypatch.delenv(name, raising=False)
    return worker_dir / "started"


def read_results(tmp_path):
    return {path.name: json.loads(path.read_text()) for path in (tmp_path / "results").iterdir()}


def write_artifact_result(tmp_path, artifact, saved, text=None):
    directory = tmp_path / "artifacts" / artifact
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{saved['target']['id']}.json").write_text(text or json.dumps(saved))


def test_plan_splits_targets_in_order_into_eight_device_groups(monkeypatch, tmp_path):
    targets = [
        {"id": "gemm-a", "ranks": 4},
        {"id": "gemm-b", "ranks": 2, "outcome": "failure"},
        {"id": "moe", "ranks": 4, "outcome": "stopped"},
        {"id": "norm"},
    ]
    plan_env(monkeypatch, tmp_path, targets, deliver="true", context='{"run_id": "455", "repo": "o/r"}')

    assert kernel_scenario.KernelScenario().main(["plan"]) == 0

    group_0 = [
        group_target("gemm-a", [0, 1, 2, 3]),
        group_target("gemm-b", [4, 5], "failure"),
    ]
    group_1 = [
        group_target("moe", [0, 1, 2, 3], "stopped", group=1),
        group_target("norm", [4], group=1),
    ]
    output = (tmp_path / "output").read_text()
    assert output.startswith("request=comment-77\nmatrix=") and output.endswith("\n")
    assert json.loads(output.removeprefix("request=comment-77\nmatrix=")) == {
        "include": [{"group": 0, "targets": group_0}, {"group": 1, "targets": group_1}]
    }
    assert json.loads((tmp_path / "plan.json").read_text()) == {
        "request": "comment-77",
        "planned_by": "455",
        "continues": "",
        "issue": "12",
        "targets": [*group_0, *group_1],
        "deliver": True,
        "head": HEAD,
    }


@pytest.mark.parametrize(
    "targets, issue, deliver, error",
    [
        ("[]", "", "false", "1 to 64 targets"),
        ([{"id": f"t{index}"} for index in range(65)], "", "false", "1 to 64 targets"),
        ("not json", "", "false", "TARGETS"),
        ({"id": "gemm"}, "", "false", "1 to 64 targets"),
        (["gemm"], "", "false", "object"),
        ([{"id": "../gemm"}], "", "false", "id"),
        ([{"id": "Gemm"}], "", "false", "id"),
        ([{"id": ""}], "", "false", "id"),
        ([{"ranks": 1}], "", "false", "id"),
        ([{"id": "gemm"}, {"id": "gemm"}], "", "false", "duplicate"),
        ([{"id": "gemm", "ranks": 0}], "", "false", "ranks"),
        ([{"id": "gemm", "ranks": 9}], "", "false", "ranks"),
        ([{"id": "gemm", "ranks": "2"}], "", "false", "ranks"),
        ([{"id": "gemm", "ranks": True}], "", "false", "ranks"),
        ([{"id": "gemm", "outcome": "skip"}], "", "false", "outcome"),
        ([{"id": "gemm", "devices": [0]}], "", "false", "devices"),
        ([{"id": "gemm"}], "0", "false", "plan issue"),
        ([{"id": "gemm"}], "#12", "false", "plan issue"),
        ([{"id": "gemm"}], "", "yes", "DELIVER"),
        ([{"id": "gemm"}], "", "", "DELIVER"),
    ],
)
def test_plan_rejects_inputs_outside_the_interface(monkeypatch, tmp_path, targets, issue, deliver, error):
    plan_env(monkeypatch, tmp_path, targets, issue=issue, deliver=deliver)

    with pytest.raises(ValueError, match=error):
        kernel_scenario.KernelScenario().main(["plan"])

    assert not (tmp_path / "plan.json").exists()
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"request": ""}, "plan request"),
        ({"request": "77"}, "plan request"),
        ({"request": "comment-77\nmatrix={}"}, "plan request"),
        ({"context": "not json"}, "AW_CONTEXT"),
        ({"context": "[]"}, "AW_CONTEXT"),
        ({"context": '{"repo": "o/r"}'}, "AW_CONTEXT"),
    ],
)
def test_plan_rejects_a_request_or_caller_it_cannot_identify(monkeypatch, tmp_path, changes, error):
    plan_env(monkeypatch, tmp_path, [{"id": "gemm"}], **changes)

    with pytest.raises(ValueError, match=error):
        kernel_scenario.KernelScenario().main(["plan"])

    assert not (tmp_path / "output").exists()


def test_plan_rejects_a_head_that_is_not_a_commit_sha(monkeypatch, tmp_path):
    plan_env(monkeypatch, tmp_path, [{"id": "gemm"}])
    monkeypatch.setenv("GITHUB_SHA", "main")

    with pytest.raises(ValueError, match="plan head"):
        kernel_scenario.KernelScenario().main(["plan"])


def test_plan_without_an_issue_keeps_it_empty(monkeypatch, tmp_path):
    plan_env(monkeypatch, tmp_path, [{"id": "gemm"}], issue="")

    assert kernel_scenario.KernelScenario().main(["plan"]) == 0

    assert json.loads((tmp_path / "plan.json").read_text())["issue"] == ""


def test_run_starts_every_target_at_once_on_its_devices_and_fails_after_all_finish(monkeypatch, tmp_path):
    group_targets = [
        group_target("gemm-a", [0, 1]),
        group_target("gemm-b", [2], "failure"),
        group_target("moe", [3], "interrupted"),
        group_target("norm", [4], "stopped"),
    ]
    started = run_env(monkeypatch, tmp_path, group_targets, attempt=1, expected_concurrent=4)

    assert kernel_worker.main(["run"]) == 1

    assert {path.name: path.read_text() for path in started.iterdir()} == {
        "gemm-a": "0,1|",
        "gemm-b": "2|",
        "moe": "3|",
        "norm": "4|",
    }
    gemm_a, gemm_b, moe, norm = group_targets
    assert read_results(tmp_path) == {
        "gemm-a.json": result(gemm_a, "success", 1, goal_met=True),
        "gemm-b.json": result(gemm_b, "failure", 1),
        "moe.json": result(moe, "interrupted", 1),
        "norm.json": result(norm, "stopped", 1),
    }


def test_run_succeeds_when_every_target_succeeds_or_stops(monkeypatch, tmp_path):
    group_targets = [
        group_target("gemm", [0]),
        group_target("moe", [1], "stopped"),
    ]
    run_env(monkeypatch, tmp_path, group_targets, attempt=1, expected_concurrent=2)

    assert kernel_worker.main(["run"]) == 0

    assert {result["outcome"] for result in read_results(tmp_path).values()} == {"success", "stopped"}


def test_run_records_a_finished_target_that_missed_its_goal(monkeypatch, tmp_path):
    group_targets = [group_target("gemm", [0], "unmet")]
    run_env(monkeypatch, tmp_path, group_targets, attempt=1, expected_concurrent=1)

    assert kernel_worker.main(["run"]) == 0

    assert read_results(tmp_path)["gemm.json"] == result(group_targets[0], "success", 1, goal_met=False)


def test_run_selects_target_devices_among_the_eight_the_runner_exposes_through_rocr(monkeypatch, tmp_path):
    group_targets = [group_target("gemm", [6, 7])]
    started = run_env(monkeypatch, tmp_path, group_targets, attempt=1, expected_concurrent=1)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "8,9,10,11,12,13,14,15")

    assert kernel_worker.main(["run"]) == 0

    assert (started / "gemm").read_text() == "6,7|8,9,10,11,12,13,14,15"


@pytest.mark.parametrize(
    "name, value",
    [("ROCR_VISIBLE_DEVICES", "0,1,2,3"), ("CUDA_VISIBLE_DEVICES", "0"), ("GPU_DEVICE_ORDINAL", "0")],
)
def test_run_refuses_device_selection_that_conflicts_with_its_own(monkeypatch, tmp_path, name, value):
    group_targets = [group_target("gemm", [0])]
    started = run_env(monkeypatch, tmp_path, group_targets, attempt=1, expected_concurrent=1)
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=name):
        kernel_worker.main(["run"])

    assert not started.exists()


class FakeTensor:
    def __init__(self, value):
        self.value = value

    def sum(self):
        return self

    def item(self):
        return self.value


def fake_torch(monkeypatch, architectures, ones_sum=None):
    cuda = types.SimpleNamespace(
        is_available=lambda: bool(architectures),
        device_count=lambda: len(architectures),
        get_device_properties=lambda index: types.SimpleNamespace(gcnArchName=architectures[index]),
        synchronize=lambda device: None,
    )
    torch = types.SimpleNamespace(cuda=cuda, ones=lambda size, device: FakeTensor(ones_sum or size))
    monkeypatch.setitem(sys.modules, "torch", torch)


def run_target(monkeypatch, outcome, attempt, ranks=1):
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", str(attempt))
    target = group_target("gemm", list(range(ranks)), outcome)
    return kernel_worker.main(["target", json.dumps(target)])


@pytest.mark.parametrize(
    "outcome, attempt, exit_code",
    [
        ("success", 1, 0),
        ("failure", 1, 1),
        ("failure", 2, 1),
        ("interrupted", 1, 75),
        ("interrupted", 2, 0),
        ("stopped", 1, 76),
        ("stopped", 2, 76),
        ("unmet", 1, 77),
    ],
)
def test_the_test_worker_reports_the_outcome_of_its_attempt(monkeypatch, outcome, attempt, exit_code):
    fake_torch(monkeypatch, ["gfx950:sramecc+:xnack-", "gfx950:sramecc+:xnack-"])

    assert run_target(monkeypatch, outcome, attempt, ranks=2) == exit_code


@pytest.mark.parametrize(
    "architectures, ones_sum",
    [
        (["gfx950:sramecc+:xnack-"], None),
        ([], None),
        (["gfx942:sramecc+:xnack-", "gfx950:sramecc+:xnack-"], None),
        (["gfx950:sramecc+:xnack-", "gfx950:sramecc+:xnack-"], 3),
    ],
)
def test_a_target_whose_devices_fail_the_probe_fails_whatever_its_outcome(
    monkeypatch, architectures, ones_sum
):
    fake_torch(monkeypatch, architectures, ones_sum)

    assert run_target(monkeypatch, "stopped", 1, ranks=2) == 1


def test_a_rerun_skips_targets_an_earlier_attempt_finished_and_leaves_their_results_in_its_artifact(
    monkeypatch, tmp_path
):
    group_targets = [
        group_target("gemm-a", [0, 1]),
        group_target("gemm-b", [2], "failure"),
        group_target("moe", [3], "interrupted"),
        group_target("norm", [4], "stopped"),
    ]
    started = run_env(monkeypatch, tmp_path, group_targets, attempt=3, expected_concurrent=2)
    for target in group_targets:
        goal_met = True if target["outcome"] == "success" else None
        write_artifact_result(tmp_path, "result-456-1-0", result(target, target["outcome"], 1, goal_met))

    assert kernel_worker.main(["run"]) == 1

    assert sorted(path.name for path in started.iterdir()) == ["gemm-b", "moe"]
    _, gemm_b, moe, _ = group_targets
    assert read_results(tmp_path) == {
        "gemm-b.json": result(gemm_b, "failure", 3),
        "moe.json": result(moe, "interrupted", 3),
    }


def test_a_rerun_runs_again_targets_whose_earlier_results_do_not_match_this_run(monkeypatch, tmp_path):
    group_targets = [
        group_target("gemm", [0]),
        group_target("moe", [1, 2]),
        group_target("norm", [3]),
        group_target("rope", [4]),
        group_target("topk", [5]),
    ]
    started = run_env(monkeypatch, tmp_path, group_targets, attempt=2, expected_concurrent=5)
    gemm, moe, norm, rope, topk = (result(target, "success", 1, goal_met=True) for target in group_targets)
    gemm["produced_by"]["run_id"] = "999"
    moe["target"] = {**moe["target"], "devices": [1, 3]}
    topk["produced_by"]["attempt"] = "1"
    write_artifact_result(tmp_path, "result-999-1-0", gemm)
    write_artifact_result(tmp_path, "result-456-1-0", moe)
    write_artifact_result(tmp_path, "result-456-1-0", norm, text="not json")
    write_artifact_result(tmp_path, "result-456-2-0", rope)
    write_artifact_result(tmp_path, "result-456-1-0", topk)

    assert kernel_worker.main(["run"]) == 0

    assert sorted(path.name for path in started.iterdir()) == ["gemm", "moe", "norm", "rope", "topk"]

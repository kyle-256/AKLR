"""The whole campaign of one target, with stand-ins for the commands it runs and without other users."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from kernel import kernel_campaign
from kernel.isolated_user import IsolatedUser
from kernel.kernel_campaign import CampaignError, KernelCampaign
from kernel.kernel_scenario import KernelTarget

# Stands in for `python`. Behaviour comes from the files in $FAKE, and every command is noted there.
FAKE_PYTHON = r"""#!{python}
import json, os, subprocess, sys
from pathlib import Path
fake, arguments = Path(os.environ["FAKE"]), sys.argv[1:]
with open(fake / "commands", "a") as log:
    log.write(" ".join(Path(argument).name for argument in arguments[:4]) + "\n")
if "prepare" in arguments:
    run = Path(arguments[arguments.index("--run-dir") + 1])
    schema = Path(arguments[arguments.index("--schema-file") + 1])
    (fake / "prepared").write_text(str(schema) + "\n" + schema.read_text())
    (run / "workspace/forge_experiments/kernelforge").mkdir(parents=True)
    (run / "workspace/kernel.py").write_text("best")
    for command in (["init", "-q"], ["add", "kernel.py"], ["commit", "-qm", "best"]):
        subprocess.run(["git", "-C", run / "workspace", *command], check=True)
    for name in ("forge_loop.sh", "forge_loop_resume.sh"):
        (run / name).write_text('#!/bin/sh\nexec python loop ' + name + ' ' + str(run / "workspace") + '\n')
        (run / name).chmod(0o755)
elif arguments[0] == "loop":
    workspace = Path(arguments[2])
    experiments = workspace / "forge_experiments"
    (experiments / "run.json").write_text("{{}}")
    sessions = json.loads((fake / "sessions").read_text())
    session = sessions.pop(0)
    (fake / "sessions").write_text(json.dumps(sessions))
    with open(experiments / "kernelforge/rounds.jsonl", "a") as rounds:
        for speedup in session["rounds"]:
            rounds.write(json.dumps({{"commit": "HEAD", "kept": bool(speedup), "mean_case_speedup": speedup or None}}) + "\n")
            cases = [{{"speedup": speedup}}]
            (experiments / "dashboard.json").write_text(json.dumps({{"cases": cases}}))
    if session.get("is_cut_off"):
        (workspace / "kernel.py").write_text("unfinished")
    if session.get("waits_for_stop"):
        import time
        while not (workspace / ".stop").exists():
            time.sleep(0.01)
    (experiments / "run_state.json").write_text(json.dumps({{"termination_reason": session["ends"]}}))
elif "forge-finalize" in arguments and Path(arguments[arguments.index("--workspace") + 1], "kernel.py").read_text() != "best":
    sys.exit("the workspace has uncommitted changes")
elif "forge-finalize" in arguments and "forge-finalize" not in (fake / "failing").read_text():
    Path(arguments[arguments.index("--workspace") + 1], "forge_experiments/finalize.md").write_text("reviewed")
elif "publish" in arguments:
    path = Path((fake / "path").read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((fake / "published").read_text())
    print(f"published: {{path}}")
elif "validate" in arguments:
    out = Path(arguments[arguments.index("--out") + 1])
    out.mkdir()
    points = {{"p": {{"axes": {{"m": 1}}, "accuracy": (fake / "accuracy").read_text(), "speedup": 1.2}}}}
    report = {{"validators": [{{"name": "bench", "evaluations": {{arguments[-1]: points}}}}]}}
    (out / "report.json").write_text(json.dumps(report))
    if (fake / "is_measured").exists():
        measured = out / "schemas" / arguments[-1]
        measured.parent.mkdir(parents=True)
        measured.write_text("measured")
elif any(name in arguments for name in (fake / "failing").read_text().split()):
    sys.exit(1)
"""


WORKLOADS = [{"axes": {"m": 1}}, {"axes": {"m": 512}}]
KERNEL = json.dumps({"name": "gemm", "workloads": WORKLOADS, "kernel": {"sources": ["kernel.py"]}})


class LocalUser(IsolatedUser):
    """Runs as the user of the test."""

    def prepare(self):
        shutil.rmtree(self.directory, ignore_errors=True)
        (self.directory / "home/tmp").mkdir(parents=True)
        self.clone.mkdir()
        subprocess.run(["git", "init", "-q", self.clone], check=True)
        self.env |= {
            f"GIT_{role}_{field}": "a@b" for role in ("AUTHOR", "COMMITTER") for field in ("NAME", "EMAIL")
        }

    def start(self, command, **options):
        return subprocess.Popen([*map(str, command)], cwd=self.clone, env=self.env, **options)

    def stop_everything(self):
        pass


@pytest.fixture
def campaign(monkeypatch, tmp_path):
    """Builds the campaign of a target whose loop has the given sessions."""
    schema = tmp_path / "repo/aklr/plugins/aiter/gemm/impls/flydsl/gemm/0a.json"
    schema.parent.mkdir(parents=True)
    schema.write_text(json.dumps({"name": "gemm", "workloads": WORKLOADS, "kernel": {}}))
    (tmp_path / "repo/stack.json").write_text("{}")
    subprocess.run("git init -q && git -c user.name=a -c user.email=a@b commit -q --allow-empty -m a", shell=True,
                   cwd=tmp_path / "repo", check=True)  # fmt: skip
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "python").write_text(FAKE_PYTHON.format(python=sys.executable))
    (fake / "python").chmod(0o755)
    (fake / "claude").write_text('#!/bin/sh\necho "claude $*" >> "$FAKE/commands"\n')
    (fake / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", str(fake), prepend=":")
    monkeypatch.setenv("FAKE", str(fake))
    monkeypatch.setenv("GITHUB_RUN_ID", "7")
    monkeypatch.setenv("SHEPHERD_REQUEST", "comment-1")
    monkeypatch.setenv("SHEPHERD_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("SHEPHERD_EARLIER_CHECKPOINTS", str(tmp_path / "earlier/checkpoints"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kernel_campaign, "IsolatedUser", LocalUser)
    monkeypatch.setattr(kernel_campaign, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(kernel_campaign, "WORK_DIRECTORY", tmp_path / "work")
    monkeypatch.setattr(kernel_campaign, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(kernel_campaign, "find_schema", lambda name: schema)

    def build(
        *sessions, accuracy="passed", failing="", path=None, published=KERNEL, is_measured=True, **fields
    ):
        (fake / "is_measured").unlink(missing_ok=True)
        if is_measured:
            (fake / "is_measured").touch()
        (fake / "sessions").write_text(json.dumps(sessions))
        (fake / "accuracy").write_text(accuracy)
        (fake / "failing").write_text(failing)
        (fake / "path").write_text(path or "aklr/plugins/aiter/gemm/impls/flydsl/gemm/1b.json")
        (fake / "published").write_text(published)
        (fake / "commands").write_text("")
        return KernelCampaign(KernelTarget(id="a", schema="gemm", **fields), [0], "http://127.0.0.1:1")

    build.commands = lambda: (fake / "commands").read_text()
    return build


def test_a_loop_without_directions_left_delivers_the_validated_kernel(campaign, tmp_path):
    result = campaign({"rounds": [0, 1.3], "ends": "directions_exhausted"}).run()
    assert (result.status, result.goal_met) == ("success", True)
    assert result.details["points"] == [{"axes": {"m": 1}, "accuracy": "passed", "speedup": 1.2}]
    assert (
        tmp_path / "results/kernels/aklr/plugins/aiter/gemm/impls/flydsl/gemm/1b.json"
    ).read_text() == KERNEL
    # Dispatch serves no kernel without its measurements.
    measured = tmp_path / "results/measured/aklr/plugins/aiter/gemm/impls/flydsl/gemm/1b.json"
    assert measured.read_text() == "measured"
    assert (tmp_path / "results/logs/a/finalize.md").read_text() == "reviewed"
    commands = campaign.commands()
    steps = [
        "claude -p reply ok",
        "prepare",
        "loop",
        "forge-ablate",
        "forge-finalize",
        "driver.py",
        "forge-distill",
        "publish",
        "validate",
    ]
    positions = [commands.index(step) for step in steps]
    assert positions == sorted(positions)
    assert (tmp_path / "results/checkpoints/a").read_text() == "round 2 of run 7"


def test_the_time_limit_leaves_the_goal_of_maximize_open(campaign):
    result = campaign({"rounds": [1.3], "ends": "budget_exhausted"}).run()
    assert result.status == "unmet" and result.details["reason"] == "the time limit was reached"


@pytest.mark.parametrize("speedup, status", [(1.1, "success"), (1.25, "unmet")])
def test_a_reached_speedup_stops_the_loop_and_the_validation_decides(campaign, speedup, status):
    session = {"rounds": [1.3], "waits_for_stop": True, "ends": "force_stop"}
    assert campaign(session, speedup=speedup).run().status == status


def test_no_faster_kernel_stops_without_a_review(campaign):
    result = campaign({"rounds": [0], "ends": "directions_exhausted"}).run()
    assert result.status == "stopped" and "forge-finalize" not in campaign.commands()


def test_a_rejected_kernel_is_not_delivered(campaign, tmp_path):
    result = campaign({"rounds": [1.3], "ends": "directions_exhausted"}, accuracy="failed").run()
    assert result.status == "unmet" and "rejected" in result.details["reason"]
    assert not (tmp_path / "results/kernels").exists() and not (tmp_path / "results/measured").exists()


def test_a_kernel_without_its_measurements_is_not_delivered(campaign, tmp_path):
    with pytest.raises(CampaignError, match="measured"):
        campaign({"rounds": [1.3], "ends": "directions_exhausted"}, is_measured=False).run()
    assert not (tmp_path / "results/kernels").exists()


def test_a_crashed_loop_is_resumed(campaign):
    crash = {"rounds": [], "ends": None}
    assert campaign(crash, {"rounds": [1.3], "ends": "directions_exhausted"}).run().status == "success"
    assert "loop forge_loop_resume.sh" in campaign.commands()


def test_a_loop_that_crashes_twice_without_a_round_is_given_up(campaign):
    crash = {"rounds": [], "ends": None}
    with pytest.raises(CampaignError, match="crashed twice"):
        campaign(crash, crash).run()


def test_a_retry_after_the_loop_repeats_only_the_later_steps(campaign):
    session = {"rounds": [1.3], "ends": "directions_exhausted"}
    with pytest.raises(CampaignError, match="reviewing"):
        campaign(session, failing="forge-finalize").run()
    assert campaign().run().status == "success"
    assert "prepare" not in campaign.commands() and "loop forge_loop" not in campaign.commands()


def test_a_later_run_resumes_the_saved_state_unless_the_schema_changed(campaign, monkeypatch, tmp_path):
    campaign({"rounds": [1.3], "ends": "budget_exhausted"}).run()
    monkeypatch.setenv("SHEPHERD_REQUEST", "comment-2")
    (tmp_path / "earlier").mkdir()
    (tmp_path / "results/checkpoints").rename(tmp_path / "earlier/checkpoints")
    monkeypatch.setenv("GITHUB_RUN_ID", "8")
    session = {"rounds": [1.4], "ends": "directions_exhausted"}
    assert campaign(session).run().status == "success"
    assert "prepare" not in campaign.commands() and "loop forge_loop_resume.sh" in campaign.commands()

    shutil.rmtree(tmp_path / "results")
    (tmp_path / "repo/stack.json").write_text('{"aiter": "new"}')
    assert campaign(session).run().status == "success"
    assert "prepare" in campaign.commands()


def test_a_later_run_of_the_same_request_gets_no_new_time_limit(campaign, monkeypatch, tmp_path):
    campaign({"rounds": [1.3], "ends": "budget_exhausted"}).run()
    state = tmp_path / "results/checkpoints/a.state.tar.json"
    state.write_text(json.dumps({**json.loads(state.read_text()), "hours_used": 11.8}))
    monkeypatch.setenv("GITHUB_RUN_ID", "8")
    # Also not when Shepherd changed the target, even if the work then starts over.
    for fields in ({}, {"speedup": 1.1}, {"points": [{"m": 1}]}, {"backend": "triton"}):
        result = campaign(**fields).run()
        assert result.details["reason"].startswith("the time limit was reached")
        assert "loop" not in campaign.commands() and "prepare" not in campaign.commands()


def test_a_loop_that_outlasts_its_time_limit_is_ended(campaign, monkeypatch):
    def kill(user):
        for process in user.started:
            process.kill()

    def start(user, command, **options):
        process = start_unwatched(user, command, **options)
        user.started = [*getattr(user, "started", []), process]
        return process

    start_unwatched = LocalUser.start
    monkeypatch.setattr(LocalUser, "start", start)
    monkeypatch.setattr(LocalUser, "stop_everything", kill)
    monkeypatch.setattr(kernel_campaign, "LOOP_GRACE_HOURS", -12 + 0.5 / 3600)
    endless = {"rounds": [], "waits_for_stop": True, "ends": None}
    with pytest.raises(CampaignError, match="crashed twice"):
        campaign(endless, endless).run()


def test_a_round_that_was_cut_off_does_not_reach_the_review(campaign):
    session = {"rounds": [1.3], "is_cut_off": True, "ends": "budget_exhausted"}
    assert campaign(session).run().details["points"]


def test_an_unfinished_line_of_the_rounds_is_skipped(campaign):
    started = campaign()
    rounds = started.experiments / "kernelforge/rounds.jsonl"
    started.agent.prepare()
    rounds.parent.mkdir(parents=True)
    rounds.write_text('{"kept": true}\n{"kept": fal')
    assert started._rounds() == [{"kept": True}]


def test_the_starting_kernel_is_handed_to_prepare(campaign, monkeypatch):
    steps = {}
    started = campaign(starting_kernel="harness/start")
    started.agent.prepare()
    monkeypatch.setattr(started, "_step", lambda stage, command, **_: steps.update({stage: command}))
    started._prepare()
    assert steps["preparing"][-2:] == ["--starting-kernel", started.agent.clone / "harness/start"]


def test_a_kernel_file_that_changes_the_schema_is_refused(campaign, tmp_path):
    changed = json.dumps({**json.loads(KERNEL), "workloads": []})
    with pytest.raises(CampaignError, match="changes the schema"):
        campaign({"rounds": [1.3], "ends": "directions_exhausted"}, published=changed).run()
    assert not (tmp_path / "results/kernels").exists()


def test_a_target_with_points_prepares_and_delivers_only_these(campaign, tmp_path):
    session = {"rounds": [1.3], "ends": "directions_exhausted"}
    small = {**json.loads(KERNEL), "workloads": WORKLOADS[:1]}
    fields = {"points": [{"m": 1}], "published": json.dumps(small)}
    started = campaign(session, **fields)
    assert started.run().status == "success"
    path, text = (tmp_path / "bin/prepared").read_text().split("\n")
    assert json.loads(text) == {**small, "kernel": {}}
    # Outside the clone, where `aklr export check` would reject it, at the path that tells forge_task the plugin.
    assert path.endswith("/aklr/plugins/aiter/gemm/impls/flydsl/gemm/0a.json")
    assert not Path(path).is_relative_to(started.agent.clone)

    shutil.rmtree(tmp_path / "results")
    with pytest.raises(CampaignError, match="changes the schema"):
        campaign(session, points=[{"m": 1}]).run()


def test_a_path_outside_the_schemas_folder_is_not_published(campaign):
    session = {"rounds": [1.3], "ends": "directions_exhausted"}
    with pytest.raises(CampaignError, match="publish"):
        campaign(session, path="aklr/plugins/aiter/other/impls/flydsl/gemm/1b.json").run()


def test_the_agent_sees_no_private_variable(campaign, monkeypatch):
    for name in ("GITHUB_TOKEN", "ACTIONS_RUNTIME_TOKEN", "MODEL_API_KEY", "INPUT_X"):
        monkeypatch.setenv(name, "secret")
    started = campaign()
    assert "secret" not in started.agent.env.values() and "secret" not in started.validator.env.values()
    assert not [name for name in started.validator.env if name.startswith("ANTHROPIC")]

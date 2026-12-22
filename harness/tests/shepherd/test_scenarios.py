"""Every scenario of the routing table is connected the way .github/aw/instructions.md asks, and the small programs in
the workflows and actions do what they say."""

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SHEPHERD = ROOT / "harness/automations/shepherd"
_, FRONTMATTER, BODY = (SHEPHERD / "workflows/shepherd.md").read_text().split("---\n", 2)
FRONTMATTER = yaml.safe_load(FRONTMATTER)
ROWS = [
    [cell.strip().strip("`") for cell in line.strip("|").split("|")]
    for line in BODY.splitlines()
    if line.startswith("| `")
]
SCENARIOS = [row[0] for row in ROWS]
WORKERS = FRONTMATTER["safe-outputs"]["dispatch-workflow"]["workflows"]
COMMON_INPUTS = {"issue", "targets", "deliver", "request", "reason", "continues", "round", "aw_context"}


def test_every_scenario_has_a_row_a_playbook_a_label_and_a_worker():
    assert SCENARIOS and len(WORKERS) == len(SCENARIOS)
    for _, asks, not_this, playbook in ROWS:
        assert asks and not_this
        assert (ROOT / playbook).parent == SHEPHERD / "playbooks" and (ROOT / playbook).is_file()
    # YAML 1.1 reads the key `on` as True.
    assert FRONTMATTER[True]["label_command"]["names"] == [f"shepherd:{name}" for name in SCENARIOS]


@pytest.mark.parametrize("name", WORKERS)
def test_a_worker_takes_the_common_inputs_and_uses_the_common_steps(name):
    worker = yaml.safe_load((SHEPHERD / f"workflows/{name}.yml").read_text())
    assert worker["run-name"].endswith(
        "#${{ inputs.issue || '0' }} (${{ inputs.request || format('run-{0}', github.run_id) }})"
    )
    assert COMMON_INPUTS <= set(worker[True]["workflow_dispatch"]["inputs"])
    assert {"plan", "worker", "dashboard", "finish", "wake"} <= set(worker["jobs"])
    used = {step.get("uses") for job in worker["jobs"].values() for step in job["steps"]}
    assert {
        f"./harness/automations/shepherd/actions/{action}" for action in ("run", "finish", "wake")
    } <= used
    assert "!endsWith(github.actor, '[bot]')" in worker["jobs"].get("deliver", {}).get(
        "if", "!endsWith(github.actor, '[bot]')"
    )


def test_the_common_code_names_no_scenario():
    common = [
        path
        for directory in ("scripts/common", "actions")
        for path in (SHEPHERD / directory).rglob("*")
        if path.suffix in {".py", ".cjs", ".yml"}
    ]
    assert common
    for path in common:
        for name in SCENARIOS:
            assert name not in path.read_text().lower(), f"{path} names the scenario {name}"


def bash(script, directory, answers=None, **environment):
    """Run a step's script with a `gh` that records its calls and answers `gh <command>` from `answers`."""
    fake = directory / "bin/gh"
    fake.parent.mkdir(exist_ok=True)
    cases = "".join(
        f"  {shlex.quote(command)}*) printf '%b' {shlex.quote(answer)} ;;\n"
        for command, answer in (answers or {}).items()
    )
    fake.write_text(
        f'#!/bin/bash\necho "$*" >> {directory}/calls\ncase "$*" in\n{cases}'
        f"  'workflow run'*) cat > {directory}/dispatched ;;\nesac\n"
    )
    fake.chmod(0o755)
    environment = {**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}", **environment}
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", script], cwd=directory, env=environment)
    calls = (directory / "calls").read_text().splitlines() if (directory / "calls").exists() else []
    return done.returncode, calls


WAKE = yaml.safe_load((SHEPHERD / "actions/wake/action.yml").read_text())["runs"]["steps"][-1]["run"]


@pytest.mark.parametrize(
    "plan, state, woken",
    [
        ({"aw_context": "{}", "round": "0"}, "OPEN", True),
        ({"aw_context": "{}", "round": "2"}, "OPEN", True),
        ({"aw_context": "{}", "round": "3"}, "OPEN", False),
        ({"aw_context": "{}", "round": "0"}, "CLOSED", False),
        ({"aw_context": "", "round": "0"}, "OPEN", False),
    ],
)
def test_a_run_shepherd_dispatched_wakes_it_with_the_same_request(tmp_path, plan, state, woken):
    plan = {"issue": "42", "request": "comment-7", **plan}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    code, _ = bash(
        WAKE,
        tmp_path,
        {"issue view": f"{state}\\n"},
        GITHUB_RUN_ID="10",
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
    )
    assert code == 0
    assert (tmp_path / "dispatched").exists() == woken
    if woken:
        assert json.loads((tmp_path / "dispatched").read_text()) == {
            "issue": "42",
            "request": "comment-7",
            "aw_context": "{}",
            "resume_run": "10",
            "round": str(int(plan["round"]) + 1),
        }


CONTROL = FRONTMATTER["safe-outputs"]["jobs"]["control-run"]["steps"][0]["run"]
RUN = "Example worker #42 (comment-7)\\tmain\\tworkflow_dispatch\\n"


@pytest.mark.parametrize(
    "action, run_id, view, applied",
    [
        ("cancel", "10", RUN, "run cancel 10"),
        ("rerun", "10", RUN, "run rerun 10 --failed"),
        ("cancel", "10", RUN.replace("#42", "#420"), None),
        ("cancel", "10", RUN.replace("main", "other"), None),
        ("cancel", "10", "ci\\tmain\\tpush\\n", None),
        ("cancel", "10 --repo x", RUN, None),
        ("delete", "10", RUN, None),
    ],
)
def test_control_reaches_only_a_worker_run_of_the_same_issue(tmp_path, action, run_id, view, applied):
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"items": [{"type": "control_run", "action": action, "run_id": run_id}]}))
    code, calls = bash(CONTROL, tmp_path, {"run view": view}, ISSUE="42", GH_AW_AGENT_OUTPUT=str(output))
    assert (code == 0) == bool(applied)
    assert [call for call in calls if not call.startswith("run view")] == ([applied] if applied else [])


GUARD = FRONTMATTER["safe-outputs"]["steps"][0]["run"]
TRUSTED = {
    "TRUSTED_ISSUE": "42",
    "TRUSTED_REQUEST": "comment-7",
    "GIVEN_TARGETS": "",
    "RESUME_RUN": "10",
    "ROUND": "1",
}


@pytest.mark.parametrize(
    "changes, allowed",
    [
        ({}, True),
        ({"continues": ""}, False),
        ({"round": "0"}, False),
        ({"deliver": "true"}, False),
        ({"issue": "43"}, False),
        ({"request": "comment-8"}, False),
        ({"targets": "{}"}, False),
    ],
)
def test_shepherd_may_dispatch_only_for_the_trusted_request(tmp_path, changes, allowed):
    inputs = {
        "deliver": "false",
        "issue": "42",
        "request": "comment-7",
        "continues": "10",
        "round": "1",
        "targets": "[]",
    }
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"items": [{"type": "dispatch_workflow", "inputs": {**inputs, **changes}}]}))
    code, _ = bash(GUARD, tmp_path, GH_AW_AGENT_OUTPUT=str(output), **TRUSTED)
    assert (code == 0) == allowed


def test_the_title_every_worker_uses_is_the_one_control_checks():
    assert re.search(r"\^\[\^#\]\+ #\$ISSUE", CONTROL)

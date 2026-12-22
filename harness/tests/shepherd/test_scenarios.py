"""Every scenario in scenarios.json is connected the way .github/aw/instructions.md asks."""

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SHEPHERD = ROOT / "harness/automations/shepherd"
SCENARIOS = json.loads((SHEPHERD / "scenarios.json").read_text())
COMMON_INPUTS = {"request", "issue", "targets", "deliver", "aw_context"}
TITLE = "#${{ inputs.issue || '0' }} (${{ inputs.request || format('run-{0}', github.run_id) }})"


def workflow(name):
    # YAML 1.1 reads the key `on` as True.
    return yaml.safe_load((SHEPHERD / f"workflows/{name}.yml").read_text())


@pytest.fixture(scope="module")
def shepherd():
    _, frontmatter, body = (SHEPHERD / "workflows/shepherd.md").read_text().split("---\n", 2)
    return yaml.safe_load(frontmatter), body


@pytest.mark.parametrize("name", SCENARIOS)
def test_a_scenario_is_registered_completely(name):
    assert re.fullmatch(r"[a-z][a-z0-9-]*", name)
    assert name not in {"pause", "resume", "cancel", "retry", "running"}
    assert set(SCENARIOS[name]) == {"title", "workflow", "playbook"}


@pytest.mark.parametrize("name", SCENARIOS)
def test_its_worker_takes_the_common_inputs_and_uses_the_common_steps(name):
    worker = workflow(SCENARIOS[name]["workflow"])
    assert worker["name"] == SCENARIOS[name]["workflow"]
    assert worker["run-name"].endswith(TITLE)
    assert set(worker[True]) == {"workflow_dispatch"}
    assert COMMON_INPUTS <= set(worker[True]["workflow_dispatch"]["inputs"])
    used = {step.get("uses") for job in worker["jobs"].values() for step in job["steps"]}
    assert "./harness/automations/shepherd/actions/preflight" in used
    assert "./harness/automations/shepherd/actions/record" in used


@pytest.mark.parametrize("name", SCENARIOS)
def test_shepherd_can_delegate_it_by_its_playbook(name, shepherd):
    frontmatter, body = shepherd
    scenario = SCENARIOS[name]
    assert (SHEPHERD / f"playbooks/{scenario['playbook']}.md").is_file()
    assert f"../playbooks/{scenario['playbook']}.md" in frontmatter["imports"]
    assert scenario["workflow"] in frontmatter["safe-outputs"]["dispatch-workflow"]["workflows"]
    assert re.search(rf"^\| `{name}` \| .+ \| `{scenario['workflow']}` \|$", body, re.MULTILINE)


def test_the_dashboard_follows_every_worker():
    followed = workflow("shepherd-events")[True]["workflow_run"]["workflows"]
    assert sorted(followed) == sorted(scenario["workflow"] for scenario in SCENARIOS.values())


def test_the_common_code_names_no_scenario():
    common = [*(SHEPHERD / "scripts/common").iterdir(), *(SHEPHERD / "actions").rglob("action.yml")]
    for path in common:
        if path.is_file():
            for name in SCENARIOS:
                assert name not in path.read_text().lower(), f"{path} names the scenario {name}"

"""Every scenario in scenarios.json is connected the way .github/aw/instructions.md asks."""

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SHEPHERD = ROOT / "harness/automations/shepherd"
SCENARIOS = json.loads((SHEPHERD / "scenarios.json").read_text())
COMMON_INPUTS = {"request", "issue", "targets", "deliver", "continues", "aw_context"}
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
    assert set(SCENARIOS[name]) == {"title", "workflow"}


@pytest.mark.parametrize("name", SCENARIOS)
def test_its_worker_takes_the_common_inputs_and_uses_the_common_steps(name):
    worker = workflow(SCENARIOS[name]["workflow"])
    assert worker["name"] == SCENARIOS[name]["workflow"]
    assert worker["run-name"].endswith(TITLE)
    assert set(worker[True]) == {"workflow_dispatch"}
    assert COMMON_INPUTS <= set(worker[True]["workflow_dispatch"]["inputs"])
    used = {step.get("uses") for job in worker["jobs"].values() for step in job["steps"]}
    assert "./harness/automations/shepherd/actions/preflight" in used
    assert "./harness/automations/shepherd/actions/run" in used
    assert "./harness/automations/shepherd/actions/record" in used


@pytest.mark.parametrize("name", SCENARIOS)
def test_shepherd_may_dispatch_its_worker(name, shepherd):
    frontmatter, _ = shepherd
    assert SCENARIOS[name]["workflow"] in frontmatter["safe-outputs"]["dispatch-workflow"]["workflows"]


def test_the_routing_table_describes_every_scenario(shepherd):
    _, body = shepherd
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in body.splitlines()
        if line.startswith("| `")
    ]
    assert [row[0] for row in rows] == [f"`{name}`" for name in SCENARIOS]
    for _, asks, not_this, playbook in rows:
        assert asks and not_this
        assert (ROOT / playbook.strip("`")).is_file()
        assert Path(playbook.strip("`")).parent == Path("harness/automations/shepherd/playbooks")


def test_the_dashboard_follows_every_worker():
    followed = workflow("shepherd-events")[True]["workflow_run"]["workflows"]
    assert sorted(followed) == sorted(scenario["workflow"] for scenario in SCENARIOS.values())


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

"""The flow's rehearsal (discover/flow) with discover/card/machine.py as its card program: the job directory stage ⑧
makes is what the program reads, and the records it writes are what ⑧ to ⑩ judge. The machine's own needs (install,
confinement, engine, cards) are stand-ins, as in test_discover_card_machine.py, and so is the chain ⑦ leaves."""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def beside(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


flows = beside("test_discover_flow")
machines = beside("test_discover_card_machine")

from discover.flow import rehearse as setting  # noqa: E402

pytestmark = flows.pytestmark

# The card program of the rehearsed runner. The rehearsal's ⑦ leaves a placeholder of a chain: what patch/chain.py
# would have left of each candidate is put in its place, and then the machine program is run.
CARD_PROGRAM = """
import json, os, subprocess, sys
from pathlib import Path
stand_ins, job_file, out, tree = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, stand_ins)
import test_discover_card_machine as machines
job, at = json.loads(job_file.read_text()), job_file.parent
aiter = {"commit": "1" * 40, "version": "0", "from": "manifest"}
base = subprocess.check_output(["git", "-C", tree, "rev-parse", "HEAD"], text=True).strip()
# the stand-in sample does not say what its server was launched with, as a capture does
manifest = at / job["sample"]["manifest"]
launch = {"launch": {"profile": {"env": {"STAND_IN": "1"}}}}
manifest.write_text(json.dumps(json.loads(manifest.read_text()) | launch))
for item, files in job["candidates"].items():
    name, chain, patch = item.lower(), at / files["chain"], (at / files["patch"]).read_text()
    side = name.split("-")[0]
    case = {"native": {"ops": ["aten::mm"], "launches_without_an_operator": 0},
            "call_site": {"file": "sglang/srt/model.py", "function": "Model.mlp"},
            "takeover": {"contract": "gemm@1.0"}, "server": machines.cards.server_of(), "aiter": aiter}
    said = {
        "summary.json": json.dumps(
            {"base": base, "rows": [{"id": name, "tests": {"exit": 0, "doubles_unheld": [], "wired": True}}]}),
        f"handoff/{side}/index.json": json.dumps([{"id": name, "holds": []}]),
        f"handoff/{side}/{name}/case.json": json.dumps(case),
        f"write/{name}/plugin.patch": patch,
        f"write/{name}/verify.json": json.dumps(
            {"verdict": "taken", "numbers": {"status": "match"}, "aiter": aiter}),
    }
    machines.cards.write(chain, said)

# the machine the sample was taken of: the same weights and recipe
sampled = json.loads((at / job["sample"]["plan"]).read_text())
here = at.parent / "stand-in-machine"
here.mkdir()
programs, hub = machines.stand_ins(here)
repo = hub / ("models--" + sampled["weights"]["repo"].replace("/", "--"))
(repo / "snapshots/r1").mkdir(parents=True)
(repo / "refs").mkdir()
(repo / "refs/main").write_text("r1\\n")
said = json.loads(programs.read_text())
plan = {"framework": {"id": "sglang"}, "recipe": {}, "client": {"repo": "o/c", "sha": "0" * 40},
        "workloads": [{"id": "w", "isl": 900, "osl": 100, "num_prompts_per_conc": 1, "min_num_prompts": 4,
                       "random_range_ratio": 1.0}]}
plan |= {key: sampled[key] for key in ("weights", "recipe_sha256", "registered_sha256") if key in sampled}
said["resolve"] = [sys.executable, "-c", f"print('RESOLVED ' + {json.dumps(json.dumps(plan))})"]
(here / "job.py").write_text(
    "import sys; from pathlib import Path; "
    "Path(sys.argv[sys.argv.index('--out') + 1]).mkdir(parents=True, exist_ok=True)")
(here / "judge.py").write_text('''
import json, sys
from pathlib import Path
given = lambda name: Path(sys.argv[sys.argv.index(name) + 1])
served = {"outcome": "wired_served", "why": [], "ranks": {"P": {"0": {"served": {"gemm@1.0": 3}}}}}
questions = json.loads((given("--plan") / "plan.json").read_text())["questions"]
(given("--runs") / "judge.json").write_text(json.dumps({name: served for name in questions}))
''')
said["job"], said["judge"] = [sys.executable, str(here / "job.py")], [sys.executable, str(here / "judge.py")]
programs.write_text(json.dumps(said))
os.environ["HF_HUB_CACHE"] = str(hub)
program = machines.CARD / "machine.py"
words = [sys.executable, "-I", "-B", str(program), str(job_file), out, "--tree", tree]
os.execv(sys.executable, [*words, "--programs", str(programs)])
"""


@pytest.fixture(scope="module")
def walked(tmp_path_factory):
    place = tmp_path_factory.mktemp("flow-machine")
    setting.set_up(place / "setup", machines.REPO, {})
    (place / "card_program.py").write_text(CARD_PROGRAM)
    runner = json.loads((place / "setup/runner.json").read_text())
    runner["programs"]["card"] = [
        sys.executable,
        "-B",
        str(place / "card_program.py"),
        str(HERE),
        "{job}",
        "{out}",
        "{tree}",
    ]
    (place / "setup/runner.json").write_text(json.dumps(runner))
    before = os.environ.get("GIT_NO_LAZY_FETCH")
    os.environ["GIT_NO_LAZY_FETCH"] = "1"
    try:
        flows.rehearse(place)
    finally:
        if before is None:
            del os.environ["GIT_NO_LAZY_FETCH"]
    return place


def test_the_chain_ends_as_the_rehearsal_does_with_the_machine_program(walked):
    said = flows.report(walked)
    assert said["ended"] == "complete", said
    assert [row["status"] for row in said["stages"]] == ["passed"] * 11, said["stages"]
    assert flows.candidate(walked, flows.KEPT) == ("kept", "")
    assert flows.candidate(walked, flows.GAINLESS) == ("rolled_back", "no_gain")
    machine = walked / "run/08-card/attempt-1/machine"
    check = json.loads((machine / "isolation_check.json").read_text())
    assert check["passed"] is True and check["stand_in"] is True, check
    for item in (flows.KEPT, flows.GAINLESS):
        record = json.loads((machine / f"card/{item}.json").read_text())
        assert record["vram"]["fits"] is True and record["precision"] == {"above_native": False}, record
        assert json.loads((machine / f"compare/{item}.json").read_text())["outcome"] == "measured"

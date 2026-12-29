"""A candidate that only lacks a measurement: ⑤ lets it on where it can be measured, ⑥ freezes, asks and seals its plan
with supplement/measure.py itself and no model, ⑦ holds the plan to numbers alone and ⑦+ asks nobody."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover.flow import measure, state  # noqa: E402
from discover.flow.interface import FAILED, JUDGED, PASSED, Stop  # noqa: E402
from discover.flow.stages import patch, review, triage, verify  # noqa: E402

IMAGE = "example/serving@sha256:" + "a" * 64
MEASURED = "aklr/plugins/x/impls/triton/k/0123456789abcdef.json"
TAKEN_FROM = "aklr/plugins/x/impls/triton/z/fedcba9876543210.json"
TRIED = "aklr/plugins/x/impls/triton/k2/00112233445566aa.json"
SCHEMA = {
    "contract_id": "x@1.0",
    "compare": {},
    "kernel": {"sources": ["a"]},
    "workloads": [{"axes": {"n": 48}}],
}
CALL_SITE = {"file": "aiter/ops/x.py", "line": 7, "function": "f"}
ROW = {"phase": "decode", "id": "Q1", "verdict": "points_missing", "section": "check", "call_site": CALL_SITE}
# the guard list and the check without a card: it says of every entry and size what native.json holds
GATE = """
import json, pathlib, sys
here = pathlib.Path(__file__).parent
program, words = sys.argv[2], sys.argv[3:]
if program == "native_check.py" and (here / "refuse").exists():
    sys.exit(3)
if words == ["--help"]:
    sys.exit(0)
if (here / "ends").exists():
    sys.exit(int((here / "ends").read_text()))
with open(here / "asked", "a") as asked:
    asked.write(json.dumps([program, words]) + "\\n")
given = dict(zip(words[::2], words[1::2]))
status = json.loads((here / "native.json").read_text())
plan = json.loads((pathlib.Path(given["--plan"]) / "plan.json").read_text())
lines = [
    "FACTS " + json.dumps({"schema": e["schema"], "axes": axes, "said": {"status": status, "why": "told so"}})
    for e in plan["entries"]
    for axes in e["rows"]
]
pathlib.Path(given["--out"]).write_text("\\n".join(lines) + "\\n")
"""
BOUNDARY = """
import json, sys
open(sys.argv[sys.argv.index("--out") + 1], "w").write(json.dumps({"passed": True}))
"""


def write(path, said):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(said if isinstance(said, str) else json.dumps(said, indent=2) + "\n")


def listing(at):
    """What supplement/candidates.py leaves: a point to measure, a new file to try and one of another question."""
    row = {"contract": "x@1.0", "var_axes": ["n"], "native": {"ops": ["aiter::x"]}}
    row |= {"axes": {"width": 64}, "dtypes": {"a": "float16"}, "attrs": {}, "layout": "row_major"}
    measured = row | {"axes": {"width": 64, "n": 48}, "schemas": [MEASURED], "sources": ["decode:Q1"]}
    tried = row | {
        "rows": [{"n": 48}],
        "schema": TRIED,
        "from": TAKEN_FROM,
        "differs": [],
        "sources": ["decode:Q1"],
    }
    other = tried | {"schema": "aklr/plugins/x/impls/triton/k3/ff.json", "sources": ["prefill:Q1"]}
    write(at / "schemas" / TRIED, SCHEMA)
    write(at / "schemas" / other["schema"], SCHEMA)
    write(at / "measure.json", {"measure": [measured], "try": [tried, other], "others": []})


class Run:
    """As much of the engine's context as these stages ask for."""

    def __init__(self, root, monkeypatch, image_ref=IMAGE, status="same"):
        self.root = root
        fake = root / "fake"
        write(fake / "gate.py", GATE)
        write(fake / "boundary.py", BOUNDARY)
        write(fake / "native.json", json.dumps(status))
        monkeypatch.setattr(patch, "FLOW", fake)
        self.fake = fake
        tree = root / "tree"
        write(tree / "stack.json", {"aiter": "1" * 40})
        for name in (MEASURED, TAKEN_FROM):
            write(tree / name, SCHEMA)
        git = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@localhost"]
        for words in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "tree"]):
            subprocess.run([*git, *words], check=True)
        (root / "image/rootfs").mkdir(parents=True)
        write(root / "image/config.json", {})
        check = {"gate": ["{python}", str(fake / "gate.py")], "image": str(root / "image")}
        check |= {"image_ref": image_ref} if image_ref else {}
        self.runner, self.fixed = {"tree": str(tree), "check": check}, {"tree": "c" * 40}
        self.config = {"workload": "m/mi355x/sglang/x", "concurrency": 8}
        self.redo, self.rehearsal, self.log = set(), False, lambda text: None
        command = ["python3", "-m", "sglang.launch_server", "--model-path", "${E2E_MODEL_PATH}"]
        manifest = {"workload": "m/mi355x/sglang/x", "launch": {"baseline": {"command": command}}}
        write(root / "capture/manifest.json", manifest)
        write(root / "entry.json", {"capture": str(root / "capture")})
        write(root / "candidates.json", {"decode-Q1": ROW})
        self.stages = {}

    def output(self, stage, name, item=None):
        if stage == "discover":
            return self.root / "candidates.json"
        if stage == "sample":
            return self.root / "entry.json"
        directory, outcome = self.stages[stage]
        return directory / outcome.outputs[name]

    def facts(self, stage, item):
        return self.stages[stage][1].facts

    def items(self, stage):
        return {"decode-Q1": {"outputs": self.stages[stage][1].outputs}}

    def to(self, stage, tiers=("measure",)):
        """Run the stages up to ``stage`` on decode-Q1 and return its outcome there."""
        out = self.root / "records/05-triage/attempt-1"
        listing(out / "supplement")
        points = {("decode", "Q1"): [{"tier": t, "contract": "x@1.0", "axes": {"width": 64}} for t in tiers]}
        said = triage.judged(self, out, "decode-Q1", ROW, {}, points)
        self.stages["triage"] = out, said
        for name, one in (("patch", patch.Patch()), ("verify", verify.Verify()), ("review", review.Review())):
            if stage == "triage" or said.status != PASSED:
                break
            out = self.root / f"records/{name}/attempt-1"
            out.mkdir(parents=True)
            said = one.run(self, out, ["decode-Q1"])["decode-Q1"]
            self.stages[name] = out, said
            if name == stage:
                break
        return said


def test_a_candidate_that_can_be_measured_takes_its_own_rows_on(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch)
    said = run.to("triage")
    assert (said.status, said.facts["class"]) == (PASSED, "measure")
    points = run.output("triage", "points", "decode-Q1")
    rows = json.loads((points / "measure.json").read_text())
    assert [row["sources"] for row in rows["measure"] + rows["try"]] == [["decode:Q1"], ["decode:Q1"]]
    assert sorted(p.relative_to(points).as_posix() for p in points.rglob("*.json")) == sorted(
        ["measure.json", f"schemas/{TRIED}"]
    )


def test_points_that_need_a_kernel_do_not_hold_back_those_that_can_be_measured(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch)
    said = run.to("triage", ("try", "write"))
    assert (said.status, said.facts["class"]) == (PASSED, "measure")
    assert said.facts["to_write"] == [{"contract": "x@1.0", "axes": {"width": 64}}]
    held = json.loads(run.output("triage", "kernels", "decode-Q1").read_text())
    assert (held["candidate"], held["workload"], held["concurrency"]) == ("decode-Q1", "m/mi355x/sglang/x", 8)
    assert [point["tier"] for point in held["points"]] == ["write"]


def test_where_nothing_can_be_measured_now_the_missing_kernel_is_what_is_left(tmp_path, monkeypatch):
    said = Run(tmp_path, monkeypatch, image_ref=None).to("triage", ("try", "write"))
    assert (said.status, said.destination, said.reason) == (JUDGED, "kernel_target", "kernel_missing")
    assert said.facts["to_write"]


def test_the_image_held_to_the_sample_serves_where_the_runner_names_none(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch, image_ref=None)
    held = {"check_image_ref": IMAGE, "check_aiter": "1" * 40}
    run.places, run.record = {"preflight": None}, lambda name: ({"facts": held}, None)
    said = run.to("triage")
    assert (said.status, said.facts["class"]) == (PASSED, "measure")


def test_without_the_image_of_the_card_s_machine_it_is_not_measured(tmp_path, monkeypatch):
    said = Run(tmp_path, monkeypatch, image_ref=None).to("triage")
    assert (said.status, said.destination) == (JUDGED, "to_measure")
    assert "names no image_ref" in said.error


def test_its_plan_is_frozen_asked_and_sealed_without_a_model(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch)
    said = run.to("patch")
    assert said.status == PASSED, said.error
    plan = run.output("patch", "measure_plan", "decode-Q1")
    sealed = json.loads((plan / "plan.json").read_text())
    assert sealed["environment"]["image"] == IMAGE and "check" in sealed
    assert sorted(entry["schema"] for entry in sealed["entries"]) == sorted([MEASURED, TRIED])
    server = json.loads((plan / "server.json").read_text())["server"]
    assert server["command_of"] == "sample"
    assert said.facts["sites"] == {"x@1.0": "aiter.ops.x.f"} and said.facts["entries"] == 2
    asked = [json.loads(line)[0] for line in (run.fake / "asked").read_text().splitlines()]
    assert asked == ["native_check.py"] and not list(tmp_path.rglob("model_use.jsonl"))


def test_a_baseline_that_is_not_what_the_sample_ran_ends_the_candidate(tmp_path, monkeypatch):
    said = Run(tmp_path, monkeypatch, status="differs").to("patch")
    assert (said.status, said.reason, said.destination) == (JUDGED, "baseline_not_same", "cannot_judge")


def test_a_plan_that_cannot_be_sealed_for_another_reason_judges_nothing(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch)
    write(Path(run.runner["tree"]) / "stack.json", {"aiter": "2" * 40})  # a checkout with a change of its own
    said = run.to("patch")
    assert (said.status, said.reason, said.destination) == (FAILED, "seal", "")
    assert "without changes of its own" in said.error


def test_no_plan_is_made_past_a_guard_list_that_does_not_take_the_check(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch)
    (run.fake / "refuse").touch()
    with pytest.raises(Stop) as stopped:
        run.to("patch")
    assert stopped.value.reason == "guard_changed" and not (run.fake / "asked").exists()


def test_a_refusal_at_the_call_itself_stops_the_run_too(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch)
    write(run.fake / "ends", "3")
    with pytest.raises(Stop) as stopped:
        run.to("patch")
    assert stopped.value.reason == "guard_changed"


def test_a_check_that_broke_judges_nothing(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch)
    write(run.fake / "ends", "1")
    said = run.to("patch")
    assert (said.status, said.reason, said.destination) == (FAILED, "native_check", "")


def test_a_plan_of_numbers_alone_goes_to_the_card_and_nobody_is_asked(tmp_path, monkeypatch):
    run = Run(tmp_path, monkeypatch)
    said = run.to("review")
    assert (said.status, said.facts) == (PASSED, {"code": False}) and not said.outputs
    assert json.loads(run.output("verify", "verdict", "decode-Q1").read_text()) == {"faults": []}


@pytest.mark.parametrize(
    ("name", "change", "fault"),
    [
        (MEASURED, {"kernel": {"sources": ["b"]}}, "is not the file the plan was sealed with"),
        (MEASURED, {"kernel": {"sources": ["c"]}}, "is not the tree's file"),
        (TRIED, {"kernel": {"sources": ["b"]}}, "has another kernel than"),
        (TRIED, {"compare": {"determinism": "none"}}, "has another compare than"),
    ],
)
def test_a_plan_that_holds_more_than_numbers_goes_nowhere(tmp_path, monkeypatch, name, change, fault):
    run = Run(tmp_path, monkeypatch)
    run.to("patch")
    plan = run.output("patch", "measure_plan", "decode-Q1")
    write(plan / "schemas" / name, SCHEMA | change)
    if "the plan was sealed with" not in fault:  # as if the plan had been sealed with the other file
        sealed = json.loads((plan / "plan.json").read_text())
        for entry in sealed["entries"]:
            entry["sha256"] = state.digest(plan / "schemas" / entry["schema"])
        write(plan / "plan.json", sealed)
    assert any(fault in found for found in measure.plan_faults(run.runner["tree"], plan))
    out = tmp_path / "records/verify/attempt-1"
    out.mkdir(parents=True)
    said = verify.Verify().run(run, out, ["decode-Q1"])["decode-Q1"]
    assert (said.status, said.reason, said.destination) == (JUDGED, "plan_not_of_numbers", "cannot_judge")


@pytest.mark.parametrize("ref", ["example/serving:latest", "example/serving@sha256:abc", 3])
def test_an_image_that_is_not_named_by_its_digest_is_said_to_be_missing(tmp_path, monkeypatch, ref):
    run = Run(tmp_path, monkeypatch, image_ref=ref)
    assert patch.check_faults(run.runner) == [
        '"image_ref" does not name an image by its digest, as name@sha256:…'
    ]

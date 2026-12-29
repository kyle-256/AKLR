"""What the card machine would refuse is found before a machine is asked for (discover.flow.gate), and a measurement plan
sealed by other check programs is sealed again rather than sent. No card, no AKLR."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover.flow import engine, gate, state  # noqa: E402
from discover.flow.interface import PASSED, Done, ItemStage, Outcome, Stage, Stop  # noqa: E402
from discover.flow.stages.analyse import Analyse  # noqa: E402
from discover.flow.stages.card import Card, faulted_in  # noqa: E402
from discover.flow.stages.compare import Compare  # noqa: E402
from discover.flow.stages.decide import Decide  # noqa: E402
from discover.flow.stages.patch import Patch  # noqa: E402
from discover.flow.stages.review import Review  # noqa: E402
from discover.flow.stages.sample import Sample  # noqa: E402
from discover.flow.stages.triage import Triage  # noqa: E402
from discover.flow.stages.verify import Verify  # noqa: E402
from discover.supplement import measure  # noqa: E402

NAME = "aklr/plugins/a_plugin/kernels/abc/h.json"
IMAGE = "registry/image@sha256:" + "a" * 64
AITER = "c" * 40
STACK = "d" * 40


def put(path, said):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(said if isinstance(said, str) else json.dumps(said))


def a_checkout(at):
    tree = at / "tree"
    put(tree / "stack.json", {"aiter": STACK})
    git = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    for words in (["init", "-q"], ["add", "stack.json"], ["commit", "-qm", "tree"]):
        subprocess.run([*git, *words], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    return tree, head.stdout.strip()


def a_plan(plan_dir, tree_head, **said):
    """A sealed plan of one frozen file, with ``said`` in place of what it records of its environment."""
    text = json.dumps({"workloads": []})
    put(plan_dir / "schemas" / NAME, text)
    check = {
        "baseline_check_sha256": measure.digest(measure.CHECK_FILE),
        "launches_sha256": measure.digest(measure.LAUNCHES_FILE),
    }
    environment = {"aiter": AITER, "tree": tree_head, "image": IMAGE} | said
    entry = {"schema": NAME, "sha256": hashlib.sha256(text.encode()).hexdigest()}
    put(plan_dir / "plan.json", {"entries": [entry], "check": check, "environment": environment})
    put(plan_dir / "server.json", {"server": {"env": {"A": "1"}}, "aiter": {"commit": AITER}})


class AJob:
    """The directory ⑧ would send: one candidate to be measured, resolved as ``workload`` says."""

    def __init__(self, at, monkeypatch, recipe_aiter="image", **environment):
        self.tree, head = a_checkout(at)
        self.job = at / "job"
        a_plan(self.job / "inputs/q/measure_plan", head, **environment)
        put(self.job / "inputs/sample/manifest.json", {"launch": {"profile": {"env": {"A": "1"}}}})
        put(self.job / "inputs/sample/plan.json", {"recipe_sha256": "r"})
        sample = {"manifest": "inputs/sample/manifest.json", "plan": "inputs/sample/plan.json"}
        said = {"candidates": {"q": {"measure_plan": "inputs/q/measure_plan"}}, "sample": sample}
        put(self.job / "job.json", said | {"workload": "w", "concurrency": 4, "image_ref": IMAGE})
        self.workload = {"recipe": {"aiter": recipe_aiter}, "recipe_sha256": "r"}
        monkeypatch.setattr(gate, "resolved", lambda *_: self.workload)

    def faults(self):
        return gate.faults(self.tree, self.job)


def test_a_job_the_machine_would_take_has_no_fault(tmp_path, monkeypatch):
    assert AJob(tmp_path, monkeypatch).faults() == []


def test_a_plan_another_version_of_the_check_sealed_is_found(tmp_path, monkeypatch):
    job = AJob(tmp_path, monkeypatch)
    changed = tmp_path / "baseline_check.py"
    changed.write_text(measure.CHECK_FILE.read_text() + "\n")
    monkeypatch.setattr(measure, "CHECK_FILE", changed)
    assert job.faults() == ["q: the Baseline check here is not the version the plan was sealed with"]


def test_a_frozen_file_that_changed_is_found(tmp_path, monkeypatch):
    job = AJob(tmp_path, monkeypatch)
    put(job.job / "inputs/q/measure_plan/schemas" / NAME, "{}")
    assert job.faults() == [f"q: {NAME} is not the file the plan was frozen with"]


@pytest.mark.parametrize("name", ["aiter", "tree", "image"])
def test_a_plan_sealed_for_another_environment_is_found(tmp_path, monkeypatch, name):
    [fault] = AJob(tmp_path, monkeypatch, **{name: "something else"}).faults()
    assert fault.startswith(f"q: {name}: ") and fault.endswith("something else in the plan")


def test_the_aiter_of_a_recipe_that_installs_the_stack_s_is_the_stack_s(tmp_path, monkeypatch):
    [fault] = AJob(tmp_path, monkeypatch, recipe_aiter="stack").faults()
    assert fault == f"q: aiter: {STACK} here, {AITER} in the plan"


def test_a_server_that_is_not_the_sample_s_is_found(tmp_path, monkeypatch):
    job = AJob(tmp_path, monkeypatch)
    put(job.job / "inputs/sample/manifest.json", {"launch": {"profile": {"env": {"A": "2"}}}})
    [fault] = job.faults()
    assert fault.startswith("q: ") and "another server" in fault


def test_another_workload_than_the_sampled_one_is_found(tmp_path, monkeypatch):
    job = AJob(tmp_path, monkeypatch)
    job.workload["recipe_sha256"] = "s"
    assert job.faults() == ["the workload here is not the one that was sampled: recipe_sha256"]


def test_what_cannot_be_checked_is_a_fault(tmp_path, monkeypatch):
    job = AJob(tmp_path, monkeypatch)
    (job.job / "inputs/q/measure_plan/server.json").unlink()
    [fault] = job.faults()
    assert "cannot be checked" in fault


@pytest.mark.parametrize("carded, fault", [(1, None), (0, "cards 0 questions"), (2, "cards 2 questions")])
def test_a_candidate_with_a_change_needs_one_card_question_of_its_patch(tmp_path, monkeypatch, carded, fault):
    job = AJob(tmp_path, monkeypatch)
    patch = "a patch\n"
    put(job.job / "inputs/p/patch.diff", patch)
    put(job.job / "inputs/p/chain.json", {})
    said = json.loads((job.job / "job.json").read_text())
    said["candidates"] = {"p": {"patch": "inputs/p/patch.diff", "chain": "inputs/p/chain.json"}}
    put(job.job / "job.json", said)
    digest = hashlib.sha256(patch.encode()).hexdigest()
    questions = {str(n): {"patch": digest} for n in range(carded)}
    planner = (
        "import sys\nfrom pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--out') + 1])\nout.mkdir()\n"
        f"(out / 'plan.json').write_text({json.dumps(json.dumps({'questions': questions}))})\n"
    )
    put(tmp_path / "card/plan.py", planner)
    monkeypatch.setattr(gate, "CARD", tmp_path / "card")
    found = job.faults()
    assert (found == []) if fault is None else (len(found) == 1 and fault in found[0])


def test_a_card_plan_that_is_refused_is_a_fault(tmp_path, monkeypatch):
    job = AJob(tmp_path, monkeypatch)
    put(job.job / "inputs/p/patch.diff", "a patch\n")
    said = json.loads((job.job / "job.json").read_text())
    said["candidates"] = {"p": {"patch": "inputs/p/patch.diff", "chain": "inputs/p/no_such_chain.json"}}
    put(job.job / "job.json", said)
    [found] = job.faults()
    assert found.startswith("p: no card plan: ")


def test_no_machine_is_asked_for_a_job_it_would_refuse(tmp_path, monkeypatch):
    def machine(*_):
        raise AssertionError("a machine was asked for")

    monkeypatch.setattr(gate, "faults", lambda tree, job: ["q: sealed by another version"])
    context = SimpleNamespace(rehearsal=False, runner={"programs": {"card": ["run"]}, "tree": "t"})
    context.machine = machine
    card = Card()
    monkeypatch.setattr(card, "_collect", lambda *_: tmp_path / "job")
    with pytest.raises(Stop) as stop:
        card.run(context, tmp_path, ["q"])
    assert stop.value.reason == "machine_would_refuse" and "another version" in stop.value.error


def test_a_kept_plan_of_another_version_of_the_check_no_longer_holds(tmp_path, monkeypatch):
    a_plan(tmp_path / "plan", "head")
    context = SimpleNamespace(rehearsal=False, output=lambda *_: tmp_path / "plan")
    entry = {"outputs": {"measure_plan": {}}}
    assert Patch().stale(context, "q", entry) == ""
    changed = tmp_path / "launches.py"
    changed.write_text(measure.LAUNCHES_FILE.read_text() + "\n")
    monkeypatch.setattr(measure, "LAUNCHES_FILE", changed)
    assert "not the version" in Patch().stale(context, "q", entry)
    assert Patch().stale(context, "q", {"outputs": {"patch": {}}}) == ""


def test_what_ended_an_earlier_measurement_is_read_from_the_earlier_attempts(tmp_path):
    def row(name, **more):
        return {"from": f"k/impls/x/from_{name}/a.json", "schema": f"k/impls/x/size_{name}/b.json"} | more

    for attempt, rows, planned in (
        (1, [row("a"), row("b")], [row("a"), row("b"), row("c"), row("d")]),  # the program ended at c
        (2, [row("d", crash="signal"), row("e")], [row("d"), row("e")]),
    ):
        put(tmp_path / f"attempt-{attempt}/machine/measured/q/results.json", rows)
        put(tmp_path / f"attempt-{attempt}/job/inputs/q/measure_plan/plan.json", {"entries": planned})
    # every entry has its row, and the program ended before the one it had begun was done
    put(tmp_path / "attempt-5/machine/measured/q/results.json", [row("e"), row("f", begun=True)])
    put(tmp_path / "attempt-5/job/inputs/q/measure_plan/plan.json", {"entries": [row("e"), row("f")]})
    put(tmp_path / "attempt-3/machine/measured/q/results.json", "not json")
    (tmp_path / "attempt-4/machine/measured/q").mkdir(parents=True)
    (tmp_path / "attempt-4/machine/measured/q/results.json").symlink_to(tmp_path / "nothing")
    assert faulted_in(tmp_path) == [
        ["k/impls/x/from_c/a.json", "size_c"],
        ["k/impls/x/from_d/a.json", "size_d"],
        ["k/impls/x/from_f/a.json", "size_f"],
    ]
    assert faulted_in(tmp_path / "nothing") == []


@pytest.mark.parametrize("free", [True, False])
def test_new_programs_do_again_what_costs_nothing_and_keep_the_rest(tmp_path, monkeypatch, free):
    put(tmp_path / "runner.json", {})
    limits = {"machine_starts": 1, "card_hours": 1, "candidates": 4, "rounds": 1}
    limits["model"] = dict.fromkeys(("requests", "input_tokens", "output_tokens", "weighted_input_tokens"), 9)
    config = {"goal": {}, "workload": "w", "concurrency": 4, "limits": limits, "again": False}
    fixed = {"config": "c", "runner": "r", "tree": "t"}
    out, kept = tmp_path / "run", Kept()
    kept.free = free
    for resume, programs in ((False, "one"), (True, "one"), (True, "two"), (True, "two")):
        monkeypatch.setattr(state, "programs_digest", lambda programs=programs: programs)
        context = engine.Context(
            state.Records(out), config, {"rehearsal": True}, tmp_path / "runner.json", "samples.json", fixed
        )
        later = Listed()
        later.name = later.label = "after"
        engine.run(
            [Listed(), kept, later],
            context,
            fixed,
            resume=resume,
            allow_new_programs=resume,
            until="patch",
        )
    assert kept.ran == [["a", "b"]] * (2 if free else 1)
    said = (out / "report.md").read_text()
    assert ("Done again without being asked for:" in said) is free
    assert (f"- patch patch of a, b: {engine.OUTGROWN}" in said) is free


class Listed(Stage):
    name, label = "discover", "discover"

    def run(self, context, out):
        put(out / "listed.json", {})
        return Done({"listed": "listed.json"}, items=["a", "b"])


class Kept(ItemStage):
    name, label = "patch", "patch"

    def __init__(self):
        self.ran, self.old = [], set()

    def stale(self, context, item, entry):
        return "sealed by other programs" if item in self.old else ""

    def run(self, context, out, items):
        self.ran.append(items)
        return {item: Outcome(PASSED) for item in items}


def test_a_resumed_run_does_again_only_what_no_longer_holds(tmp_path):
    put(tmp_path / "runner.json", {})
    limits = {"machine_starts": 1, "card_hours": 1, "candidates": 4, "rounds": 1}
    limits["model"] = dict.fromkeys(("requests", "input_tokens", "output_tokens", "weighted_input_tokens"), 9)
    config = {"goal": {}, "workload": "w", "concurrency": 4, "limits": limits, "again": False}
    fixed = {"config": "c", "runner": "r", "tree": "t"}
    out, kept = tmp_path / "run", Kept()
    for resume, old in ((False, set()), (True, set()), (True, {"b"})):
        kept.old = old
        context = engine.Context(
            state.Records(out), config, {"rehearsal": True}, tmp_path / "runner.json", "samples.json", fixed
        )
        later = Listed()
        later.name = later.label = "after"
        engine.run([Listed(), kept, later], context, fixed, resume=resume, until="patch")
    assert kept.ran == [["a", "b"], ["b"]]


def test_only_the_stages_that_cost_nothing_are_done_again_by_themselves():
    stages = (Card, Patch, Triage, Compare, Decide, Sample, Review, Verify, Analyse)
    costs = {stage.name: stage.free for stage in stages}
    assert costs == {
        "card": False,
        "patch": False,
        "triage": True,
        "compare": True,
        "decide": True,
        "sample": False,
        "review": False,
        "verify": False,
        "discover": False,
    }

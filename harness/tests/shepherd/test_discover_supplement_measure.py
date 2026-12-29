# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What may be suggested after a card: a kernel no less exact than the native one, that reads the finer dtype, at the
sizes and by the rules fixed beforehand. Kernels here are stand-ins on the CPU; where torch is not installed the tests
that compare them are skipped and the others run."""

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.supplement import compare, measure  # noqa: E402
from discover.supplement import crash as crashes  # noqa: E402

SEEDS = [0, 1, 2]


def draw(seed):
    import torch

    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(64, 32, generator=generator).bfloat16()
    # fp32 values that bf16 cannot hold, close enough to one another for the rounding to reorder them
    bias = 8 + torch.rand(32, generator=generator) * 0.1
    return {"x": x, "bias": bias}


def exact(inputs):
    return {"out": (inputs["x"].double() + inputs["bias"].double()).float()}


def native(inputs):
    return {"out": (inputs["x"].float() + inputs["bias"]).bfloat16().float()}


def reads_fp32(inputs):
    return {"out": inputs["x"].float() + inputs["bias"].float()}


def rounds_the_bias(inputs):
    return {"out": inputs["x"].float() + inputs["bias"].bfloat16().float()}


def judged(kernel, coarse=(("bias", "bfloat16"),)):
    return compare.compare(draw, exact, native, kernel, ["out"], SEEDS, coarse)


def test_a_kernel_no_less_exact_than_the_native_one_that_reads_fp32_passes():
    pytest.importorskip("torch")
    found = judged(reads_fp32)
    assert found["worse"] == []
    assert found["proofs"]["bias"]["passed"]
    sides = found["errors"]["max_abs"]
    assert sides["aklr"]["out"] < sides["native"]["out"]


def test_a_kernel_that_rounds_the_field_that_differs_is_no_pass():
    pytest.importorskip("torch")
    proof = judged(rounds_the_bias)["proofs"]["bias"]
    assert proof["inputs_beyond_it"] and not proof["outputs_changed"] and not proof["passed"]


def test_inputs_that_the_coarser_dtype_holds_prove_nothing():
    torch = pytest.importorskip("torch")

    def whole(seed):
        return draw(seed) | {"bias": torch.full((32,), 8.0)}

    found = compare.compare(whole, exact, native, reads_fp32, ["out"], SEEDS, [("bias", "bfloat16")])
    assert not found["proofs"]["bias"]["inputs_beyond_it"] and not found["proofs"]["bias"]["passed"]


def test_one_metric_above_the_native_one_is_worse_and_so_is_a_number_that_is_not_one():
    pytest.importorskip("torch")

    def one_element_off(inputs):
        out = reads_fp32(inputs)["out"]
        out[0, 0] += 100
        return {"out": out}

    def not_finite(inputs):
        out = reads_fp32(inputs)["out"]
        out[0, 0] = float("nan")
        return {"out": out}

    assert any(said.startswith("max_abs of out") for said in judged(one_element_off)["worse"])
    assert any(said.startswith("max_abs of out: inf") for said in judged(not_finite)["worse"])
    assert compare.worse({"max_abs": {"out": 1.0}}, {"max_abs": {}}) != []


def test_the_errors_of_every_seed_are_kept_for_both_kernels():
    pytest.importorskip("torch")
    found = judged(reads_fp32)
    assert [one["seed"] for one in found["by_seed"]] == SEEDS
    for one in found["by_seed"]:
        alone = compare.compare(draw, exact, native, reads_fp32, ["out"], [one["seed"]])
        assert one["errors"] == alone["errors"]
    for side in ("native", "aklr"):
        each = {
            metric: [one["errors"][metric][side]["out"] for one in found["by_seed"]]
            for metric in found["errors"]
        }
        # the pooled figures are those of all the seeds' elements together
        assert found["errors"]["max_abs"][side]["out"] == max(each["max_abs"])
        assert found["errors"]["mean_abs"][side]["out"] == pytest.approx(sum(each["mean_abs"]) / len(SEEDS))


def test_only_a_finer_floating_dtype_asks_for_the_proof():
    assert compare.finer("float32", "bfloat16")
    assert not compare.finer("bfloat16", "float32")
    assert not compare.finer("float8_e4m3fn", "float4_e2m1fn")
    differs = [
        "correction_bias: bfloat16 -> float32",
        "inter_dim: 512 -> 256",
        "w1: float8_e4m3fn -> float32",
    ]
    assert measure.coarser(differs) == [["correction_bias", "bfloat16"]]


def test_the_order_of_the_dtypes_is_that_of_torchs_precision():
    torch = pytest.importorskip("torch")
    for new in compare.BITS:
        for old in compare.BITS:
            eps = {name: torch.finfo(getattr(torch, name)).eps for name in (new, old)}
            assert compare.finer(new, old) == (eps[new] < eps[old]), (new, old)


IMAGE = "engine/image:1@sha256:" + "a" * 64
SCHEMA = "aklr/plugins/x/impls/triton/y/0123456789abcdef.json"
OTHER = "aklr/plugins/x/impls/triton/y/89abcdef01234567.json"


def listed(tmp_path, schemas=(SCHEMA,), one_point=False, ranks=(), keep=None):
    """A list of one kernel a schema file: each for a point of its own, or all of them for one point. ``ranks``: of the
    kernels of other sizes, their ranks, and how many of them are to be measured."""
    rows = []
    for index, schema in enumerate(schemas):
        held = tmp_path / "schemas" / schema
        held.parent.mkdir(parents=True, exist_ok=True)
        held.write_text(
            json.dumps({"workloads": [{"axes": {"n_tokens": 8}}, {"axes": {"n_tokens": 16}}]}) + "\n"
        )
        rows.append(
            {
                "contract": "x@1.0",
                "axes": {"width": 64 if one_point else 64 + index},
                "dtypes": {"bias": "float32"},
                "attrs": {},
                "layout": "row_major",
                "var_axes": ["n_tokens"],
                "rows": [{"n_tokens": 8, "scale": 2.5}, {"n_tokens": 16, "scale": 2.5}],
                "schema": schema,
                "differs": ["bias: bfloat16 -> float32"],
                "from": "aklr/plugins/x/impls/triton/z/fedcba9876543210.json",
                "native": {"ops": ["aiter::x"], "launches_without_an_operator": 0},
            }
            | ({"rank": ranks[index], "keep": keep} if ranks else {})
        )
    path = tmp_path / "measure.json"
    path.write_text(json.dumps({"try": rows, "measure": []}))
    return path, schemas[0]


def checkout(tmp_path):
    """A tree as ``seal`` wants it: a checkout with a stack.json and nothing changed since its commit."""
    tree = tmp_path / "tree"
    if not tree.exists():
        tree.mkdir()
        (tree / "stack.json").write_text(json.dumps({"aiter": "1" * 40}))
        git = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@localhost"]
        for words in (["init", "-q"], ["add", "stack.json"], ["commit", "-qm", "tree"]):
            subprocess.run([*git, *words], check=True)
    return tree


def seal(tmp_path, log):
    return measure.seal(tmp_path / "plan", log, checkout(tmp_path), IMAGE)


class Steps:
    """A card's three steps, answering as told; ``asked`` is what was run, in order."""

    def __init__(self, tmp_path, status="same", worse=(), proved=True, speedup=1.3, differing=(), here=None):
        self.tmp_path, self.asked, self.measured = tmp_path, [], []
        self.status, self.worse, self.proved, self.speedup = status, list(worse), proved, speedup
        self.differing, self.here = differing, here or {}

    def environment(self):
        return json.loads((self.tmp_path / "plan/plan.json").read_text()).get("environment", {}) | self.here

    def native(self, entry, axes):
        self.asked.append("native")
        status = "differs" if entry["schema"] in self.differing else self.status
        return {"status": status, "why": "told so"}

    def errors(self, entry, axes):
        self.asked.append("errors")
        self.measured.append(entry["schema"])
        errors = {"max_abs": {"native": {"out": 2.0}, "aklr": {"out": 1.0}}}
        return {"errors": errors, "worse": self.worse, "proofs": {"bias": {"passed": self.proved}}}

    def validate(self, entry, index):
        self.asked.append("validate")
        workloads = [
            {"axes": axes, "accuracy": "passed", "speedup": self.speedup, "microseconds": 10.0}
            for axes in entry["rows"]
        ]
        written = self.tmp_path / "measured.json"
        written.write_text(json.dumps({"workloads": workloads}))
        return {"exit_code": 0, "workloads": workloads}, written

    def card_fault(self):
        self.asked.append("card")
        return ""

    def process_fault(self):
        self.asked.append("process")
        return ""


def facts(tmp_path, schema, *statuses, sizes=(8, 16), also=(), refuses=()):
    """The card-less check's lines: one status for each size, and the same for each entry of ``also``. The kernels of
    the entries in ``refuses`` refuse the first size."""
    lines = ["IMPORTS {}"]
    for held in (schema, *also):
        for size, status in zip(sizes, statuses, strict=True):
            said = {"schema": held, "axes": {"n_tokens": size}, "said": {"status": status, "why": "told so"}}
            if held in refuses and size == sizes[0]:
                said["refuses"] = "AssertionError at kernel.py:1 (assert rows)"
            lines.append("FACTS " + json.dumps(said))
    log = tmp_path / "native.log"
    log.write_text("\n".join(lines) + "\n")
    return log


def sealed(tmp_path):
    path, schema = listed(tmp_path)
    measure.freeze(path, tmp_path, tmp_path / "plan")
    seal(tmp_path, facts(tmp_path, schema, "same", "same"))
    return schema


def judged_plan(tmp_path, **said):
    schema = sealed(tmp_path)
    steps = Steps(tmp_path, **said)
    out = tmp_path / "out"
    out.mkdir()
    [result] = measure.run(tmp_path / "plan", out, steps, 1.0)
    return result, steps.asked, out / "accepted" / schema


def test_what_passes_every_step_is_suggested_and_written_apart(tmp_path):
    result, asked, accepted = judged_plan(tmp_path)
    assert result["suggested"] and accepted.is_file()
    # what is to be copied into a tree is what the result names, and nothing else found under accepted/
    schema = accepted.relative_to(tmp_path / "out/accepted").as_posix()
    named = {"file": schema, "tree": schema, "sha256": measure.digest(accepted)}
    named["rows"] = [{"n_tokens": 8}, {"n_tokens": 16}]
    assert result["accepted"] == named
    assert json.loads((tmp_path / "out/results.json").read_text())[0]["accepted"] == named
    assert asked == ["native", "native", "errors", "errors", "validate"]
    plan = json.loads((tmp_path / "plan/plan.json").read_text())
    assert plan["seeds"] == measure.SEEDS and plan["rules"] == measure.RULES
    assert plan["entries"][0]["rows"] == [{"n_tokens": 8}, {"n_tokens": 16}]
    said = (tmp_path / "out/note.md").read_text()
    assert "can be suggested" in said and "1.3x" in said and "ms" not in said.split()


@pytest.mark.parametrize(
    "said, why",
    [
        ({"worse": ["max_abs of out: 3 over 2"]}, "less exact than native"),
        ({"proved": False}, "reads the finer dtype"),
        ({"speedup": 0.9}, "below 1.0x"),
    ],
)
def test_a_refused_entry_still_has_the_errors_and_speed_of_every_size(tmp_path, said, why):
    result, ran, accepted = judged_plan(tmp_path, **said)
    assert not result["suggested"] and why in result["why"]
    assert ran == ["native", "native", "errors", "errors", "validate"] and not accepted.exists()
    assert "accepted" not in result
    assert [one["axes"] for one in result["errors"]] == [{"n_tokens": 8}, {"n_tokens": 16}]
    assert [w["axes"] for w in result["speed"]["workloads"]] == [{"n_tokens": 8}, {"n_tokens": 16}]
    written = (tmp_path / "out/note.md").read_text()
    assert why in written and "us" in written


def test_why_an_entry_is_refused_stays_when_its_speed_cannot_be_taken(tmp_path):
    schema = sealed(tmp_path)

    class Broken(Steps):
        def validate(self, entry, index):
            raise RuntimeError("the validation died")

    out = tmp_path / "out"
    out.mkdir()
    [result] = measure.run(tmp_path / "plan", out, Broken(tmp_path, worse=["max_abs of out: 3 over 2"]), 1.0)
    assert not result["suggested"] and not (out / "accepted" / schema).exists()
    assert "less exact than native" in result["why"] and "the validation died" in result["why"]


def test_a_kernel_that_asserts_did_not_run_and_the_result_says_which_line(tmp_path):
    schema = sealed(tmp_path)

    def kernel(m):
        assert m in (64, 128, 256)

    class Bound(Steps):
        def errors(self, entry, axes):
            kernel(48)

    out = tmp_path / "out"
    out.mkdir()
    [result] = measure.run(tmp_path / "plan", out, Bound(tmp_path), 1.0)
    assert (result["failed"], result["suggested"]) == ("did_not_run", False)
    assert "AssertionError at test_discover_supplement_measure.py:" in result["why"]
    assert "(assert m in (64, 128, 256))" in result["why"]
    assert not (out / "accepted" / schema).exists()


class Timed(Steps):
    """Validation that gives the workloads it is told to."""

    def __init__(self, tmp_path, told, **said):
        super().__init__(tmp_path, **said)
        self.told = told

    def validate(self, entry, index):
        steps, written = super().validate(entry, index)
        workloads = [one | self.told for one in steps["workloads"]]
        return steps | {"workloads": [w for w in workloads if not w.get("absent")]}, written


@pytest.mark.parametrize(
    ("steps", "failed"),
    [
        ({}, ""),
        ({"worse": ["max_abs of out: 3 over 2"]}, "error"),
        ({"proved": False}, "error"),
        ({"speedup": 0.9}, "speed"),
        ({"worse": ["max_abs of out: 3 over 2"], "speedup": 0.9}, "error"),
        ({"told": {"accuracy": "failed"}}, "error"),
        ({"told": {"accuracy": None}}, "did_not_run"),
        ({"told": {"speedup": None}}, "did_not_run"),
        ({"told": {"absent": True}}, "did_not_run"),
    ],
)
def test_an_entry_says_which_way_it_did_not_pass(tmp_path, steps, failed):
    schema = sealed(tmp_path)
    told = steps.get("told")
    said = {k: v for k, v in steps.items() if k != "told"}
    out = tmp_path / "out"
    out.mkdir()
    card = Timed(tmp_path, told, **said) if told else Steps(tmp_path, **said)
    [result] = measure.run(tmp_path / "plan", out, card, 1.0)
    assert (result["failed"], result["suggested"]) == (failed, not failed)
    assert (out / "accepted" / schema).exists() is (not failed)


def test_only_the_rows_whose_errors_were_compared_change_in_the_accepted_file(tmp_path):
    rows = [{"axes": {"n_tokens": n}, "scalars": {"epsilon": 1e-05}} for n in (4, 8)]
    rows[0] |= {"accuracy": "passed", "speedup": 1.4, "microseconds": 2.0}
    frozen, written = tmp_path / "frozen.json", tmp_path / "written.json"
    frozen.write_text(json.dumps({"name": "k", "workloads": rows}))
    again = [w | {"accuracy": "failed", "speedup": 0.5, "microseconds": 9.0} for w in rows]
    written.write_text(json.dumps({"name": "other", "kernel": {}, "workloads": again[::-1]}))
    said = json.loads(measure.of_these_rows(frozen, written, [{"n_tokens": 8}]))
    assert said == {"name": "k", "workloads": [rows[0], again[1]]}


def test_an_entry_that_is_not_the_same_on_the_card_says_so_as_its_way(tmp_path):
    sealed(tmp_path)
    results = none_measured(tmp_path, Steps(tmp_path, status="differs"), "nothing is measured")
    assert [one["failed"] for one in results] == ["baseline"]


def rows_of(tmp_path):
    """results.json of ``tmp_path/out``, which has one row for every entry of the plan and in its order."""
    results = json.loads((tmp_path / "out/results.json").read_text())
    entries = json.loads((tmp_path / "plan/plan.json").read_text())["entries"]
    assert [one["schema"] for one in results] == [one["schema"] for one in entries]
    return results


def refused(tmp_path, steps, message):
    """``run`` stops before anything is measured, and every row says why."""
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SystemExit, match=message):
        measure.run(tmp_path / "plan", out, steps, 1.0)
    assert set(steps.asked) <= {"native"}
    results = rows_of(tmp_path)
    assert results and all(one["failed"] == "not_measured" and not one["suggested"] for one in results)
    assert all(re.search(message, one["why"]) for one in results)


def none_measured(tmp_path, steps, message):
    """``run`` asks the card about every entry, measures none, says why of each and fails."""
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SystemExit, match=message):
        measure.run(tmp_path / "plan", out, steps, 1.0)
    assert set(steps.asked) == {"native"} and not (out / "accepted").exists()
    results = json.loads((out / "results.json").read_text())
    assert results and not any(one["suggested"] for one in results)
    return results


@pytest.mark.parametrize("status", ["differs", "unchecked"])
def test_a_card_that_does_not_say_what_was_said_without_it_measures_nothing(tmp_path, status):
    sealed(tmp_path)
    [result] = none_measured(tmp_path, Steps(tmp_path, status=status), "nothing is measured")
    assert "not measured" in result["why"] and status in result["why"]
    assert json.loads((tmp_path / "out/native.json").read_text())[0]["said"]["status"] == status
    assert json.loads((tmp_path / "out/verdicts.json").read_text())[0]["measure"] is False


def test_a_check_that_raises_on_the_card_measures_nothing(tmp_path):
    sealed(tmp_path)

    class Raising(Steps):
        def native(self, entry, axes):
            raise RuntimeError("no such symbol")

    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SystemExit, match="no such symbol"):
        measure.run(tmp_path / "plan", out, Raising(tmp_path), 1.0)
    assert json.loads((out / "verdicts.json").read_text())[0]["measure"] is False


def two_entries(tmp_path, name, **said):
    """``run`` of a plan of two entries under ``tmp_path/name``: (its results by schema, the steps, its out)."""
    at = tmp_path / name
    at.mkdir()
    path, _ = listed(at, (SCHEMA, OTHER))
    measure.freeze(path, at, at / "plan")
    seal(at, facts(at, SCHEMA, "same", "same", also=(OTHER,)))

    class Watched(Steps):
        def errors(self, entry, axes):
            # what is measured has been said of every entry before the first is measured
            said = json.loads((at / "out/verdicts.json").read_text())
            assert [one["schema"] for one in said] == [SCHEMA, OTHER]
            return super().errors(entry, axes)

    steps = Watched(at, **said)
    (at / "out").mkdir()
    results = measure.run(at / "plan", at / "out", steps, 1.0)
    return {one["schema"]: one for one in results}, steps, at / "out"


@pytest.mark.parametrize("differing, other", [(SCHEMA, OTHER), (OTHER, SCHEMA)])
def test_an_entry_that_differs_on_the_card_is_not_measured_and_the_other_is_as_without_it(
    tmp_path, differing, other
):
    alone, _, _ = two_entries(tmp_path, "all_same")
    results, steps, out = two_entries(tmp_path, "one_differs", differing=(differing,))
    assert set(steps.measured) == {other}
    assert results[other] == alone[other] and results[other]["suggested"]
    assert (out / "accepted" / other).is_file() and not (out / "accepted" / differing).exists()
    assert not results[differing]["suggested"] and "differs" in results[differing]["why"]
    assert results[differing]["why"] in (out / "note.md").read_text()
    said = {one["schema"]: one["measure"] for one in json.loads((out / "verdicts.json").read_text())}
    assert said == {differing: False, other: True}


@pytest.mark.parametrize("late", [0, 1])
def test_a_kernel_that_ended_a_measurement_before_is_measured_after_every_other(tmp_path, late):
    # the same source kernel at two sizes: two kernels as two attempts can tell them apart
    schemas = (SCHEMA, "aklr/plugins/x/impls/triton/w/89abcdef01234567.json")
    path, _ = listed(tmp_path, schemas)
    measure.freeze(path, tmp_path, tmp_path / "plan")
    seal(tmp_path, facts(tmp_path, SCHEMA, "same", "same", also=schemas[1:]))
    entries = json.loads((tmp_path / "plan/plan.json").read_text())["entries"]
    (tmp_path / "plan" / measure.FAULTED).write_text(json.dumps([measure.kernel_at(entries[late])]))
    steps, out = Steps(tmp_path), tmp_path / "out"
    out.mkdir()
    results = measure.run(tmp_path / "plan", out, steps, 1.0)
    assert list(dict.fromkeys(steps.measured)) == [entries[1 - late]["schema"], entries[late]["schema"]]
    assert [one["schema"] for one in results] == [
        one["schema"] for one in entries
    ]  # rows stay as the plan has them


@pytest.mark.parametrize("name", ["aiter", "tree", "image"])
def test_nothing_is_measured_where_the_card_runs_something_else_than_was_sealed(tmp_path, name):
    sealed(tmp_path)
    steps = Steps(tmp_path, here={name: "something else"})
    refused(tmp_path, steps, f"nothing is measured\n{name}: something else here")
    assert not steps.asked and not (tmp_path / "out/verdicts.json").exists()


def test_a_plan_records_what_the_card_has_to_run(tmp_path):
    sealed(tmp_path)
    plan = json.loads((tmp_path / "plan/plan.json").read_text())
    commit = measure.git(tmp_path / "tree", "rev-parse", "HEAD")
    assert plan["environment"] == {"aiter": "1" * 40, "tree": commit, "image": IMAGE}


def test_the_card_says_the_installed_aiter_and_the_commit_of_the_tree(tmp_path, monkeypatch):
    tree = checkout(tmp_path)
    installed = SimpleNamespace(read_text=lambda name: json.dumps({"vcs_info": {"commit_id": "3" * 40}}))
    monkeypatch.setattr(measure, "distribution", lambda name: installed)
    card = SimpleNamespace(source=tree, image=IMAGE)
    commit = measure.git(tree, "rev-parse", "HEAD")
    assert measure.Card.environment(card) == {"aiter": "3" * 40, "tree": commit, "image": IMAGE}
    installed.read_text = lambda name: None  # installed from no repository: it says no commit
    assert measure.Card.environment(card)["aiter"].startswith("unreadable")


@pytest.mark.parametrize(
    "change, image, why", [(False, "engine/image:1", "by its digest"), (True, IMAGE, "changes")]
)
def test_a_tag_or_a_changed_tree_is_not_sealed(tmp_path, change, image, why):
    path, schema = listed(tmp_path)
    measure.freeze(path, tmp_path, tmp_path / "plan")
    tree = checkout(tmp_path)
    if change:
        (tree / "stack.json").write_text(json.dumps({"aiter": "2" * 40}))
    with pytest.raises(SystemExit, match=why):
        measure.seal(tmp_path / "plan", facts(tmp_path, schema, "same", "same"), tree, image)


def test_a_plan_without_the_card_less_check_is_not_run(tmp_path):
    path, _ = listed(tmp_path)
    measure.freeze(path, tmp_path, tmp_path / "plan")
    refused(tmp_path, Steps(tmp_path), "not sealed")


def test_another_version_of_the_check_is_not_run(tmp_path, monkeypatch):
    sealed(tmp_path)
    changed = tmp_path / "baseline_check.py"
    changed.write_text(measure.CHECK_FILE.read_text() + "\n")
    monkeypatch.setattr(measure, "CHECK_FILE", changed)
    refused(tmp_path, Steps(tmp_path), "not the version the plan was sealed with")


@pytest.mark.parametrize("statuses", [("same", "differs"), ("unchecked", "same")])
def test_an_entry_not_found_the_same_at_every_size_is_not_sealed(tmp_path, statuses):
    path, schema = listed(tmp_path)
    measure.freeze(path, tmp_path, tmp_path / "plan")
    with pytest.raises(SystemExit, match="no card is needed"):
        seal(tmp_path, facts(tmp_path, schema, *statuses))


def test_a_size_the_check_was_not_asked_about_is_not_sealed(tmp_path):
    path, schema = listed(tmp_path)
    measure.freeze(path, tmp_path, tmp_path / "plan")
    with pytest.raises(SystemExit, match="no card is needed"):
        seal(tmp_path, facts(tmp_path, schema, "same", sizes=(8,)))


def test_a_plan_is_sealed_once_and_its_number_is_its_digest(tmp_path):
    path, schema = listed(tmp_path)
    measure.freeze(path, tmp_path, tmp_path / "plan")
    log = facts(tmp_path, schema, "same", "same")
    assert seal(tmp_path, log) == measure.digest(tmp_path / "plan/plan.json")
    plan = json.loads((tmp_path / "plan/plan.json").read_text())
    assert plan["check"]["baseline_check_sha256"] == measure.digest(measure.CHECK_FILE)
    with pytest.raises(SystemExit, match="sealed already"):
        seal(tmp_path, log)


def test_a_schema_file_changed_after_the_freeze_is_not_judged(tmp_path):
    schema = sealed(tmp_path)
    (tmp_path / "plan/schemas" / schema).write_text('{"changed": true}\n')
    with pytest.raises(SystemExit, match="not the file the plan was frozen with"):
        measure.run(tmp_path / "plan", tmp_path, Steps(tmp_path), 1.0)


LAUNCHES = [{"name": "quant", "grid": [4, 1, 1], "block": [64, 1, 1]}]


class Racing(Steps):
    """Validation whose speedup is what it is told for the entry and the size."""

    def __init__(self, tmp_path, speedups, **said):
        super().__init__(tmp_path, **said)
        self.speedups = speedups

    def validate(self, entry, index):
        said, written = super().validate(entry, index)
        workloads = [
            one | {"speedup": self.speedups[entry["schema"]][one["axes"]["n_tokens"]]}
            for one in said["workloads"]
        ]
        # a file of its own for each entry, as the card's validation leaves them
        written = written.with_name(f"measured-{index}.json")
        written.write_text(json.dumps({"workloads": workloads}))
        return said | {"workloads": workloads}, written


def raced(tmp_path, speedups):
    """``run`` of two kernels of one point: (results by schema, its out)."""
    path, _ = listed(tmp_path, (SCHEMA, OTHER), one_point=True)
    measure.freeze(path, tmp_path, tmp_path / "plan")
    seal(tmp_path, facts(tmp_path, SCHEMA, "same", "same", also=(OTHER,)))
    out = tmp_path / "out"
    out.mkdir()
    results = measure.run(tmp_path / "plan", out, Racing(tmp_path, speedups), 1.0)
    assert json.loads((out / "results.json").read_text()) == results
    return {one["schema"]: one for one in results}, out


def test_of_the_kernels_of_one_point_only_the_fastest_is_suggested(tmp_path):
    # the slower one is judged first: the file it was given is taken back when the faster one is judged
    results, out = raced(tmp_path, {SCHEMA: {8: 1.2, 16: 1.3}, OTHER: {8: 1.5, 16: 1.6}})
    lost, won = results[SCHEMA], results[OTHER]
    assert (lost["suggested"], lost["failed"], "accepted" in lost) == (False, "outrun", False)
    assert OTHER in lost["why"] and "1.5x against 1.2x" in lost["why"]
    # what was measured of the kernel that lost stays in its result
    assert [w["speedup"] for w in lost["speed"]["workloads"]] == [1.2, 1.3]
    assert (won["suggested"], won["failed"], won["why"]) == (True, "", "")
    assert won["accepted"]["rows"] == [{"n_tokens": 8}, {"n_tokens": 16}]
    assert sorted(f.relative_to(out / "accepted").as_posix() for f in (out / "accepted").rglob("*.json")) == [
        OTHER
    ]


def test_kernels_that_win_a_size_each_are_suggested_for_that_size_alone(tmp_path):
    results, out = raced(tmp_path, {SCHEMA: {8: 1.9, 16: 1.1}, OTHER: {8: 1.2, 16: 1.6}})
    for schema, size, speedup in ((SCHEMA, 8, 1.9), (OTHER, 16, 1.6)):
        said = results[schema]
        assert said["suggested"] and said["accepted"]["rows"] == [{"n_tokens": size}]
        assert said["why"] and said["why"] in (out / "note.md").read_text()
        workloads = json.loads((out / "accepted" / schema).read_text())["workloads"]
        assert [w.get("speedup") for w in workloads] == [
            speedup if w["axes"]["n_tokens"] == size else None for w in workloads
        ]
        assert said["accepted"]["sha256"] == measure.digest(out / "accepted" / schema)


def test_the_same_sizes_of_two_points_are_no_competition(tmp_path):
    path, _ = listed(tmp_path, (SCHEMA, OTHER))
    measure.freeze(path, tmp_path, tmp_path / "plan")
    seal(tmp_path, facts(tmp_path, SCHEMA, "same", "same", also=(OTHER,)))
    (tmp_path / "out").mkdir()
    speedups = {SCHEMA: {8: 1.2, 16: 1.2}, OTHER: {8: 1.5, 16: 1.5}}
    results = measure.run(tmp_path / "plan", tmp_path / "out", Racing(tmp_path, speedups), 1.0)
    assert [one["suggested"] for one in results] == [True, True]


def site(tmp_path, name, size=8, contract="x@1.0"):
    path = tmp_path / name
    path.write_text(json.dumps({"contract": contract, "axes": {"n_tokens": size}, "launches": LAUNCHES}))
    return str(path)


def frozen_with(tmp_path, *files):
    path, schema = listed(tmp_path)
    measure.main(
        ["freeze", "--list", str(path), "--tree", str(tmp_path), "--out", str(tmp_path / "plan")]
        + [word for file in files for word in ("--launches", file)]
    )
    return schema


def test_the_launches_of_a_call_site_are_frozen_with_its_sizes(tmp_path):
    frozen_with(tmp_path, site(tmp_path, "eight.json"), site(tmp_path, "sixteen.json", 16))
    [entry] = json.loads((tmp_path / "plan/plan.json").read_text())["entries"]
    assert [one["axes"] for one in entry["sites"]] == [{"n_tokens": 8}, {"n_tokens": 16}]
    assert measure.site_of(entry, {"n_tokens": 8}) == LAUNCHES
    assert measure.site_of(entry, {"n_tokens": 32}) is None


@pytest.mark.parametrize(
    "files, why",
    [
        ([("a.json", 32, "x@1.0")], "no listed entry"),
        ([("a.json", 8, "y@1.0")], "no listed entry"),
        ([("a.json", 8, "x@1.0"), ("b.json", 8, "x@1.0")], "has launches"),
    ],
)
def test_launches_that_no_entry_takes_or_two_of_one_size_stop_the_freeze(tmp_path, files, why):
    with pytest.raises(SystemExit, match=why):
        frozen_with(tmp_path, *(site(tmp_path, *one) for one in files))


@pytest.mark.parametrize("statuses", [("unchecked", "unchecked"), ("unchecked", "same")])
def test_what_the_check_cannot_say_is_sealed_where_the_launches_are_given(tmp_path, statuses):
    schema = frozen_with(tmp_path, site(tmp_path, "a.json"), site(tmp_path, "b.json", 16))
    seal(tmp_path, facts(tmp_path, schema, *statuses))
    plan = json.loads((tmp_path / "plan/plan.json").read_text())
    assert plan["left_out"] == [] and plan["check"]["launches_sha256"] == measure.digest(
        measure.LAUNCHES_FILE
    )


@pytest.mark.parametrize(
    "statuses, sizes",
    [(("unchecked", "unchecked"), (8,)), (("differs", "unchecked"), (8, 16))],
)
def test_launches_at_one_size_only_or_a_check_that_differs_seal_nothing(tmp_path, statuses, sizes):
    schema = frozen_with(tmp_path, *(site(tmp_path, f"{n}.json", n) for n in sizes))
    with pytest.raises(SystemExit, match="no card is needed"):
        seal(tmp_path, facts(tmp_path, schema, *statuses))


def test_an_entry_the_card_finds_the_same_by_its_kernels_is_measured(tmp_path):
    result, asked, accepted = judged_plan(tmp_path, status="same_by_kernels")
    assert result["suggested"] and accepted.is_file() and "errors" in asked


def test_another_version_of_the_launch_match_is_not_run(tmp_path, monkeypatch):
    sealed(tmp_path)
    changed = tmp_path / "launches.py"
    changed.write_text(measure.LAUNCHES_FILE.read_text() + "\n")
    monkeypatch.setattr(measure, "LAUNCHES_FILE", changed)
    refused(tmp_path, Steps(tmp_path), "not the version the plan was sealed with")


THIRD = "aklr/plugins/x/impls/triton/y/1111222233334444.json"


@pytest.mark.parametrize(
    ("refusing", "measured"),
    [((), (SCHEMA, OTHER)), ((SCHEMA,), (OTHER, THIRD)), ((SCHEMA, OTHER), (THIRD,))],
)
def test_a_kernel_that_is_not_taken_leaves_its_place_to_the_next_ranked(tmp_path, refusing, measured):
    # listed out of the order they are ranked in: the rank decides, not the place in the list
    path, _ = listed(tmp_path, (THIRD, SCHEMA, OTHER), one_point=True, ranks=(2, 0, 1), keep=2)
    measure.freeze(path, tmp_path, tmp_path / "plan")
    seal(tmp_path, facts(tmp_path, SCHEMA, "same", "same", also=(OTHER, THIRD), refuses=refusing))
    plan = json.loads((tmp_path / "plan/plan.json").read_text())
    assert sorted(one["schema"] for one in plan["entries"]) == sorted(measured)
    left = {one["schema"]: one["why"] for one in plan["left_out"]}
    assert sorted(left) == sorted({SCHEMA, OTHER, THIRD} - set(measured))
    for schema, why in left.items():
        said = "its kernel refuses {'n_tokens': 8}" if schema in refusing else "not needed: 2 kernels"
        assert why[0].startswith(said), why


CRASH = {
    "ended": "was killed by SIGABRT (exit 134)",
    "card": ["Memory Fault Error [GPU index: 0, kernel: _gemm_xcd_kernel]"],
    "kernels": ["_gemm_xcd_kernel"],
}
FOURTH = "aklr/plugins/x/impls/triton/y/4444555566667777.json"


class Faulting(Steps):
    """A card on which the kernels of ``faults`` crash their process, and which then says ``broken`` of itself in a new
    process and ``spent`` in the measuring one."""

    def __init__(self, tmp_path, faults, broken="", crash=CRASH, spent="", **said):
        super().__init__(tmp_path, **said)
        self.faults, self.broken, self.crash, self.spent = faults, broken, crash, spent

    def errors(self, entry, axes):
        if entry["schema"] in self.faults:
            self.measured.append(entry["schema"])
            raise crashes.CandidateFailed(crashes.told(CRASH), self.crash)
        return super().errors(entry, axes)

    def card_fault(self):
        super().card_fault()
        return self.broken

    def process_fault(self):
        super().process_fault()
        return self.spent


def of_kernels(tmp_path, *sources):
    """A sealed plan of one entry a source kernel given, and an empty ``out``."""
    schemas = (SCHEMA, OTHER, THIRD, FOURTH)[: len(sources)]
    path, _ = listed(tmp_path, schemas)
    measure.freeze(path, tmp_path, tmp_path / "plan")
    seal(tmp_path, facts(tmp_path, SCHEMA, "same", "same", also=schemas[1:]))
    at = tmp_path / "plan/plan.json"
    plan = json.loads(at.read_text())
    for entry, source in zip(plan["entries"], sources, strict=True):
        entry["from"] = f"taken/{source}.json"
    at.write_text(json.dumps(plan))
    (tmp_path / "out").mkdir()


def test_a_kernel_that_crashes_costs_its_own_entry_and_its_other_sizes_go_last(tmp_path):
    of_kernels(tmp_path, "a", "a", "b", "b")
    steps = Faulting(tmp_path, {SCHEMA})
    measure.run(tmp_path / "plan", tmp_path / "out", steps, 1.0)
    assert list(dict.fromkeys(steps.measured)) == [SCHEMA, THIRD, FOURTH, OTHER]
    first, same, third, fourth = rows_of(tmp_path)
    assert (first["failed"], first["suggested"], first["crash"]) == ("did_not_run", False, CRASH)
    assert "SIGABRT (exit 134)" in first["why"] and "_gemm_xcd_kernel" in first["why"]
    assert all(one["suggested"] for one in (same, third, fourth))
    assert first["source_crashed"] == same["source_crashed"] == [SCHEMA]
    assert "source_crashed" not in third and "source_crashed" not in fourth
    assert steps.asked.count("card") == 1
    assert first["card_sound"] is True and not any("card_sound" in one for one in (same, third, fourth))
    said = (tmp_path / "out/note.md").read_text()
    assert "## Kernels that crashed their process on the card" in said and "taken/a.json" in said


def test_after_a_crash_what_ended_a_measurement_before_is_still_the_last(tmp_path):
    of_kernels(tmp_path, "a", "a", "b", "c")
    entries = json.loads((tmp_path / "plan/plan.json").read_text())["entries"]
    (tmp_path / "plan" / measure.FAULTED).write_text(json.dumps([measure.kernel_at(entries[2])]))
    steps = Faulting(tmp_path, {SCHEMA})
    measure.run(tmp_path / "plan", tmp_path / "out", steps, 1.0)
    # the other size of the kernel that has just crashed goes after what never did, and before what did before
    assert list(dict.fromkeys(steps.measured)) == [SCHEMA, FOURTH, OTHER, THIRD]


def test_a_kernel_that_only_raises_is_no_crash(tmp_path):
    of_kernels(tmp_path, "a", "a")
    steps = Faulting(tmp_path, {SCHEMA}, crash=None)
    measure.run(tmp_path / "plan", tmp_path / "out", steps, 1.0)
    first, second = rows_of(tmp_path)
    assert first["failed"] == "did_not_run" and second["suggested"]
    assert "crash" not in first and "source_crashed" not in second and "card" not in steps.asked
    assert "card_sound" not in first


def test_a_crash_in_validation_did_not_run_whatever_the_errors_said(tmp_path):
    of_kernels(tmp_path, "a")

    class Dies(Steps):
        def validate(self, entry, index):
            raise crashes.CandidateFailed(crashes.told(CRASH), CRASH)

    measure.run(tmp_path / "plan", tmp_path / "out", Dies(tmp_path, worse=["max_abs of out: 3 over 2"]), 1.0)
    [result] = rows_of(tmp_path)
    assert result["failed"] == "did_not_run" and result["card_sound"] is True
    assert "less exact than native" in result["why"] and "SIGABRT" in result["why"]


def test_a_card_that_fails_the_check_after_a_crash_measures_no_more(tmp_path):
    of_kernels(tmp_path, "a", "b", "c")
    steps = Faulting(tmp_path, {SCHEMA}, broken="in a new process, which ended with exit 1: device lost")
    with pytest.raises(SystemExit, match="did not pass a small check after a crash"):
        measure.run(tmp_path / "plan", tmp_path / "out", steps, 1.0)
    assert steps.measured == [SCHEMA] and not (tmp_path / "out/accepted").exists()
    first, *rest = rows_of(tmp_path)
    assert first["failed"] == "did_not_run" and first["card_sound"] is False
    for one in rest:
        assert one["failed"] == "not_measured" and "device lost" in one["why"] and SCHEMA in one["why"]
        assert one["why"].startswith("not measured: the card is broken: ")


def test_what_was_measured_before_the_card_broke_says_so(tmp_path):
    of_kernels(tmp_path, "a", "b", "c")
    steps = Faulting(tmp_path, {OTHER}, broken="in a new process, which exited 1")
    with pytest.raises(SystemExit, match="did not pass a small check after a crash"):
        measure.run(tmp_path / "plan", tmp_path / "out", steps, 1.0)
    first, second, third = rows_of(tmp_path)
    assert first["suggested"] and first["card_broke_later"] == "in a new process, which exited 1"
    assert second["card_sound"] is False and third["failed"] == "not_measured"
    assert "card_broke_later" not in third


def test_a_program_cut_off_before_its_checks_are_done_has_every_row(tmp_path):
    of_kernels(tmp_path, "a", "b")

    class Cut(Steps):
        def native(self, entry, axes):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        measure.run(tmp_path / "plan", tmp_path / "out", Cut(tmp_path), 1.0)
    assert [one["failed"] for one in rows_of(tmp_path)] == ["not_measured", "not_measured"]


def test_a_program_that_is_cut_off_has_a_row_for_what_it_did_not_come_to(tmp_path):
    of_kernels(tmp_path, "a", "b", "c")

    class Cut(Steps):
        def errors(self, entry, axes):
            if entry["schema"] == OTHER:
                raise KeyboardInterrupt
            return super().errors(entry, axes)

    with pytest.raises(KeyboardInterrupt):
        measure.run(tmp_path / "plan", tmp_path / "out", Cut(tmp_path), 1.0)
    first, second, third = rows_of(tmp_path)
    assert first["suggested"] and (tmp_path / "out/accepted" / SCHEMA).is_file()
    assert "begun" not in first and "begun" not in third
    # the one it ended at is named, so the next attempt leaves it to the last
    assert second["failed"] == "not_measured" and measure.ENDED_HERE in second["why"] and second["begun"]
    assert third["failed"] == "not_measured" and "did not come to this entry" in third["why"]


def validating(tmp_path, program):
    """A Card's validation, of which ``program`` stands in for AKLR's."""
    (tmp_path / "tree").mkdir()
    (tmp_path / "stand_in.py").write_text("import os, signal, sys, time\n" + program)
    card = object.__new__(measure.Card)
    card.out, card.root, card.device = tmp_path, tmp_path / "tree", 0
    card.through = (sys.executable, "-B", str(tmp_path / "stand_in.py"))
    return lambda: card.validate({"schema": "x.json"}, 0)


FAULT = ":0:rocdevice.cpp :3905: Memory Fault Error [host: h, GPU index: 0, kernel: _gemm_xcd_kernel]"


@pytest.mark.parametrize(
    "program, ended",
    [
        (f"print({FAULT!r}, flush=True)\nos.kill(os.getpid(), signal.SIGABRT)\n", "SIGABRT (exit 134)"),
        (f"print({FAULT!r}, flush=True)\nsys.exit(1)\n", "ended with exit 1"),
        ("os.kill(os.getpid(), signal.SIGSEGV)\n", "SIGSEGV (exit 139)"),
    ],
)
def test_a_validation_that_crashes_says_how_and_what_the_card_said(tmp_path, program, ended):
    with pytest.raises(crashes.CandidateFailed) as stopped:
        validating(tmp_path, program)()
    assert ended in str(stopped.value) and ended in stopped.value.crash["ended"]
    if "print" in program:
        assert stopped.value.crash["kernels"] == ["_gemm_xcd_kernel"] and "Memory Fault" in str(stopped.value)


def test_a_validation_that_does_not_end_is_ended(tmp_path, monkeypatch):
    monkeypatch.setattr(measure, "VALIDATE_SECONDS", 1)
    with pytest.raises(crashes.CandidateFailed, match="did not end in time"):
        validating(tmp_path, "time.sleep(60)\n")()


def test_a_validation_that_writes_no_report_says_what_it_said(tmp_path):
    found, written = validating(tmp_path, "print('no such validator')\nsys.exit(2)\n")()
    assert written is None and found == {"exit_code": 2, "workloads": [], "said": "no such validator"}


def test_the_card_is_checked_here_and_in_a_new_process(tmp_path, monkeypatch):
    card = object.__new__(measure.Card)
    card.out, card.device, card.checks = tmp_path, 0, 0
    monkeypatch.setattr(measure.crashes, "multiplies", lambda device: None)

    def new_process(command, log, seconds, **options):
        Path(log).write_text("no device\n")
        return -6

    monkeypatch.setattr(measure.crashes, "run", new_process)
    assert card.card_fault() == "in a new process, which was killed by SIGABRT (exit 134): no device"
    assert card.process_fault() == ""

    def broken(device):
        raise RuntimeError("device lost")

    monkeypatch.setattr(measure.crashes, "multiplies", broken)
    assert card.process_fault() == "RuntimeError: device lost"
    # what this process can no longer do is not said against the card: that is the new process's to say
    monkeypatch.setattr(measure.crashes, "run", lambda command, log, seconds, **options: 0)
    assert card.card_fault() == ""


# as the measuring process said it on a real card whose next process measured the same errors as before
SPENT = "RuntimeError: the product of two matrices on cuda:0 differs from the host's"


def test_a_process_that_can_no_longer_use_a_sound_card_does_not_say_the_card_broke(tmp_path):
    of_kernels(tmp_path, "a", "b", "c")
    steps = Faulting(tmp_path, {SCHEMA}, spent=SPENT)
    measure.run(tmp_path / "plan", tmp_path / "out", steps, 1.0)  # no SystemExit: the card is sound
    first, *rest = rows_of(tmp_path)
    assert (first["failed"], first["card_sound"]) == ("did_not_run", True)
    for one in rest:
        assert one["failed"] == "not_measured" and "card_broke_later" not in one
        assert "measuring process cannot be used" in one["why"] and SPENT in one["why"]
    assert steps.measured == [SCHEMA]


def test_a_process_that_ends_at_the_check_of_itself_has_said_why_the_rest_were_not_measured(tmp_path):
    of_kernels(tmp_path, "a", "b")

    class Ends(Faulting):
        def process_fault(self):
            raise SystemExit("aborted")  # as far as the records on disk can tell the two apart

    with pytest.raises(SystemExit, match="aborted"):
        measure.run(tmp_path / "plan", tmp_path / "out", Ends(tmp_path, {SCHEMA}), 1.0)
    first, second = rows_of(tmp_path)
    assert first["card_sound"] is True
    assert second["failed"] == "not_measured" and "at the check of itself" in second["why"]


def test_the_small_check_of_a_card_runs_as_a_program(tmp_path):
    pytest.importorskip("torch")
    assert crashes.run([sys.executable, "-B", crashes.__file__, "cpu"], tmp_path / "log", 300) == 0


@pytest.mark.parametrize(
    "code, said",
    [
        (None, "did not end in time"),
        (-6, "was killed by SIGABRT (exit 134)"),
        (134, "was killed by SIGABRT (exit 134)"),  # what a shell around it says of the same end
        (139, "was killed by SIGSEGV (exit 139)"),
        (130, "ended with exit 130"),
        (1, "ended with exit 1"),
    ],
)
def test_how_a_process_ended_is_said(code, said):
    assert crashes.ended(code) == said


def test_a_card_that_gives_a_wrong_product_fails_the_small_check(monkeypatch):
    torch = pytest.importorskip("torch")
    crashes.multiplies("cpu")
    monkeypatch.setattr(torch.Tensor, "cpu", lambda self: self + 1)  # what comes back from the card
    with pytest.raises(RuntimeError, match="differs from the host"):
        crashes.multiplies("cpu")


def test_every_row_is_there_when_the_card_cannot_even_be_set_up(tmp_path, monkeypatch):
    of_kernels(tmp_path, "a", "b")
    (tmp_path / "out").rmdir()

    def cannot(*given):
        raise OSError("no space left")

    monkeypatch.setattr(measure, "Card", cannot)
    words = ["run", "--plan", str(tmp_path / "plan"), "--tree", str(tmp_path), "--image", "i@sha256:0"]
    with pytest.raises(OSError, match="no space left"):
        measure.main([*words, "--out", str(tmp_path / "out")])
    assert [one["failed"] for one in rows_of(tmp_path)] == ["not_measured", "not_measured"]


def test_a_long_error_keeps_what_it_says_at_its_end(tmp_path):
    of_kernels(tmp_path, "a")

    class Refusing(Steps):
        def errors(self, entry, axes):
            raise RuntimeError("at 2:4:" + " source line" * 200 + " M is not a multiple of 192")

    measure.run(tmp_path / "plan", tmp_path / "out", Refusing(tmp_path), 1.0)
    [result] = rows_of(tmp_path)
    assert "at 2:4:" in result["why"] and result["why"].endswith("M is not a multiple of 192")
    assert " [...] " in result["why"] and len(result["why"]) < 900

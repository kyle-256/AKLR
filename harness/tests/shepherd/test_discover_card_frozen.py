"""A schema file measured on the card stands on the review of the frozen file it was measured from, where it is that
file in everything but the numbers measured."""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover.card import plan  # noqa: E402

NAME = "aklr/plugins/x/impls/triton/k/0123456789abcdef.json"
ROWS = [{"axes": {"n": 4}, "scalars": {"epsilon": 1e-05}}, {"axes": {"n": 8}, "scalars": {"epsilon": 1e-05}}]
FROZEN = {"contract_id": "x@1.0", "kernel": {"sources": [{"content": "a"}]}, "workloads": ROWS}
NUMBERS = {"accuracy": "passed", "speedup": 1.3, "microseconds": 2.0}


def measured(change=None):
    said = copy.deepcopy(FROZEN)
    said["workloads"][1] |= NUMBERS
    if change:
        change(said)
    return said


def write(path, said):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(said, indent=2) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def held(tmp_path):
    """(the tree, the sealed plan, the digest of its frozen file)."""
    tree, frozen = tmp_path / "tree", tmp_path / "frozen"
    tree.mkdir()
    git = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    for words in (["init", "-q"], ["commit", "-qm", "tree", "--allow-empty"]):
        subprocess.run([*git, *words], check=True)
    digest = write(frozen / "schemas" / NAME, FROZEN)
    write(frozen / "plan.json", {"entries": [{"schema": NAME, "sha256": digest}]})
    return tree, frozen, digest


def faults(tmp_path, tree, said, reviewed, frozen):
    given = tmp_path / "accepted" / NAME
    write(given, said)
    return plan.schema_faults(tree, "HEAD", "x@1.0", NAME, given, reviewed, frozen)


def test_numbers_alone_may_differ_from_the_frozen_file_the_reviewer_passed(tmp_path, held):
    tree, frozen, digest = held
    assert faults(tmp_path, tree, measured(), {digest}, frozen) == []


def another_kernel(said):
    said["kernel"]["sources"][0]["content"] = "b"


def a_row_more(said):
    said["workloads"].append({"axes": {"n": 16}, "scalars": {"epsilon": 1e-05}} | NUMBERS)


def a_row_less(said):
    del said["workloads"][0]


def another_scalar(said):
    said["workloads"][1]["scalars"]["epsilon"] = 1e-06


def another_axis(said):
    said["workloads"][0]["axes"]["n"] = 5


def a_new_field(said):
    said["workloads"][1]["note"] = "x"


@pytest.mark.parametrize(
    "change", [another_kernel, a_row_more, a_row_less, another_scalar, another_axis, a_new_field]
)
def test_any_other_difference_from_the_frozen_file_refuses_the_file(tmp_path, held, change):
    tree, frozen, digest = held
    found = faults(tmp_path, tree, measured(change), {digest}, frozen)
    assert found == [f"{NAME} changes more than the numbers measured of its frozen file"]


def test_the_review_is_of_the_frozen_file_and_of_the_one_the_plan_was_sealed_with(tmp_path, held):
    tree, frozen, digest = held
    of_accepted = hashlib.sha256((json.dumps(measured(), indent=2) + "\n").encode()).hexdigest()
    assert faults(tmp_path, tree, measured(), {of_accepted}, frozen) == [f"no reviewer passed {NAME}"]
    other = write(frozen / "schemas" / NAME, measured(another_kernel))
    assert faults(tmp_path, tree, measured(another_kernel), {other, digest}, frozen) == [
        f"the frozen file of {NAME} is not the one its plan was sealed with",
        f"no reviewer passed {NAME}",
    ]


@pytest.mark.parametrize("gone", ["schemas/" + NAME, "plan.json"])
def test_a_file_without_its_frozen_one_or_without_the_sealed_plan_is_refused(tmp_path, held, gone):
    tree, frozen, digest = held
    (frozen / gone).unlink()
    found = faults(tmp_path, tree, measured(), {digest}, frozen)
    assert found == [f"{NAME} has no frozen file", f"no reviewer passed {NAME}"]


def test_without_a_frozen_plan_the_reviewer_has_to_have_passed_the_file_itself(tmp_path, held):
    tree, _, digest = held
    assert faults(tmp_path, tree, measured(), {digest}, None) == [f"no reviewer passed {NAME}"]

# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The card-less check says something only where the image runs the AITER the card will run, and only one line for each
entry and size. What runs inside the image is stood in for."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.supplement import native_check, native_in_image  # noqa: E402

COMMIT = "a" * 40
REPO = Path(__file__).resolve().parents[3]


def installed(monkeypatch, info):
    held = SimpleNamespace(read_text=lambda name: info if info is None else json.dumps(info))
    monkeypatch.setattr(native_in_image, "distribution", lambda name: held)


def test_the_aiter_of_an_image_is_the_commit_it_was_installed_from(monkeypatch):
    installed(monkeypatch, {"url": "git+https://example.invalid/aiter", "vcs_info": {"commit_id": COMMIT}})
    assert native_in_image.installed_aiter() == COMMIT


def test_a_checkout_installed_in_place_says_its_own_commit(monkeypatch, tmp_path):
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    for words in (["init", "-q"], ["commit", "-qm", "aiter", "--allow-empty"]):
        subprocess.run([*git, *words], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    installed(monkeypatch, {"url": tmp_path.as_uri(), "dir_info": {"editable": True}})
    assert native_in_image.installed_aiter() == head


@pytest.mark.parametrize("info", [None, {"url": "file:///nowhere/at/all", "dir_info": {}}])
def test_a_version_that_cannot_be_read_is_no_version(monkeypatch, info):
    installed(monkeypatch, info)
    assert native_in_image.installed_aiter().startswith("unreadable")


def test_another_aiter_than_the_trees_says_nothing_of_any_entry(monkeypatch, tmp_path, capsys):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"aiter": "b" * 40, "entries": [{"schema": "s.json", "rows": [{}]}]}))
    installed(monkeypatch, {"vcs_info": {"commit_id": COMMIT}})
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(native_in_image, "stand_in", lambda *a: pytest.fail("nothing is stood in for"))
    with pytest.raises(SystemExit, match="install that one into the image"):
        native_in_image.main(str(plan), str(tmp_path))
    assert "FACTS" not in capsys.readouterr().out


@pytest.mark.skipif(not os.path.exists("/proc/self"), reason="told apart by the /proc a machine has")
def test_the_tree_s_kernels_are_not_run_outside_the_sandbox(monkeypatch, tmp_path, capsys):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"aiter": COMMIT, "entries": [{"schema": "s.json", "rows": [{}]}]}))
    installed(monkeypatch, {"vcs_info": {"commit_id": COMMIT}})
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(native_in_image, "stand_in", lambda *a: pytest.fail("nothing is stood in for"))
    with pytest.raises(SystemExit, match="only inside native_check.py's sandbox"):
        native_in_image.main(str(plan), str(tmp_path))
    assert "FACTS" not in capsys.readouterr().out


def ran(code=0, out="", err=""):
    return SimpleNamespace(returncode=code, stdout=out, stderr=err)


def test_one_line_for_each_entry_and_size_is_taken_and_nothing_else():
    lines = ["FACTS {}", "FACTS {}"]
    assert native_check.facts_of(ran(out="\n".join(["IMPORTS {}", *lines])), 2) == lines


@pytest.mark.parametrize(
    "done, why",
    [
        (None, "did not end"),
        (ran(out="FACTS {}"), "1 of 2 lines"),
        (ran(out="FACTS {}\nFACTS {}\nFACTS {}"), "3 of 2 lines"),
        (
            ran(code=1, out="FACTS {}\nFACTS {}", err="install that one into the image"),
            "exit 1(.|\n)*install",
        ),
    ],
)
def test_a_check_that_did_not_end_well_gives_no_lines(done, why):
    with pytest.raises(SystemExit, match=why):
        native_check.facts_of(done, 2)


def test_no_card_is_shown_inside_whatever_the_image_or_the_server_set():
    config = {"config": {"Env": ["PATH=/usr/bin", "HIP_VISIBLE_DEVICES=0"]}}
    env = native_check.environment(config, "/tmp/x", ["ROCR_VISIBLE_DEVICES=1", "A=b"])
    seen = dict(word.split("=", 1) for word in env)  # the last of a name is what `env` keeps
    assert seen["HIP_VISIBLE_DEVICES"] == seen["ROCR_VISIBLE_DEVICES"] == ""
    assert seen["PATH"] == "/tmp/x/bin:/usr/bin" and seen["A"] == "b" and seen["PYTHONPATH"] == "/tmp/x/tree"


def test_the_schema_files_of_a_plan_have_to_be_of_one_card(tmp_path):
    cards = {"a.json": "MI355X", "b.json": "MI355X", "c.json": "MI300X"}
    for name, hardware in cards.items():
        target = {"arch": "gfx950" if hardware == "MI355X" else "gfx942", "hardware": hardware}
        (tmp_path / name).write_text(json.dumps({"kernel": {"targets": [target]}}))
    assert (
        native_check.target_of(tmp_path, [{"schema": "a.json"}, {"schema": "b.json"}])["hardware"] == "MI355X"
    )
    with pytest.raises(SystemExit, match="not of one card"):
        native_check.target_of(tmp_path, [{"schema": "a.json"}, {"schema": "c.json"}])


# kernels as a tree holds them: one takes only the row counts it was tuned for, one reads a value of its input, which a
# fake tensor has not, one takes what it is given, and one asks of the card what the stand-in does not say
KERNELS = {
    "tuned": "def run(*, a, b, trans_b, bias, out_dtype, out):\n    assert a.shape[0] in (64, 128), a.shape\n",
    "reads": "def run(*, a, b, trans_b, bias, out_dtype, out):\n    assert a.sum().item() == 0\n",
    "any": "def run(*, a, b, trans_b, bias, out_dtype, out):\n    print('FACTS {}')\n",
    "card": "import torch\ndef run(*, a, b, trans_b, bias, out_dtype, out):\n"
    "    assert torch.cuda.is_current_stream_capturing()\n",
}
# the shape of a kernel as a tree holds one: it asserts on the rows it was tuned for, then launches
LAUNCHING = """
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _copy(a_ptr, N: gl.constexpr):
    pass


def run(*, a, b, trans_b, bias, out_dtype, out):
    assert a.shape[0] in (64, 128)
    _copy[(a.shape[0] // 64,)](a, 64)
"""
# one whose rows are limited only as it compiles, by a function its kernel calls
COMPILING = """
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _rows(M: gl.constexpr):
    gl.static_assert(M % 32 == 0)


@gluon.jit
def _copy(a_ptr, M: gl.constexpr):
    _rows(M)


def run(*, a, b, trans_b, bias, out_dtype, out):
    _copy[(1,)](a, a.shape[0])
"""
# the stand-in replaces torch's functions for good, so a process of its own
TRIED = """
import json, sys

plan, tree, scripts, cases = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
sys.argv = [sys.argv[0], plan, tree]
sys.path[:0] = [scripts + "/discover/supplement", scripts + "/discover/patch", scripts]
import native_in_image
import verify_in_image

verify_in_image.import_on_the_card = lambda names: {}  # no engine here to import
native_in_image.stand_in({"arch": "gfx950", "hardware": "MI355X"}, 256, [])
print("SAID " + json.dumps([native_in_image.refuses(tree, entry, axes) for entry, axes in cases]))
"""


def schema_file(tree, name, content, n, rows, measured=()):
    """A schema file of gemm@1.0 below ``tree`` with a kernel of this source, at N = ``n``."""
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.contract.spec import KernelSpec, PointSpec

    [contract] = [c for c in ContractRegistry.default().contracts() if c.contract_id == "gemm@1.0"]
    point = PointSpec(
        contract_id="gemm@1.0",
        axes={"m": rows[0], "n": n, "k": 6144},
        dtypes={t: "bfloat16" if t in ("a", "b", "out") else None for t in contract.tensors()},
        attrs={"trans_b": True, "has_bias": False},
        layout_variant_name="row_major",
    )
    kernel = KernelSpec.model_validate(
        {
            "language": "triton",
            "entry_point": "kernel.py::run",
            "sources": [{"path": "kernel.py", "content": content}],
            "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
        }
    )
    passed = {"speedup": 1.5, "accuracy": "passed", "microseconds": 1.0}
    workloads = [{"axes": {"m": m}, "scalars": {}} | (passed if m in measured else {}) for m in rows]
    text = contract.narrow(point, workloads=workloads, kernel=kernel).schema_text()
    (tree / name).parent.mkdir(parents=True, exist_ok=True)
    (tree / name).write_text(text)
    return name


def test_a_size_the_kernels_own_code_refuses_is_said_and_nothing_else_is(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("triton")  # whose launches the stand-in holds back
    monkeypatch.syspath_prepend(str(REPO))
    tree = tmp_path / "tree"
    cases = []
    for name, content in (KERNELS | {"launches": LAUNCHING, "compiles": COMPILING}).items():
        entry = {
            "from": schema_file(tree, f"from/{name}.json", content, 50016, [64], measured=[64]),
            "schema": schema_file(tree, f"at/{name}.json", content, 46080, [48]),
        }
        cases.append([entry, {"m": 48}])
    # where the kernel was taken from at no size it passed at, nothing says the stand-in can run it
    unproven = {"from": schema_file(tree, "from/never.json", KERNELS["tuned"], 25008, [64])}
    cases.append([unproven | {"schema": cases[0][0]["schema"]}, {"m": 48}])
    (tmp_path / "plan.json").write_text(json.dumps({"aiter": "b" * 40, "entries": []}))
    scripts = str(REPO / "harness/automations/shepherd/scripts")
    argv = [sys.executable, "-B", "-c", TRIED, str(tmp_path / "plan.json"), str(tree), scripts]
    env = os.environ | {"HOME": str(tmp_path), "PYTHONPATH": str(REPO), "CU_NUM": "256"}
    done = subprocess.run([*argv, json.dumps(cases)], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr[-3000:]
    [line] = [x for x in done.stdout.splitlines() if x.startswith("SAID ")]
    tuned, *others, launches, compiles, not_proven = json.loads(line.removeprefix("SAID "))
    assert tuned.startswith("AssertionError at kernel.py:2 (assert a.shape[0] in (64, 128)")
    # at a size it takes, the launch is stood in for: so its refusal of another counts
    assert launches.startswith("AssertionError at kernel.py:12 (assert a.shape[0] in (64, 128))")
    # no card: the launch is compiled as far as the front end, which is where a static_assert is
    assert compiles == "CompileTimeAssertionFailure as it is compiled (gl.static_assert(M % 32 == 0))"
    assert (others, not_proven) == ([None] * (len(KERNELS) - 1), None)
    assert "FACTS" not in done.stdout

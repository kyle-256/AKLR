# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""A candidate's kernel runs in a process of its own and hands back files. The process that judges reads them as a
stranger's, imports none of the candidate's code, and reads nothing before that process and all it started have ended."""

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_discover_supplement_native as native_tests  # noqa: E402
from discover.supplement import compare, exchange, measure  # noqa: E402
from discover.supplement import crash as crashes  # noqa: E402

torch = pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[3]
COMPUTES = "def run(*, a, b, trans_b, bias, out_dtype, out):\n    out.copy_(a.float() @ b.float().T)\n"
# put before the candidate's command: says what it was given, and stands in for the card there is none of
SHUT = """
import json, os, runpy, sys
import torch

torch.cuda.is_current_stream_capturing = lambda: False
given, sys.argv = sys.argv[1:4], sys.argv[6:]
with open(os.path.join(given[0], "given.json"), "w") as handle:
    json.dump(given, handle)
sys.path.insert(0, os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def test_what_is_handed_over_comes_back_as_it_was(tmp_path):
    values = {
        "a": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).t(),
        "b": torch.tensor([1.5, float("inf")], dtype=torch.float32),
        "c": torch.zeros((0, 4), dtype=torch.int64),
        "d": torch.tensor(True),
        "none": None,
        "epsilon": 1e-5,
    }
    exchange.store(tmp_path / "call", values)
    got = exchange.load(tmp_path / "call", "cpu")
    assert sorted(got) == sorted(values)
    assert (got["none"], got["epsilon"]) == (None, 1e-5)
    for name in "abcd":
        assert got[name].dtype == values[name].dtype
        assert got[name].shape == values[name].shape
        assert torch.equal(got[name], values[name])


def rewritten(directory, old, new):
    manifest = directory / exchange.MANIFEST
    text = manifest.read_text()
    assert old in text
    manifest.write_text(text.replace(old, new))


def linked(directory):
    (directory / "0.bin").rename(directory.parent / "elsewhere")
    (directory / "0.bin").symlink_to(directory.parent / "elsewhere")


def linked_directory(directory):
    directory.rename(directory.parent / "elsewhere")
    directory.symlink_to(directory.parent / "elsewhere")


def outside(directory):
    (directory.parent / "0.bin").write_bytes((directory / "0.bin").read_bytes())
    rewritten(directory, '"0.bin"', '"../0.bin"')


def fifo(directory):
    (directory / "0.bin").unlink()
    os.mkfifo(directory / "0.bin")


@pytest.mark.parametrize(
    "change",
    [
        linked,
        linked_directory,
        outside,
        fifo,
        lambda d: (d / "0.bin").write_bytes(b"\0" * 10),
        lambda d: (d / "0.bin").write_bytes(b"\0" * 14),
        lambda d: rewritten(d, "[2, 3]", "[3, 2]"),
        lambda d: rewritten(d, '"bfloat16"', '"object"'),
        lambda d: rewritten(d, '"out"', '"other"'),
        lambda d: rewritten(d, '"scalars": {}', '"scalars": {"out": 1}'),
        lambda d: rewritten(d, '"scalars"', '"rest"'),
        lambda d: (d / exchange.MANIFEST).write_text(" " * (exchange.TEXT_LIMIT + 1)),
    ],
)
def test_outputs_that_are_not_the_ones_asked_for_are_not_read(tmp_path, change):
    call = tmp_path / "call"
    exchange.store(call, {"out": torch.ones(2, 3, dtype=torch.bfloat16)})
    assert exchange.load(call, "cpu", {"out": (2, 3)})["out"].sum() == 6
    change(call)
    with pytest.raises((OSError, ValueError)):
        exchange.load(call, "cpu", {"out": (2, 3)})


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    """A schema file of gemm@1.0 whose kernel is the source given, and the words that shut its process in."""
    pytest.importorskip("triton")  # a builder of the schema's language
    monkeypatch.syspath_prepend(str(REPO))
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "shut.py").write_text(SHUT)
    through = [sys.executable, "-B", str(tmp_path / "shut.py"), "{out}", "{in}", "{tree}"]

    def made(source, name="x"):
        path = native_tests.schema_file(tmp_path / "files", f"{name}.json", source, 16, [4])
        return tmp_path / "files" / path, through

    return made


def calls():
    generator = torch.Generator().manual_seed(1)
    for _ in range(2):
        a, b = (torch.randn(rows, 6144, generator=generator).bfloat16() for rows in (4, 16))
        yield {"a": a, "b": b}


def outputs(schema, through, scratch):
    scratch.mkdir()
    return list(
        compare.outputs_apart(REPO, schema, {"m": 4}, "cpu", calls(), {"out": (4, 16)}, scratch, through)
    )


def test_the_outputs_come_from_a_process_that_is_given_one_place_to_write(tmp_path, candidate):
    pids = tmp_path / "pids"
    schema, through = candidate(f"import os\nopen({str(pids)!r}, 'a').write(f'{{os.getpid()}} ')\n{COMPUTES}")
    got = outputs(schema, through, tmp_path / "scratch")
    for inputs, out in zip(calls(), got, strict=True):
        assert torch.equal(out["out"], (inputs["a"].float() @ inputs["b"].float().T).bfloat16())
    assert str(os.getpid()) not in pids.read_text().split()
    scratch = tmp_path / "scratch"
    said = (scratch / "out" / "given.json").read_text()
    assert said == f'["{scratch / "out"}", "{scratch / "in"}", "{REPO}"]'


def test_a_kernel_that_stops_says_what_stopped_it(tmp_path, candidate):
    schema, through = candidate(
        "def run(*, a, b, trans_b, bias, out_dtype, out):\n    assert a.shape[0] == 64, 'tuned for 64'\n"
    )
    with pytest.raises(
        crashes.CandidateFailed, match=r"AssertionError at kernel.py:2 \(assert a.shape\[0\] == 64"
    ):
        outputs(schema, through, tmp_path / "scratch")


def test_words_that_cannot_start_it_give_no_outputs(tmp_path, candidate):
    schema, _ = candidate(COMPUTES)
    with pytest.raises(crashes.CandidateFailed, match="ended with exit 3: no namespace here"):
        outputs(schema, ["sh", "-c", "echo no namespace here; exit 3", "sh"], tmp_path / "scratch")


def test_a_kernel_that_crashes_its_process_says_how_and_what_the_card_said(tmp_path, candidate):
    fault = "Memory Fault Error [GPU index: 0, kernel: _gemm_xcd_kernel]"
    schema, through = candidate(
        "import os\n"
        "def run(*, a, b, trans_b, bias, out_dtype, out):\n"
        f"    os.write(2, b'{fault}\\n')\n"
        "    os.abort()\n"
    )
    with pytest.raises(crashes.CandidateFailed) as stopped:
        outputs(schema, through, tmp_path / "scratch")
    assert stopped.value.crash == {
        "ended": "was killed by SIGABRT (exit 134)",
        "card": [fault],
        "kernels": ["_gemm_xcd_kernel"],
    }
    assert (
        str(stopped.value)
        == f"the candidate's process was killed by SIGABRT (exit 134); the card said: {fault}"
    )


def test_a_kernel_that_does_not_end_is_ended(tmp_path, candidate, monkeypatch):
    monkeypatch.setattr(compare, "CANDIDATE_SECONDS", 5)
    schema, through = candidate(
        "import time\ndef run(*, a, b, trans_b, bias, out_dtype, out):\n    time.sleep(60)\n"
    )
    began = time.monotonic()
    with pytest.raises(crashes.CandidateFailed, match="did not end in time"):
        outputs(schema, through, tmp_path / "scratch")
    assert time.monotonic() - began < 30


def test_nothing_the_kernel_started_outlives_its_process(tmp_path, candidate):
    late = tmp_path / "late"
    schema, through = candidate(
        "import subprocess\n"
        "def run(*, a, b, trans_b, bias, out_dtype, out):\n"
        f"    subprocess.Popen(['sh', '-c', 'sleep 3; touch {late}'])\n"
        "    out.copy_(a.float() @ b.float().T)\n"
    )
    assert len(outputs(schema, through, tmp_path / "scratch")) == 2
    time.sleep(4)
    assert not late.exists()


def test_a_comparison_is_judged_without_the_candidates_code(tmp_path, candidate, monkeypatch):
    from aklr.core.contract.registry import ContractRegistry

    pids = tmp_path / "pids"
    schema, through = candidate(f"import os\nopen({str(pids)!r}, 'a').write(f'{{os.getpid()}} ')\n{COMPUTES}")
    contract = ContractRegistry.default().get("gemm@1.0")
    monkeypatch.setattr(  # the engine's implementation needs a card
        type(contract.baseline),
        "baseline",
        lambda self, **call: {"out": (call["a"].float() @ call["b"].float().T).to(call["a"].dtype)},
    )
    (tmp_path / "scratch").mkdir()
    found = compare.on_card(
        REPO,
        schema,
        {"m": 4},
        "cpu",
        [0, 1],
        tmp_path / "scratch",
        [("a", "float8_e4m3fn")],
        through,
    )
    assert found["worse"] == []
    proof = found["proofs"]["a"]
    assert (proof["inputs_beyond_it"], proof["outputs_changed"], proof["passed"]) == (True, True, True)
    assert [one["seed"] for one in found["by_seed"]] == [0, 1]
    assert str(os.getpid()) not in pids.read_text().split()


def test_the_validation_goes_behind_the_same_words(tmp_path, monkeypatch):
    ran = []

    def stand_in(command, log, seconds, **options):
        ran.append(command)
        Path(log).write_text("")
        return 1

    monkeypatch.setattr(measure.crashes, "run", stand_in)
    card = object.__new__(measure.Card)
    card.out, card.root, card.device = tmp_path, tmp_path / "tree", 0
    card.through = ("shut", "--write={out}", "--read={tree}", "--given={in}")
    card.validate({"schema": "x.json"}, 3)
    tree = tmp_path / "tree"
    assert ran[0][:4] == [
        "shut",
        f"--write={tmp_path / 'validate' / '3'}",
        f"--read={tree}",
        f"--given={tree}",
    ]
    assert ran[0][4:7] == [sys.executable, "-m", "aklr"]


def test_what_the_candidates_process_printed_stays_with_the_run(tmp_path, monkeypatch):
    def compared(tree, path, axes, device, seeds, scratch, coarse, through):
        (scratch / "candidate.log").write_text(f"said at {axes['m']}\n")
        if axes["m"] == 8:
            raise crashes.CandidateFailed("no")
        return {"worse": []}

    monkeypatch.setattr(compare, "on_card", compared)
    card = object.__new__(measure.Card)
    card.out, card.root, card.device, card.seeds, card.through, card.computed = (
        tmp_path,
        tmp_path,
        0,
        [0],
        (),
        0,
    )
    entry = {"schema": "x.json", "coarser": []}
    assert card.errors(entry, {"m": 4}) == {"worse": []}
    with pytest.raises(crashes.CandidateFailed):
        card.errors(entry, {"m": 8})
    said = [(tmp_path / f"candidate-{n}.log").read_text() for n in (1, 2)]
    assert said == ["said at 4\n", "said at 8\n"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["candidate-1.log", "candidate-2.log"]


def test_a_kernels_long_error_keeps_what_it_says_at_its_end(tmp_path, candidate):
    schema, through = candidate(
        "def run(*, a, b, trans_b, bias, out_dtype, out):\n"
        "    raise RuntimeError('at 2:4:' + ' source line' * 200 + ' M is not a multiple of 192')\n"
    )
    with pytest.raises(crashes.CandidateFailed) as stopped:
        outputs(schema, through, tmp_path / "scratch")
    assert str(stopped.value).endswith("M is not a multiple of 192") and " [...] " in str(stopped.value)

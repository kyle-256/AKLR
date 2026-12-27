"""discover.dispatch_records and what discover.gates makes of the same switch: the scan of the plugins, the dispatch
lines two servers are held to one another by, and the share of a step the logging takes. No GPU, no model."""

import gzip
import json
import logging
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "harness/automations/shepherd/scripts"))

from discover import dispatch_records, gates  # noqa: E402


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_a_read_of_the_export_flag_is_found_and_a_mention_is_not(tmp_path):
    write(
        tmp_path / "aklr/plugins/aiter/plain.py", '"""Counted while exporting (``AKLR_EXPORT``)."""\nx = 1\n'
    )
    write(tmp_path / "aklr/plugins/sglang/models/a.py", "def takes(env):\n    return not env.AKLR_EXPORT\n")
    write(tmp_path / "aklr/plugins/sglang/b.py", 'import os\nx = os.environ.get("AKLR_EXPORT")\n')
    write(tmp_path / "aklr/plugins/sglang/c.py", "y = env.AKLR_EXPORT_DIR\n")
    write(tmp_path / "aklr/plugins/vllm/other.py", "x = env.AKLR_EXPORT\n")  # not loaded by this server
    assert dispatch_records.readers(tmp_path, "sglang") == [
        "aklr/plugins/sglang/b.py:2",
        "aklr/plugins/sglang/models/a.py:2",
    ]
    write(tmp_path / "aklr/plugins/aiter/broken.py", "def (AKLR_EXPORT\n")
    assert "aklr/plugins/aiter/broken.py: cannot be parsed" in dispatch_records.readers(tmp_path, "sglang")


def test_a_tree_whose_plugins_are_not_there_is_not_taken_to_read_nothing(tmp_path):
    assert dispatch_records.readers(tmp_path, "sglang") == ["aklr/plugins/sglang: not there to be read"]


def traced_lines():
    """The lines AKLR's own trace writes for two dispatches of a shipped contract, one served and one not."""
    pytest.importorskip("pydantic")
    pytest.importorskip("torch")
    sys.path.insert(0, str(REPOSITORY))
    from aklr.core.contract.fastkey import FastKeyCodec
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.runtime.builder import Runnable
    from aklr.core.runtime.dispatch._dispatcher import FallbackReason
    from aklr.core.runtime.dispatch._trace import Trace

    registry = ContractRegistry.default()
    contract = registry.get("deepseek_v2_fp8_moe@1.0")
    schemas, _ = registry.read_schemas(contract.op_package)
    key = FastKeyCodec.from_contract(contract).to_fast_key(schemas[0][1].point({"n_tokens": 1}))

    class Served(Runnable):
        metadata = type("", (), {"kernel_ref": "flydsl:moe:0123456789ab"})

        def __init__(self):
            pass

    said = []
    handler = logging.Handler()
    handler.emit = lambda record: said.append(f"[2026-01-01 00:00:00] {record.getMessage()}")
    logger = logging.getLogger("aklr.trace.op")
    logger.addHandler(handler)
    try:
        trace = Trace("op")
        trace.op(contract, key, Served())
        trace.op(contract, key, FallbackReason.NOT_QUALIFIED)
    finally:
        logger.removeHandler(handler)
    return said


def test_the_lines_aklr_writes_are_read():
    lines = traced_lines()
    said, unread = dispatch_records.dispatched(lines)
    assert unread == 0 and len(lines) == 2
    assert sorted((result, reason) for _, _, result, reason in said) == [
        ("fallback", "not_qualified"),
        ("served", "-"),
    ]
    assert {contract for contract, *_ in said} == {"deepseek_v2_fp8_moe@1.0"}
    assert dispatch_records.compare(lines, list(reversed(lines))) == {"compared": "same", "distinct": 2}
    assert dispatch_records.compare(lines, lines[:1])["compared"] == "differs"


LINE = "[aklr op] pid=1 contract=moe@1.0 scenario=moe point=m=8,n=1 result=served kernel=a:b:c reason=-"


@pytest.mark.parametrize(
    "profiled, timed, compared",
    [
        ([LINE], [LINE.replace("m=8", "m=16")], "same"),  # other rows: the loads are not scheduled alike
        ([LINE], [LINE.replace("scenario=moe", "scenario=moe_fp32")], "differs"),
        ([], [], "unchecked"),
        ([LINE], ["a server's other lines"], "unchecked"),
        ([LINE, "[aklr op] pid=2 contract=moe@1.0 scena"], [LINE], "unchecked"),
        ([LINE + LINE], [LINE], "same"),  # two processes wrote into one line, both whole
    ],
)
def test_two_servers_logs_are_held_to_one_another(profiled, timed, compared):
    assert dispatch_records.compare(profiled, timed)["compared"] == compared


def step(name, at):
    return {"cat": "user_annotation", "name": name, "ts": at}


def frame(function, at, file="_trace.py(71)"):
    return {"cat": "python_function", "name": f"aklr/core/runtime/dispatch/{file}: {function}", "ts": at}


def trace_of(path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as made:
        json.dump({"traceEvents": events}, made)
    return path


def test_the_dispatches_of_a_step_are_counted_and_noted_where_they_cost(tmp_path):
    steps = [step("step[DECODE 1]", 0), step("step[DECODE 2]", 1000), step("step[DECODE 3]", 2000)]
    calls = [frame("op", at) for at in (1, 2, 3, 1001)] + [frame("lookup", 5, "_dispatcher.py(152)")]
    decode = trace_of(tmp_path / "traces/decode.trace.json.gz", steps + calls + [frame("op", 2500)])
    assert gates.traced_per_step(decode, lambda name: True) == (2.0, 2)

    prompt = [step("step[EXTEND 1]", 0), step("step[DRAFT]", 500), step("step[EXTEND 2]", 1000)]
    trace_of(tmp_path / "traces/prefill-0.trace.json.gz", prompt + [frame("op", at) for at in range(100)])
    record = {"share_denominator_ms": 10.0, "duration": {"note": "under the profiler"}, "prefill": {}}
    record["prefill"] = {"window_step_ms": 1.0}
    gates.dispatch_cost(record, str(decode), tmp_path)
    cost = record["dispatch_trace"]
    assert cost["us_per_dispatch"] == 0.49
    assert cost["decode"] == {"per_step": 2.0, "steps": 2, "share": pytest.approx(2 * 0.49e-3 / 10)}
    assert cost["prefill"] == {"per_step": 100.0, "steps": 1, "share": pytest.approx(100 * 0.49e-3 / 1.0)}
    assert record["duration"]["note"] == "under the profiler"  # under the mark: nothing to note
    assert record["prefill"]["note"].startswith("AKLR_TRACE=op takes about 4.9% of a step")


def test_a_trace_without_python_frames_gives_no_count(tmp_path):
    decode = trace_of(tmp_path / "decode.trace.json.gz", [step("step[1]", 0), step("step[2]", 10)])
    assert gates.traced_per_step(decode, lambda name: True) is None
    record = {"share_denominator_ms": 10.0, "duration": {}, "prefill": {}}
    gates.dispatch_cost(record, str(decode), tmp_path)
    assert "reason" in record["dispatch_trace"]["decode"] and "reason" in record["dispatch_trace"]["prefill"]


@pytest.mark.parametrize(
    "manifest, traced",
    [({"dispatch_records": {"on": True}}, True), ({"dispatch_records": {"on": False}}, False), ({}, False)],
)
def test_a_step_is_costed_only_where_the_sample_says_the_trace_was_on(tmp_path, manifest, traced):
    write(tmp_path / "manifest.json", json.dumps(manifest))
    assert gates.traced(str(tmp_path / "manifest.json")) is traced
    assert gates.traced("-") is False

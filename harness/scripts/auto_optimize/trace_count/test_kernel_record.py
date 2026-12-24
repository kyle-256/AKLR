#!/usr/bin/env python3
"""No-card stand-in for kernel_record: AKLR's real KernelDispatcher and DispatchTable with stand-in kernels, the
stream's "capturing" answered by a flag.

    python3 -B test_kernel_record.py <AKLR checkout>
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

CHILD = r"""
import os, sys, time, timeit
import torch
import aklr.core.runtime.dispatch._dispatcher as d
from aklr.core.runtime.builder import Runnable, RunnableMetadata

capturing = [False]
torch.cuda.is_current_stream_capturing = lambda: capturing[0]

class Contract:
    def __init__(self, cid): self.contract_id = cid

def dispatcher(cid, symbol, served=True):
    out = d.KernelDispatcher(Contract(cid))
    meta = RunnableMetadata(build_type="flydsl", contract_id=cid, schema_name=symbol + "_schema",
                            content_hash="0" * 64, misc={"entry_symbol": symbol})
    runnables = {(8,): Runnable(lambda **call: None, meta)} if served else {}
    out.set_table(d.DispatchTable(lambda call: (call["x"].shape[0],), lambda key, call: None, runnables, set(), {},
                                  lambda key: key))
    return out

x = torch.zeros(8, 4)
good = dispatcher("good@1.0", "good_kernel")
silent = dispatcher("silent@1.0", "silent_kernel")      # 12-22: warmed eagerly, then the route never calls it
cold = dispatcher("cold@1.0", "cold_kernel")            # first called inside the capture
cold.has_warned_not_warmed = True                        # its warning needs a real contract
missing = dispatcher("missing@1.0", "none", served=False)

for op in (good, silent):
    op.dispatch({"x": x})                               # warm-up, before the armed file
time.sleep(0.1)
graph = torch.cuda.CUDAGraph()
graph.capture_begin(); capturing[0] = True
for _layer in range(5):
    good.dispatch({"x": x})
cold.dispatch({"x": x})
missing.dispatch({"x": x})
capturing[0] = False; graph.capture_end()
open(os.environ["KH_ARMED"], "w").close()
time.sleep(2.5)
for _step in range(3):
    good.dispatch({"x": x})                             # eager calls after arming

n = 100000
capturing[0] = False
hooked = min(timeit.repeat(lambda: good.dispatch({"x": x}), number=n, repeat=3)) / n * 1e6
plain = d.KernelDispatcher.dispatch.__wrapped__
bare = min(timeit.repeat(lambda: plain(good, {"x": x}), number=n, repeat=3)) / n * 1e6
print(f"dispatch {bare:.2f} us, with the record {hooked:.2f} us")
"""

FAKE_GRAPH = r"""
import torch
class CUDAGraph:
    def capture_begin(self, *a, **k): pass
    def capture_end(self, *a, **k): pass
torch.cuda.CUDAGraph = CUDAGraph
"""


def main() -> None:
    checkout = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
            HIP_VISIBLE_DEVICES="",
            PYTHONDONTWRITEBYTECODE="1",
            KH_OUT=str(out),
            KH_ARMED=str(Path(tmp) / "armed"),
            PYTHONPATH=os.pathsep.join([str(HERE / "kernel_record"), str(checkout)]),
        )
        run = subprocess.run(
            [sys.executable, "-B", "-c", FAKE_GRAPH + CHILD],
            env=env,
            capture_output=True,
            text=True,
            cwd=tmp,
            timeout=300,
        )
        print(run.stdout.strip())
        if run.returncode:
            raise SystemExit(run.stderr)
        (path,) = out.glob("kernel_record.*.json")
        doc = json.loads(path.read_text())
    assert doc["errors"] == 0 and doc["captures"] == 1, doc
    got = {(r["contract"], r["when"], r["outcome"]): r for r in doc["records"]}
    for key, r in sorted(got.items()):
        print(
            f"{key[0]:12} {key[1]:8} {key[2]:12} rows={r['rows']} capture={r['capture']} symbol={r['symbol']} "
            f"calls={r['calls']}"
        )
    assert got["good@1.0", "capture", "ran"]["calls"] == 5
    assert got["good@1.0", "capture", "ran"]["symbol"] == "good_kernel"
    assert not [k for k in got if k[0] == "silent@1.0"], (
        "warm-up before arming must not count, and nothing else ran"
    )
    assert ("cold@1.0", "capture", "not_warmed") in got and ("cold@1.0", "capture", "ran") not in got
    assert ("missing@1.0", "capture", "no_schema") in got
    # 3 eager calls, then 3 x 100000 through the record; the calls of the unwrapped function are not counted
    assert got["good@1.0", "eager", "ran"]["calls"] == 3 + 300000, got["good@1.0", "eager", "ran"]
    print("ok")


if __name__ == "__main__":
    main()

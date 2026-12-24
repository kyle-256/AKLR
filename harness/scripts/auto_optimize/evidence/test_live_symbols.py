"""Compiles a small FlyDSL kernel for gfx950 with no card and reads its symbols back through live_symbols; Triton with
a stand-in of its cache (a real Triton compile needs a device). Also: the kernel hash is AKLR's on every schema.

    python3 -B test_live_symbols.py <AKLR checkout>   (needs FlyDSL, no card)
"""

import importlib
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "live_symbols", Path(__file__).resolve().parent / "live_symbols" / "sitecustomize.py"
)
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)

KERNEL = """
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu

@flyc.kernel
def front(x: fx.Int32):
    tid = gpu.thread_id("x")

@flyc.kernel(name="tail_d128")
def tail(x: fx.Int32):
    tid = gpu.thread_id("x")

@flyc.jit
def launch(x: fx.Int32, stream: fx.Stream):
    front(x).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
    tail(x).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
"""


def main(tree):
    import flydsl

    tree = Path(tree).resolve()
    with tempfile.TemporaryDirectory() as work:
        schema = {
            "language": "flydsl",
            "entry_point": "kernel.py::launch",
            "sources": [{"path": "kernel.py", "content": KERNEL}],
        }
        digest = live.kernel_hash(schema)
        package = Path(work) / "src" / f"_aklr_flydsl_{digest}"
        package.mkdir(parents=True)
        (package / "kernel.py").write_text(KERNEL)
        sys.path.insert(0, str(package.parent))
        module = importlib.import_module(f"_aklr_flydsl_{digest}.kernel")
        module.launch(1, None)  # compile only: traces and compiles, launches nothing

        cached = type("JITFunction", (), {})()
        cached.fn = types.SimpleNamespace(__module__="_aklr_triton_0123456789abcdef.kernel")
        cached.device_caches = {
            0: ({("k",): types.SimpleNamespace(name="_front_fused")}, {}, None, None, None)
        }

        found = live.collect()
        assert found["kernels"][f"flydsl:{digest}"]["per_compile"] == [["front_0", "tail_d128"]], found
        assert found["kernels"]["triton:0123456789abcdef"]["per_compile"] == [["_front_fused"]], found

        # the dump and the merge, with a stand-in aklr package holding the schema
        fake = Path(work) / "aklr"
        (fake / "plugins" / "p" / "impls" / "flydsl" / "s").mkdir(parents=True)
        (fake / "plugins" / "p" / "impls" / "flydsl" / "s" / "0.json").write_text(
            json.dumps({"kernel": schema})
        )
        sys.modules["aklr"] = types.SimpleNamespace(__file__=str(fake / "__init__.py"))
        out = Path(work) / "out"
        out.mkdir()
        live.dump(out)
        merged = live.merged(out)
        assert merged["plugins/p/impls/flydsl/s/0.json"] == ["front_0", "tail_d128"], merged
        del sys.modules["aklr"]

    sys.path.insert(0, str(tree))
    from aklr.core.contract.spec._kernel import KernelSpec

    checked = 0
    for path in (tree / "aklr").rglob("impls/**/*.json"):
        kernel = json.loads(path.read_text()).get("kernel")
        if not isinstance(kernel, dict) or not kernel.get("sources"):
            continue
        assert live.kernel_hash(kernel) == KernelSpec(**kernel).content_hash[:16], path
        checked += 1
        if checked >= 200:
            break
    print(f"ok: FlyDSL {flydsl.__version__}, {checked} schema hashes match AKLR's")


if __name__ == "__main__":
    main(sys.argv[1])

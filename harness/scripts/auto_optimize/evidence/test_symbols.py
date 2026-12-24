"""python3 -B test_symbols.py <aklr tree>: the naming rules on small made-up kernels, then on the tree's schemas a few
kernel names that real traces showed."""

import json
import sys
from pathlib import Path

import symbols

HERE = Path(__file__).resolve().parent

FLY = """
import flydsl.compiler as flyc
import flydsl.expr as fx

_D = 128

@flyc.kernel
def front(x: fx.Int64):
    pass

@flyc.kernel(name=f"tail_d{_D}")
def tail(x: fx.Int64):
    pass

@flyc.jit
def launch(x: fx.Int64, rows: fx.Int32, stream: fx.Stream):
    front(x).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
    front(x).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
    tail(x).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

def run(*, x, out):
    if x.shape[0] == 0:
        return
    launch(x.data_ptr(), x.shape[0], None)
"""

TRITON = """
import triton

@triton.jit
def _small(x):
    pass

@triton.jit
def _large(x):
    pass

@triton.jit
def _always(x):
    pass

def run(*, x, out):
    _always[(1,)](x)
    if x.shape[0] <= 8:
        _small[(1,)](x)
        return
    _large[(1,)](x)
"""


def schema(language, source):
    return {
        "axes": {"n_tokens": {"type": "var"}, "width": {"type": "const", "value": 4}},
        "inputs": {"x": {"shape": ["n_tokens", "width"], "dtype": "bfloat16"}},
        "outputs": {"out": {"shape": ["n_tokens", "width"], "dtype": "bfloat16"}},
        "kernel": {
            "language": language,
            "entry_point": "kernel.py::run",
            "sources": [{"path": "kernel.py", "content": source}],
        },
    }


def main(tree):
    assert symbols.kernel_symbols(schema("flydsl", FLY)) == ["front_0", "front_1", "tail_d128"]
    triton = schema("triton", TRITON)
    assert symbols.kernel_symbols(triton) == ["_always"]
    assert symbols.explain(triton)["maybe"] == ["_large", "_small"]
    assert symbols.kernel_symbols(triton, rows=4) == ["_always", "_small"]
    assert symbols.kernel_symbols(triton, rows=64) == ["_always", "_large"]
    assert symbols.kernel_symbols({"kernel": {"language": "hsaco", "sources": []}}) == []

    expected = {
        "latent_moe_front_0",
        "k_kimi_k3_attn_res_0",
        "kimi_k3_latent_up_proj_kernel_0",
        "k_attn_res_0",
        "moe_fused_front_sorted_0",
        "kimi_k3_vllm_dsa_sparse_mla_tile",
    }
    missing = set(expected)
    for path in sorted((Path(tree) / "aklr").rglob("impls/flydsl/*/*.json")):
        d = json.loads(path.read_text())
        axis = symbols.rows_axis(d)
        rows = [w["axes"][axis] for w in d.get("workloads", []) if axis and axis in w.get("axes", {})][:2]
        folder = path.parent.name
        if not any(
            folder.startswith(k) for k in ("latent_moe", "add_attn_res", "attn_res", "kimi_k3", "moe_fused")
        ):
            continue
        for row in rows or [None]:
            missing -= set(symbols.kernel_symbols(d, row))
        if not missing:
            break
    assert not missing, missing
    print("ok")


if __name__ == "__main__":
    main(sys.argv[1])

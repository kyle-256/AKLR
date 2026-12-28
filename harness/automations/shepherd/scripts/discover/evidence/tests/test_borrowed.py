"""A kernel that ran through AKLR's dispatcher and that no schema of the tree writes: a library's, borrowed by a
kernel of AKLR's through a torch operator, or a sign that the tree is not the sampled one. What issued the launch says
which, not the kernel's name."""

import json
import subprocess

import capture
import check
import evidence_pack as ev
import pytest

TENSILE = "Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x128x64_MI16x16x1_SN"
SOURCE = {"path": "router.py", "content": "def route(x, w):\n    return torch.mm(x, w)\n"}
PACKAGE_SCHEMA = "aklr/plugins/aiter/provider/x/impls/flydsl/router/k.json"


class NoAklr:
    """The binder of a tree with no AKLR to load: nothing is declared."""

    broken = None

    def __init__(self, root):
        pass

    def declared(self):
        return {}

    def close(self):
        pass


@pytest.fixture
def tree(tmp_path, monkeypatch):
    path = tmp_path / "tree" / PACKAGE_SCHEMA
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"kernel": {"entry_point": "main", "sources": [SOURCE]}}))
    monkeypatch.setattr(ev.binding, "Binder", NoAklr)
    # the check imports a tree only as a clean checkout at the declared commit (discover/trusted_tree.py)
    git = ["git", "-C", str(tmp_path / "tree"), "-c", "user.name=test", "-c", "user.email=test@invalid"]
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "tree"]):
        subprocess.run(git + command, check=True, capture_output=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout
    monkeypatch.setenv("DISCOVER_BASE_COMMIT", head.strip())
    return tmp_path / "tree"


def judged(tmp_path, tree, kernel, *launches):
    """The check of launches of ``kernel`` by a kernel package of AKLR's under its dispatcher, each with the operators
    given for it around the launch, outermost first."""
    (package,) = capture.kernel_hashes(tree)
    frames = [
        "/w/aklr/core/runtime/dispatch/_dispatcher.py(194): dispatch",
        "/w/aklr/core/runtime/builder/runnable.py(65): __call__",
        f"/tmp/c/cache/aklr-kernels/flydsl/_aklr_flydsl_{package}/router.py(46): route",
        "<built-in method mm of type object at 0x1>",
    ]
    events = []
    for n, operators in enumerate(launches):
        start = 1000 * n
        around = [("python_function", f) for f in frames] + [("cpu_op", o) for o in operators]
        events += [
            {
                "ph": "X",
                "cat": c,
                "name": name,
                "pid": 1,
                "tid": 1,
                "ts": start + i,
                "dur": 100 - 2 * i,
                "args": {},
            }
            for i, (c, name) in enumerate(around)
        ]
        launch = {"correlation": n + 1, "kernel": kernel, "grid": [1], "block": [1]}
        events.append(
            {"ph": "X", "cat": "cuda_runtime", "name": "hipModuleLaunchKernel", "pid": 1, "tid": 1}
            | {"ts": start + 50, "dur": 1, "args": launch}
        )
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": events}))
    report = check.Report("stack")
    check.check_dispatched(report, [str(trace)], tree, {})
    return report, package


@pytest.mark.parametrize(
    "operators",
    [["aten::mm"], ["aten::matmul", "aten::mm"], ["launcher_shapes::route", "aten::_scaled_mm"]],
    ids=["mm", "nested", "under-a-record"],
)
def test_a_kernel_torch_emits_for_a_kernel_of_aklrs_is_borrowed_and_said(tmp_path, tree, operators):
    report, package = judged(tmp_path, tree, TENSILE, operators)
    assert not report.problems
    assert report.facts["dispatched_kernels"] == {"seen": 1, "without_source": 0}
    assert report.facts["borrowed_kernels"] == [
        {
            "kernel": TENSILE,
            "by": f"kernel package {package} router.py:46 route",
            "schema": PACKAGE_SCHEMA,
            "operator": operators[-1],
            "launches": 1,
        }
    ]


@pytest.mark.parametrize(
    "kernel, operators",
    [
        ("kernel_of_a_missing_schema", ["launcher_shapes::run"]),
        ("void at::native::copy_kernel<float>(float*)", ["launcher_shapes::run"]),
        (TENSILE, ["aten::mm", "launcher_shapes::run"]),
        (TENSILE, ["aiter::gemm"]),
        (TENSILE, []),
    ],
    ids=["aklr-kernel", "torch-name", "own-launch-inside-an-operator", "another-library", "no-operator"],
)
def test_a_kernel_no_torch_operator_issued_needs_its_source_whatever_its_name(
    tmp_path, tree, kernel, operators
):
    report, _ = judged(tmp_path, tree, kernel, operators)
    assert [p["id"] for p in report.problems] == ["tree"] and kernel[:60] in report.problems[0]["what"]
    assert report.facts["dispatched_kernels"] == {"seen": 1, "without_source": 1}
    assert report.facts["borrowed_kernels"] == []


def test_a_kernel_aklr_also_launches_itself_is_not_borrowed(tmp_path, tree):
    report, _ = judged(tmp_path, tree, TENSILE, ["aten::mm"], ["launcher_shapes::run"])
    assert report.facts["dispatched_kernels"] == {"seen": 1, "without_source": 1}
    assert report.facts["borrowed_kernels"] == []

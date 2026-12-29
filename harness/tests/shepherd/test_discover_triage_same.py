"""⑤ gives the same bytes from the same inputs. A run that does it again by itself, its programs changed, must leave
what ⑥ reads as it was wherever it has nothing else to say: else a writer of patches is asked again."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "automations/shepherd/scripts"))
sys.path.insert(0, str(HERE))

import test_discover_patch_declined as routed  # noqa: E402
import test_discover_supplement_candidates as lacking  # noqa: E402
from discover import trusted_tree  # noqa: E402
from discover.flow import state  # noqa: E402
from discover.flow.stages import triage  # noqa: E402
from discover.supplement import candidates  # noqa: E402

IMAGE = "registry/image@sha256:" + "a" * 64
ITEMS = ["decode-Q1", "decode-Q2"]


def put(path, said):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(said))


def inputs(root):
    """A sample with one question whose route declined and one whose points lack a measurement or a kernel."""
    routed.handed(root, [routed.question("Q1", "declined", ["h1"], routed.answer())], ["h1"])
    shutil.rmtree(root / "out")  # the handoff is ⑤'s own to make
    schema = root / "tree/aklr/plugins/x/impls/triton/y/0123456789abcdef.json"
    put(schema, {"kernel": {"targets": [{"hardware": "MI355X", "arch": "gfx950"}]}})
    routed.git(root / "tree", "add", "-A")
    routed.git(root / "tree", "commit", "-qm", "a schema that names the card")
    evidence = root / "job/pack/decode/evidence"
    shutil.copytree(root / "pack", evidence)
    shapes = (("h2", 46080, 6144), ("h3", 6144, 6144), ("h4", 6144, 23040), ("h5", 12288, 6144))
    for correlation, (name, n, k) in enumerate(shapes, 1):
        put(evidence / f"items/{name}.json", {"id": name} | lacking.gemm_item(correlation, n, k))
    put(evidence / "route_attributes.json", {"routes": []})
    # and one with far more rows than any kernel here passed at: nothing can be tried for it, so it is one to write
    other = lacking.gemm_item(len(shapes) + 1, 46080, 6144)
    other["native_args"][0]["args"][0]["shape"][0] = 4096
    for point in other["contracts"][0]["taken"][0]["points"]:
        point["axes"] = {name: 4096 if size == 48 else size for name, size in point["axes"].items()}
    put(evidence / "items/h9.json", {"id": "h9"} | other)
    lacked = {"id": "Q2", "verdict": "points_missing", "covers": [*(name for name, _, _ in shapes), "h9"]}
    lacked["originals"] = [{"points": [lacking.gemm_row()]}]
    declined = json.loads((root / "reviewed.json").read_text())["questions"]
    put(root / "job/run/decode/reviewed.json", {"questions": [*declined, lacked]})
    call_site = routed.answer()["call_site"]
    found = {"decode-Q1": {"id": "Q1", "verdict": "declined", "section": "reuse"}}
    found["decode-Q2"] = {"id": "Q2", "verdict": "points_missing", "section": "check"}
    for row in found.values():
        row |= {"phase": "decode", "call_site": call_site}
    put(root / "candidates.json", found)
    put(root / "entry.json", {"capture": str(root / "capture")})


def five(root, out):
    """All of ⑤ over ``root``, in a program of its own: what lists the points is called here instead of apart."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(trusted_tree.DECLARED, "")
        trusted_tree.declare(lacking.REPO)
        held = candidates.Tree(lacking.REPO)
        near = [({"m": 64, "n": 50016, "k": 6144}, 1.8), ({"m": 64, "n": 19360, "k": 6144}, 3.0)]
        kernels = [lacking.made(held, lacking.GEMM, axes, speedup) for axes, speedup in near]
        lacking.hold_made(held, patch, lacking.GEMM, kernels)
        patch.setattr(candidates, "Tree", lambda _: held)
        patch.setattr(trusted_tree, "declare", lambda *_: None)

        def here(words, reads, at, seconds, env):
            said = words(at)
            candidates.main(said[said.index(str(triage.SUPPLEMENT)) + 1 :])
            return SimpleNamespace(returncode=0)

        patch.setattr(triage.run, "run_apart", here)
        head = subprocess.run(
            ["git", "-C", str(root / "tree"), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
        context = SimpleNamespace(
            rehearsal=False,
            runner={"tree": str(root / "tree"), "check": {"image_ref": IMAGE}},
            fixed={"tree": head},
            config={"workload": "m/mi355x/sglang/8k1k", "concurrency": 8},
            output=lambda stage, name: root / ("candidates.json" if stage == "discover" else "entry.json"),
        )
        out.mkdir(parents=True)
        said = triage.Triage().run(context, out, ITEMS)
    outcomes = {item: [one.status, one.reason, one.outputs, one.facts] for item, one in said.items()}
    state.write_json(out / "outcomes.json", outcomes)


def files(out):
    return {path.relative_to(out).as_posix(): path.read_bytes() for path in out.rglob("*") if path.is_file()}


def test_five_gives_the_same_bytes_from_the_same_inputs(tmp_path):
    if not (candidates.CHECK / "check.py").is_file():
        pytest.skip("this checkout does not have discover/campaign/check, which the tree is read with")
    for needed in ("torch", "pydantic"):  # the tree's contracts are imported
        pytest.importorskip(needed)
    inputs(tmp_path / "in")
    made = []
    # two attempts, in two directories, by programs whose sets and dictionaries hash differently
    for attempt, seed in (("attempt-1", "1"), ("attempt-2", "2")):
        out = tmp_path / attempt
        command = [sys.executable, "-B", str(Path(__file__).resolve()), str(tmp_path / "in"), str(out)]
        subprocess.run(command, check=True, env=os.environ | {"PYTHONHASHSEED": seed}, timeout=600)
        made.append(files(out))
    first, second = made
    assert first["decode-Q1.json"] and first["targets/decode-q1/case.json"]
    assert (
        json.loads(first["decode-Q2.kernels.json"])["points"]
        and len(json.loads(first["decode-Q2.json"])["points"]) > 1
    )
    assert any(name.startswith("decode-Q2.points/") for name in first)
    assert sorted(first) == sorted(second)
    assert [name for name in sorted(first) if first[name] != second[name]] == []


if __name__ == "__main__":
    five(Path(sys.argv[1]), Path(sys.argv[2]))

"""From the calls AKLR recorded of a checked patch to a kernel campaign that can be started: nothing runs on a GPU.

    VENV/bin/python target.py --repo REPO --base REV --calls DIR --out NEW_DIR

``--calls`` holds what `verify.py --calls` took. VENV has AKLR's dependencies with a CPU torch. For each contract:
``aklr export`` writes the schema of the Points that no committed schema serves, a committed kernel is chosen to start
from where one is close enough, and the campaign's own plan step is asked whether it takes the target. OUT gets the
schema files, targets.json and report.json. The records come from code the patch ran, so what reads them runs apart
(sandbox.apart): it reads the tree and the records and writes its own output.

A kernel to start from computes the same thing in the same way: contract, attributes, the dtype and rank of every input
and output, axes, layouts and device architecture are all the same. Its sizes are within PER_AXIS on each axis and IN_ALL
over all of them. Where there is none, the report says why each candidate was left, and the target goes without one only
where the campaign's plan step takes it so.
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from discover import sandbox

SCENARIO = "harness/automations/shepherd/scripts/kernel/kernel_scenario.py"
STARTS = ("flydsl", "triton")  # language directories whose kernels forge_task can start from
ENTRY = "kernel.py::run"
# |log2| of the ratio of two sizes: a factor of two on an axis, and a factor of four over all of them
PER_AXIS, IN_ALL = 1.0, 2.0


def confined(command, reads, out, tree, **env):
    """sandbox.apart of one of the tree's own programs, ``command(made)`` writing below ``made``."""
    # packages a .pth file or the environment adds from elsewhere, besides the interpreter's own prefix
    packages = [p for p in sys.path if p.endswith("-packages") and not p.startswith(sandbox.SYSTEM)]
    return sandbox.apart(
        command, [*reads, *packages], out, 900, {"PYTHONPATH": str(tree), "OMP_NUM_THREADS": "2", **env}
    )


def below(directory, name):
    """``directory/name`` where that is a file of its own below ``directory``: a name comes from a confined program."""
    path = directory / name
    if Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink() or not path.is_file():
        raise SystemExit(f"aklr export named {name!r}, which is no file it wrote")
    return path


def export(tree, calls, into, language):
    """[(path below ``into``, schema)] that `aklr export` adds for ``calls``, and what it said."""
    command = [sys.executable, "-B", "-m", "aklr", "export", "--from", str(calls), "--language", language]
    done = confined(lambda made: [*command, "--to", str(made)], [tree, calls], into, tree)
    if done.returncode:
        raise SystemExit(f"aklr export refused the calls: {done.stderr[-600:]}")
    added = [line.split()[1] for line in done.stdout.splitlines() if line.startswith("added ")]
    return [(name, json.loads(below(into, name).read_text())) for name in added], done.stdout


def committed(tree, contract):
    """{path: schema} of every committed schema of ``contract`` in the tree."""
    found = {}
    for path in sorted((tree / "aklr/plugins").rglob("impls/*/*/*.json")):
        schema = json.loads(path.read_text())
        if schema.get("contract_id") == contract:
            found[path] = schema
    return found


def sizes(schema, name):
    """The sizes the schema says of the axis ``name``: those of its workloads, else the axis's own."""
    held = [w["axes"][name] for w in schema["workloads"] if name in w["axes"]]
    value = schema["axes"].get(name, {}).get("value")
    return held or ([] if value is None else [value])


def distances(new, old):
    """{axis: |log2| from the size of ``new`` farthest from any of ``old`` to its nearest one}, None where one side says no
    size."""
    out = {}
    for name in new["axes"]:
        mine, theirs = sizes(new, name), sizes(old, name)
        out[name] = max(min(abs(math.log2(a / b)) for b in theirs) for a in mine) if mine and theirs else None
    return out


def computes(schema):
    """What makes two kernels two algorithms rather than one at two sizes."""

    def tensors(side):
        return {
            name: (spec.get("dtype"), None if spec.get("shape") is None else len(spec["shape"]))
            for name, spec in schema[side].items()
        }

    return {
        "contract": schema["contract_id"],
        "attributes": schema.get("attrs") or {},
        "inputs": tensors("inputs"),
        "outputs": tensors("outputs"),
        "axes": sorted(schema["axes"]),
    }


def left_because(new, old):
    """Why the committed schema ``old`` is no start for ``new``, or None."""
    kernel = old["kernel"]
    if not kernel["sources"] or kernel["entry_point"] != ENTRY or kernel["language"] not in STARTS:
        return "no kernel that forge_task can call"
    mine, theirs = computes(new), computes(old)
    if apart := [part for part in mine if mine[part] != theirs[part]]:
        return f"another algorithm: {', '.join(apart)}"
    layouts = lambda schema: set((schema.get("layout_variants") or {}).get("by_name") or {})
    if not layouts(new) <= layouts(old):
        return "another algorithm: layouts"
    if not {t["arch"] for t in new["kernel"]["targets"]} <= {t["arch"] for t in kernel["targets"]}:
        return "another algorithm: device architecture"
    far = distances(new, old)
    if unsaid := sorted(name for name, d in far.items() if d is None):
        return f"the sizes of {', '.join(unsaid)} are not said"
    if wide := sorted(name for name, d in far.items() if d > PER_AXIS):
        return f"too far: {', '.join(wide)} by more than a factor of {2**PER_AXIS:g}"
    if sum(far.values()) > IN_ALL:
        return f"too far: the sizes by a factor of more than {2**IN_ALL:g} over all axes"
    return None


def start_for(tree, new):
    """(the committed kernel to start the schema ``new`` from or None, what was considered). Of those that are close
    enough, one for the same hardware first, then the nearest sizes."""
    hardware = {(t["arch"], t.get("hardware")) for t in new["kernel"]["targets"]}
    found, left = [], {}
    for path, old in committed(tree, new["contract_id"]).items():
        where = str(path.relative_to(tree))
        if why := left_because(new, old):
            left[where] = why
            continue
        elsewhere = not hardware & {(t["arch"], t.get("hardware")) for t in old["kernel"]["targets"]}
        found.append((elsewhere, sum(distances(new, old).values()), where, old["kernel"]["language"]))
    said = {"close_enough": len(found), "left": left}
    return (min(found) if found else None), said


def plan(tree, out, target, sha):
    """What the campaign's plan step says of one target, run as its workflow runs it."""
    said = {"targets": json.dumps([target]), "issue": "", "then": "", "branch": ""}
    work = out / f"plan-{sum(1 for _ in out.glob('plan-*')) + 1}"
    script = 'mkdir -p "$1" && cd "$1" && GITHUB_OUTPUT="$1/output" exec "$2" -B "$3" plan'
    done = confined(
        lambda made: ["/bin/sh", "-c", script, "plan", str(made), sys.executable, str(tree / SCENARIO)],
        [tree],
        work,
        tree,
        INPUTS=json.dumps(said),
        GITHUB_SHA=sha,
        CODE_UNDER_WORK=str(tree),
    )
    if done.returncode:
        return {"taken": False, "why": (done.stderr or done.stdout).strip()[-400:]}
    return {"taken": True, "why": "", "planned": json.loads(below(work, "plan.json").read_text())["targets"]}


def layout_faults(tree, out, name):
    command = [sys.executable, "-B", "-m", "aklr", "export", "check"]
    done = confined(lambda made: command, [tree], out / name, tree)
    return sorted(done.stderr.splitlines()) if done.returncode else []


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("repo", "base", "calls", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    out, calls = Path(args.out).resolve(), Path(args.calls).resolve()
    out.mkdir(parents=True)
    recorded = sorted(calls.glob("calls.*.jsonl"))
    if linked := [path.name for path in recorded if path.is_symlink()]:
        raise SystemExit(f"{linked[0]} is a link: the records of a check are files of their own")
    git = ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "-C", args.repo]
    sha = subprocess.run(
        [*git, "rev-parse", args.base], check=True, capture_output=True, text=True
    ).stdout.strip()
    tree = out / "tree"
    tree.mkdir()
    archive = subprocess.run([*git, "archive", "--format=tar", sha], check=True, capture_output=True)
    subprocess.run(["tar", "-xf", "-", "-C", tree], input=archive.stdout, check=True)
    before = layout_faults(tree, out, "faults-before")

    records = [json.loads(line) for path in recorded for line in path.read_text().splitlines()]
    report = {"base": sha, "recorded_calls": len(records), "targets": [], "no_target": []}
    # a first export in any language names the ops and schemas; each is then exported in its starting kernel's language
    drafts, report["export"] = export(tree, calls, out / "draft", STARTS[0])
    if not drafts:
        report["no_target"].append("every recorded Point is served by a committed schema already")
    for name, draft in drafts:
        found, considered = start_for(tree, draft)
        _, far, start, language = found or (None, None, None, STARTS[0])
        into = out / f"schemas-{language}"
        if into.exists():
            shutil.rmtree(into)
        made, _ = export(tree, calls, into, language)
        ((path, schema),) = [
            (p, s) for p, s in made if s["contract_id"] == draft["contract_id"] and s["name"] == draft["name"]
        ]
        # the plugin directory of the op, which `aklr export` leaves out of the path
        (home,) = {p.parents[3] for p in committed(tree, schema["contract_id"])}
        placed = home / Path(path).relative_to(Path(path).parts[0])
        placed.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(below(into, path), placed)
        target = {
            "id": re.sub(r"[^a-z0-9_-]+", "-", schema["name"].lower())[:64],
            "schema": str(placed.relative_to(tree)),
            "backend": language,
            "ranks": 1,
        }
        without = plan(tree, out, target, sha)
        entry = {
            "workloads": [w["axes"] for w in schema["workloads"]],
            "start": considered,
            # the gate has to be able to say no: most schemas cannot start without a kernel to start from
            "plan_without_starting_kernel": without,
        }
        if found is None:
            if not without["taken"]:
                placed.unlink()
                report["no_target"].append(
                    {
                        "schema": name,
                        "why": "no committed kernel is close enough to start from, and the campaign does "
                        f"not take this one without: {without['why']}",
                        "left": considered["left"],
                    }
                )
                continue
            entry |= {"target": target, "plan": without}
        else:
            target["starting_kernel"] = start
            considered["log2_distance"] = round(far, 3)
            entry |= {"target": target, "plan": plan(tree, out, target, sha)}
        report["targets"].append(entry)
    report["new_layout_faults"] = sorted(set(layout_faults(tree, out, "faults-after")) - set(before))
    (out / "targets.json").write_text(json.dumps([t["target"] for t in report["targets"]], indent=1) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    ready = (
        bool(report["targets"])
        and not report["new_layout_faults"]
        and not report["no_target"]
        and all(t["plan"]["taken"] for t in report["targets"])
    )
    print(
        json.dumps(
            {
                "ready": ready,
                "targets": [t["target"] for t in report["targets"]],
                "no_target": report["no_target"],
                "new_layout_faults": report["new_layout_faults"],
            },
            indent=1,
        )
    )
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())

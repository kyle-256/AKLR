# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Measure what candidates.py listed, on one GPU.

    measure.py freeze --list measure.json --tree AKLR --out PLAN_DIR [--launches SITE.json]...
    measure.py seal --plan PLAN_DIR --native CHECK_LOG --tree AKLR --image REF@sha256:HEX
    measure.py run --plan PLAN_DIR --tree AKLR --image REF@sha256:HEX --out NEW_DIR [--device N]

``freeze`` and ``seal`` run off the card. ``freeze`` writes what will be judged and how: the points, their schema files
with digests, the seeds and the rules. ``seal`` adds what discover.patch.baseline_check said of each entry without a
card, one ``FACTS {schema, axes, said}`` line a size, the version of that check, and what the card has to run: the
AITER and the commit of --tree, and the image. An entry the check did not find the same is left out. ``run`` judges by
that file alone and changes nothing of it; where the AITER, the tree, the image or the check is another one, it measures
nothing.

Where the sample names no operator for some launches of a call site, the check cannot say either way. Its launches can,
where --launches gives them (launches.py): on the card one graph capture of the Baseline has to record the same kernels,
in name, grid, block, count and order. Such an entry is sealed where the card-less check says "unchecked" and is
"same_by_kernels" on the card, or it is not measured. A call site whose launches are given has to match them even where
the check says "same".

A contract's Baseline has to run what the sample ran (another implementation says nothing about the engine's). The card
asks the same check first, of every entry at every size, and an entry that is not the same at one of them is not
measured; what was found of each is in NEW_DIR/verdicts.json before the first is measured. Each of the others goes
through two steps and stops at the first it does not pass: the errors of both against one reference
(compare.py), and AKLR's own validation of the schema file, which measures speed and accuracy. A point may have
several kernels to choose from: at each size the fastest of those that pass is the one suggested. Nothing is
written into --tree: the schema files suggested are under NEW_DIR/accepted, each named by its result under
"accepted" with the sizes it won, and are suggestions for a person. What
the service gains takes a comparison of the service with and without them, which this does not do.
"""

import argparse
import collections
import hashlib
import json
import re
import shutil
import subprocess
import sys
import traceback
from importlib.metadata import distribution
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))

from discover.patch import baseline_check  # noqa: E402
from discover.supplement import compare, launches  # noqa: E402

CHECK_FILE = Path(baseline_check.__file__)
LAUNCHES_FILE = Path(launches.__file__)
# what the Baseline check may say of an entry that is measured
SAME = ("same", "same_by_kernels")
SEEDS = [0, 1, 2, 3, 4]
# why an entry is not suggested: a number above the native kernel's, or not faster by enough, or the Baseline is not what
# the sample ran, or a step did not give its numbers, or another kernel of the same point is faster at every size
FAILED = ("error", "speed", "baseline", "did_not_run", "outrun")
# what a validation writes into a row of a schema file
MEASURED = ("accuracy", "speedup", "microseconds")
RULES = [
    "an entry is measured only where the Baseline check says same of its contract at every size, without a card and "
    "again on it",
    "where a call site's launches are given, a graph capture of the Baseline on the card records the same ones; an "
    "entry that the check cannot decide without them is measured only so",
    "nothing is measured where the AITER, the tree, the image or the check is not the one the plan was sealed with",
    "both kernels run on the inputs of the fixed seeds; errors are pooled over them",
    "no metric of no output of the new kernel is above the native kernel's",
    "where the new kernel comes from a coarser input dtype, rounding that input to it changes outputs and errors",
    "AKLR's validation passes accuracy and reaches its least speedup at every listed size",
    "where several kernels of one point pass at a size, only the fastest of them is suggested for it",
    "of the kernels of other sizes at a point, as many as the list says are measured, in the order it ranked them; one "
    "that the Baseline check or the kernel's own code would not take is passed over",
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(tree, *words):
    """What git says of the checkout at ``tree``, or None where it cannot say."""
    done = subprocess.run(["git", "-C", str(tree), *words], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def coarser(differs):
    """[(input, dtype)] of the differences where the kernel comes from a dtype coarser than the point's."""
    out = []
    for said in differs:
        name, _, change = said.partition(": ")
        old, _, new = change.partition(" -> ")
        if compare.finer(new, old):
            out.append([name, old])
    return out


def point_of(row):
    """What the kernels of one point have in common, the variable axes apart: those sizes are each entry's rows."""
    pinned = {k: v for k, v in row["axes"].items() if k not in row["var_axes"]}
    said = [row["contract"], row["dtypes"], row["attrs"], row["layout"], pinned]
    return json.dumps(said, sort_keys=True)


def entries_of(listed, list_dir, tree):
    """(entry, the schema file it judges) for every row of measure.json that has one."""
    for row in listed["try"]:
        if "schema" not in row:
            continue
        yield (
            {
                "tier": "try",
                "contract": row["contract"],
                "schema": row["schema"],
                "rows": [{k: v for k, v in one.items() if k in row["var_axes"]} for one in row["rows"]],
                "coarser": coarser(row["differs"]),
                "differs": row["differs"],
                "from": row["from"],
                "native": row["native"],
                "point": point_of(row),
            }
            | {name: row[name] for name in ("rank", "keep") if name in row},
            list_dir / "schemas" / row["schema"],
        )
    for row in listed["measure"]:
        for schema in row["schemas"]:
            yield (
                {
                    "tier": "measure",
                    "contract": row["contract"],
                    "schema": schema,
                    "rows": [{k: v for k, v in row["axes"].items() if k in row["var_axes"]}],
                    "coarser": [],
                    "differs": [],
                    "from": schema,
                    "native": row["native"],
                    "point": point_of(row),
                },
                tree / schema,
            )


def site_of(entry, axes):
    """The sample's launches at the entry's call site at these sizes, or None where the plan holds none."""
    for site in entry.get("sites") or []:
        if site["axes"] == axes:
            return site["launches"]
    return None


def add_sites(entries, files):
    """Puts the launches of each file on the entries of its contract that have its sizes."""
    for path in files:
        site = json.loads(Path(path).read_text())
        if not (site.get("launches") and isinstance(site.get("axes"), dict) and site.get("contract")):
            raise SystemExit(f"{path} does not hold a contract, its sizes and the launches of a call site")
        holding = [e for e in entries if e["contract"] == site["contract"] and site["axes"] in e["rows"]]
        if not holding:
            raise SystemExit(f"{path}: no listed entry of {site['contract']} has the sizes {site['axes']}")
        for entry in holding:
            if site_of(entry, site["axes"]) is not None:
                raise SystemExit(f"{path}: {entry['schema']} has launches at {site['axes']} already")
            entry.setdefault("sites", []).append({k: site[k] for k in ("axes", "launches")})


def freeze(listed_path, tree, out, sites=()):
    listed_path = Path(listed_path).resolve()
    listed = json.loads(listed_path.read_text())
    out.mkdir(parents=True)
    entries = {}
    for entry, source in entries_of(listed, listed_path.parent, tree):
        held = out / "schemas" / entry["schema"]
        held.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, held)
        entry["sha256"] = digest(held)
        # one schema file holds several sizes: they are judged together
        if (known := entries.get(entry["schema"])) is None:
            entries[entry["schema"]] = entry
        else:
            known["rows"] += [r for r in entry["rows"] if r not in known["rows"]]
    add_sites(list(entries.values()), sites)
    plan = {
        "list_sha256": digest(listed_path),
        "seeds": SEEDS,
        "rules": RULES,
        "entries": list(entries.values()),
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    return plan


def stood_by(entries):
    """The schema files that are not measured because their point has its count of kernels without them: of the kernels
    of other sizes, the first ``keep`` in the order they were ranked. The rest stood by for one that is not measured."""
    taken, behind = collections.Counter(), set()
    for entry in sorted((e for e in entries if "rank" in e), key=lambda e: e["rank"]):
        if taken[entry["point"]] == entry["keep"]:
            behind.add(entry["schema"])
        else:
            taken[entry["point"]] += 1
    return behind


def seal(plan_dir, native_log, tree, image):
    """Adds to the plan what the card-less check said, which check that was and what the card has to run; returns the
    digest of the sealed plan. An entry is left out unless at every size the check said same, or could not say where the
    call site's launches are there to be asked on the card; where its kernel's own code refuses one of its sizes; and
    where its point has enough kernels ranked before it."""
    plan = json.loads((plan_dir / "plan.json").read_text())
    if "check" in plan:
        raise SystemExit("the plan is sealed already")
    if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image):
        raise SystemExit("--image has to name the image by its digest")
    commit = git(tree, "rev-parse", "HEAD")
    if commit is None or git(tree, "status", "--porcelain", "--untracked-files=no") != "":
        raise SystemExit(
            "--tree has to be a checkout without changes of its own: its commit is what is recorded"
        )
    environment = {
        "aiter": json.loads((tree / "stack.json").read_text())["aiter"],
        "tree": commit,
        "image": image,
    }
    said, refused = {}, {}
    for line in Path(native_log).read_text().splitlines():
        if line.startswith("FACTS "):
            one = json.loads(line.removeprefix("FACTS "))
            key = one["schema"], json.dumps(one["axes"], sort_keys=True)
            said[key] = one["said"]
            if why := one.get("refuses"):
                refused.setdefault(one["schema"], []).append(f"its kernel refuses {one['axes']}: {why}")
    kept, left = [], []
    for entry in plan["entries"]:
        found = [said.get((entry["schema"], json.dumps(axes, sort_keys=True))) for axes in entry["rows"]]
        others = [
            one
            for one, axes in zip(found, entry["rows"], strict=True)
            if not one
            or not (
                one.get("status") == "same"
                or (one.get("status") == "unchecked" and site_of(entry, axes) is not None)
            )
        ]
        why = {f"{one['status']}: {one.get('why', '')}" if one else "not checked" for one in others}
        why |= set(refused.get(entry["schema"], ()))
        if not why:
            kept.append(entry)
            continue
        left.append({"contract": entry["contract"], "schema": entry["schema"], "why": sorted(why)})
    behind = stood_by(kept)
    for entry in kept:
        if entry["schema"] in behind:
            why = [f"not needed: {entry['keep']} kernels ranked before it are measured at its point"]
            left.append({"contract": entry["contract"], "schema": entry["schema"], "why": why})
    kept = [entry for entry in kept if entry["schema"] not in behind]
    if not kept:
        raise SystemExit("no entry's Baseline was found to run what the sample ran: no card is needed")
    check = {
        "baseline_check_sha256": digest(CHECK_FILE),
        "launches_sha256": digest(LAUNCHES_FILE),
        "said_sha256": digest(native_log),
    }
    plan |= {"entries": kept, "left_out": left, "check": check, "environment": environment}
    (plan_dir / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    return digest(plan_dir / "plan.json")


class Card:
    """The steps of one entry on a GPU, in a scratch copy of the tree."""

    def __init__(self, tree, plan_dir, out, device, seeds, image):
        self.root, self.out, self.device, self.seeds = out / "tree", out, device, seeds
        self.source, self.image = tree, image
        self.profiles = 0  # the captures taken, each in a file of its own
        shutil.copytree(tree, self.root, ignore=shutil.ignore_patterns(".git", "__pycache__"), symlinks=True)
        git = ["git", "-C", str(self.root), "-c", "user.name=measure", "-c", "user.email=measure@localhost"]
        # the validation takes its schema files from a repository
        for command in (["init", "-q"], ["add", "-A", "-f"], ["commit", "-qm", "the tree as measured"]):
            subprocess.run([*git, *command], check=True)
        shutil.copytree(plan_dir / "schemas", self.root, dirs_exist_ok=True)
        baseline_check.open_routed()  # before anything imports AITER
        sys.path.insert(0, str(self.root))

    def environment(self):
        """The AITER that is installed and the commit of the tree. The image cannot be asked from inside it: it is the
        one the caller says the machine was asked for."""
        try:
            aiter = json.loads(distribution("amd-aiter").read_text("direct_url.json"))["vcs_info"][
                "commit_id"
            ]
        except Exception as error:  # what cannot be read is not what was sealed
            aiter = f"unreadable: {type(error).__name__}"
        return {"aiter": aiter, "tree": git(self.source, "rev-parse", "HEAD"), "image": self.image}

    def baseline_call(self, entry, axes):
        """The contract of an entry, and the arguments of one call of it at these sizes on the card."""
        from aklr.core.contract.registry import ContractRegistry
        from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
        from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

        path = self.root / entry["schema"]
        schema = ContractRegistry.default().parse_schema(path.read_bytes(), str(path))
        contract = ContractRegistry.default().get(schema.contract_id)
        built = BuiltKernel.build(schema, f"cuda:{self.device}")
        workload = ContractWorkload.of(schema, axes)
        inputs = workload.draw(f"compare {self.seeds[0]}", f"cuda:{self.device}")
        return contract, built.call(inputs, axes)

    def native(self, entry, axes):
        """What the Baseline check says of the contract against what the sample launched, at one size."""
        contract, call = self.baseline_call(entry, axes)
        said = baseline_check.baseline_check(contract, call, entry["native"])
        site = site_of(entry, axes)
        if site is None or said["status"] == "differs":
            return said
        import torch

        torch.cuda.set_device(self.device)
        self.profiles += 1
        trace = self.out / f"baseline-capture-{self.profiles}.json"
        launched = launches.recorded(lambda: contract.baseline.baseline(**call), trace)
        return by_launches(said, site, launched)

    def errors(self, entry, axes):
        path = self.root / entry["schema"]
        return compare.on_card(path, axes, f"cuda:{self.device}", self.seeds, entry["coarser"])

    def validate(self, entry, index):
        """{size: (accuracy, speedup, microseconds)} as AKLR's validation measured the schema file, and the file."""
        report = self.out / "validate" / str(index)
        command = [sys.executable, "-m", "aklr", "validate", entry["schema"], "--validators", "bench"]
        command += ["--devices", str(self.device), "--out", str(report)]
        with open(self.out / f"validate-{index}.log", "w") as log:
            code = subprocess.run(command, cwd=self.root, stdout=log, stderr=subprocess.STDOUT).returncode
        written = report / "schemas" / entry["schema"]
        if not written.is_file():
            return {"exit_code": code, "workloads": []}, None
        workloads = json.loads(written.read_text())["workloads"]
        return {"exit_code": code, "workloads": workloads}, written


def by_launches(said, site, launched):
    """What the check's answer is worth once the Baseline's launches were held to the call site's: the launches decide
    where the check could not say, and take away its "same" where they are not the sample's."""
    same, why = launches.match(site, launched)
    status = {"same": "same", "unchecked": "same_by_kernels"}.get(said["status"]) if same else None
    joined = " | ".join(part for part in (said.get("why"), f"launches: {why}") if part)
    return said | {"status": status or "unchecked", "why": joined, "launched": launched}


def described(entry, native):
    """What every result says of its entry, measured or not."""
    return {k: entry[k] for k in ("tier", "contract", "schema", "rows", "from", "differs")} | {
        "native_check": native
    }


def of_these_rows(frozen, written, rows):
    """The text of the frozen schema file with what the validation measured of ``rows``, and of no other row. The
    validation measures every row of a file again: a row whose errors were not compared here is not to change what it
    serves."""
    held, measured = json.loads(frozen.read_text()), json.loads(written.read_text())
    said = {json.dumps([w["axes"], w.get("scalars")], sort_keys=True): w for w in measured["workloads"]}
    for workload in held["workloads"]:
        if workload["axes"] not in rows:
            continue
        found = said[json.dumps([workload["axes"], workload.get("scalars")], sort_keys=True)]
        for name in MEASURED:
            workload.pop(name, None)
        workload |= {name: found[name] for name in MEASURED if name in found}
    return json.dumps(held, indent=2, ensure_ascii=False) + "\n"


def raised_at(error):
    """Where an error was raised, by file name: of a kernel's own assert that line is often all there is to read."""
    frames = traceback.extract_tb(error.__traceback__)
    if not frames:
        return ""
    return f" at {Path(frames[-1].filename).name}:{frames[-1].lineno} ({(frames[-1].line or '')[:200]})"


def judge(entry, index, steps, least, native):
    """One entry's result: what each step said, and why it is not suggested where it is not: in words under "why", and
    as one of FAILED under "failed"."""
    said = described(entry, native)

    def stop(why, failed):
        return said | {"suggested": False, "failed": failed, "why": why}, None

    # every size's errors and then the speed are taken before anything is judged: a refused kernel's numbers are
    # what says how far off it is
    refused = []
    try:
        said["errors"] = []
        for axes in entry["rows"]:
            found = steps.errors(entry, axes)
            said["errors"].append({"axes": axes} | found)
            if found["worse"]:
                refused.append(f"less exact than native at {axes}: {'; '.join(found['worse'][:4])}")
            if unread := sorted(n for n, p in found["proofs"].items() if not p["passed"]):
                refused.append(f"nothing shows that the kernel reads the finer dtype of {', '.join(unread)}")
        said["speed"], written = steps.validate(entry, index)
    except Exception as error:  # one entry that cannot run does not take the card's other entries with it
        why = "; ".join([*refused, f"{type(error).__name__}{raised_at(error)}: {str(error)[:400]}"])
        return stop(why, "error" if refused else "did_not_run")
    if refused:
        return stop("; ".join(refused), "error")
    measured = said["speed"]["workloads"]
    short = [
        w["axes"]
        for w in measured
        if w["axes"] in entry["rows"] and (w.get("accuracy") != "passed" or (w.get("speedup") or 0) < least)
    ]
    missing = [axes for axes in entry["rows"] if axes not in [w["axes"] for w in measured]]
    if short or missing:
        rows = [w for w in measured if w["axes"] in entry["rows"]]
        if any(w.get("accuracy") == "failed" for w in rows):
            failed = "error"
        elif missing or any(w.get("accuracy") != "passed" or not w.get("speedup") for w in rows):
            failed = "did_not_run"
        else:
            failed = "speed"
        return stop(f"not passing or below {least}x at {short + missing}", failed)
    return said | {"suggested": True, "failed": "", "why": ""}, written


def note(results):
    """The results for a person: errors and speed apart, nothing about what the service would gain."""
    lines = ["# Measured candidates", "", "| Contract | Sizes | Kernel from | Result |", "|---|---|---|---|"]
    for one in results:
        sizes = ", ".join(str(list(axes.values())) for axes in one["rows"])
        # a reason is one cell of the table, whatever an error message holds
        why = " ".join(one["why"].split()).replace("|", "/")
        result = why
        if one["suggested"]:
            result = f"can be suggested; {why}" if why else "can be suggested"
        lines.append(
            f"| {one['contract']} | {sizes} | {one['from'].rsplit('/', 1)[-1]} {one['differs']} | {result} |"
        )
    lines += ["", "## Errors against the reference, pooled over the seeds (native / this kernel)", ""]
    for one in results:
        for found in one.get("errors") or []:
            said = [
                f"{metric} {name} {sides['native'][name]:.3g} / {sides['aklr'][name]:.3g}"
                for metric, sides in found["errors"].items()
                for name in sides["aklr"]
                if name in sides["native"]
            ]
            lines.append(f"- {one['contract']} {found['axes']}: {'; '.join(said)}")
    lines += ["", "## Speed against the Baseline, as `aklr validate` measured it", ""]
    for one in results:
        for w in (one.get("speed") or {}).get("workloads") or []:
            if w["axes"] in one["rows"]:
                lines.append(
                    f"- {one['contract']} {w['axes']}: {w.get('speedup')}x, {w.get('microseconds')} us"
                )
    lines += ["", "A comparison of the service with and without these points is still to be run.", ""]
    return "\n".join(lines)


def checked_on_card(plan, steps):
    """What the Baseline check says on the card of every entry at every size."""
    found = []
    for entry in plan["entries"]:
        for axes in entry["rows"]:
            try:
                said = steps.native(entry, axes)
            except Exception as error:  # one that cannot be asked is not the same
                said = {"status": "unchecked", "why": f"{type(error).__name__}: {str(error)[:400]}"}
            found.append({"schema": entry["schema"], "axes": axes, "said": said})
    return found


def verdicts_of(plan, native):
    """Whether each entry is measured, and why one is not: said before anything is measured."""
    verdicts = []
    for entry in plan["entries"]:
        others = [
            f"at {one['axes']}: {one['said'].get('status')}, {one['said'].get('why', '')}"
            for one in native
            if one["schema"] == entry["schema"] and one["said"].get("status") not in SAME
        ]
        why = (
            f"not measured, on the card the Baseline check does not say same {'; '.join(others)}"
            if others
            else ""
        )
        verdicts.append(
            {k: entry[k] for k in ("contract", "schema", "rows")} | {"measure": not others, "why": why}
        )
    return verdicts


def speedup_at(result, axes):
    return max(w["speedup"] for w in result["speed"]["workloads"] if w["axes"] == axes)


def choose(plan_dir, out, judged):
    """One kernel a point and size: of the entries that passed there, the fastest. ``judged``: (entry, result, the file
    the validation wrote) of those that passed so far. A result that won a size names under "accepted" its file below
    accepted/, which holds the new numbers of the sizes it won and of no other row; one that won none is not suggested.
    Either way its own numbers stay in the result."""
    best = {}
    for entry, result, _ in judged:
        for axes in entry["rows"]:
            key = entry["point"], json.dumps(axes, sort_keys=True)
            if key not in best or speedup_at(result, axes) > speedup_at(best[key][1], axes):
                best[key] = entry["schema"], result
    for entry, result, written in judged:
        name, won, lost = entry["schema"], [], []
        for axes in entry["rows"]:
            winner, theirs = best[entry["point"], json.dumps(axes, sort_keys=True)]
            if winner == name:
                won.append(axes)
            else:
                said = f"{speedup_at(theirs, axes)}x against {speedup_at(result, axes)}x"
                lost.append(f"at {axes} {winner} is faster: {said}")
        accepted = out / "accepted" / name
        result.pop("accepted", None)
        result |= {"suggested": bool(won), "failed": "" if won else "outrun", "why": "; ".join(lost)}
        if not won:
            accepted.unlink(missing_ok=True)
            continue
        accepted.parent.mkdir(parents=True, exist_ok=True)
        accepted.write_text(of_these_rows(plan_dir / "schemas" / name, written, won), encoding="utf-8")
        # the file under accepted/, where it goes in the tree, what it holds and the sizes it is suggested for: only
        # these files are to be copied
        result["accepted"] = {"file": name, "tree": name, "sha256": digest(accepted), "rows": won}


def run(plan_dir, out, steps, least):
    plan = json.loads((plan_dir / "plan.json").read_text())
    if "check" not in plan:
        raise SystemExit("the plan is not sealed: it holds no card-less check")
    for name, path in (("baseline_check_sha256", CHECK_FILE), ("launches_sha256", LAUNCHES_FILE)):
        if digest(path) != plan["check"][name]:
            raise SystemExit("the Baseline check here is not the version the plan was sealed with")
    for entry in plan["entries"]:
        if digest(plan_dir / "schemas" / entry["schema"]) != entry["sha256"]:
            raise SystemExit(f"{entry['schema']} is not the file the plan was frozen with")
    here = steps.environment()
    (out / "environment.json").write_text(
        json.dumps({"plan": plan["environment"], "here": here}, indent=1) + "\n"
    )
    if others := [
        f"{name}: {here.get(name)} here, {sealed} in the plan"
        for name, sealed in plan["environment"].items()
        if here.get(name) != sealed
    ]:
        raise SystemExit("\n".join(["not what the plan was sealed for: nothing is measured", *others]))
    native = checked_on_card(plan, steps)
    (out / "native.json").write_text(json.dumps(native, indent=1) + "\n")
    verdicts = verdicts_of(plan, native)
    (out / "verdicts.json").write_text(json.dumps(verdicts, indent=1) + "\n")
    results, judged = [], []
    for index, (entry, verdict) in enumerate(zip(plan["entries"], verdicts, strict=True)):
        said = [one for one in native if one["schema"] == entry["schema"]]
        if verdict["measure"]:
            result, written = judge(entry, index, steps, least, said)
        else:
            not_same = {"suggested": False, "failed": "baseline", "why": verdict["why"]}
            result, written = described(entry, said) | not_same, None
        results.append(result)
        if written is not None:
            judged.append((entry, result, written))
        choose(plan_dir, out, judged)
        # written after every entry: a job that is cut off keeps what it judged
        (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
        (out / "note.md").write_text(note(results))
    if not any(verdict["measure"] for verdict in verdicts):
        whys = [verdict["why"] for verdict in verdicts[:8]]
        raise SystemExit("\n".join(["no entry is the same on the card: nothing is measured", *whys]))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=("freeze", "seal", "run"))
    parser.add_argument("--list")
    parser.add_argument(
        "--launches",
        action="append",
        default=[],
        help="the launches of a call site, as launches.py wrote them (freeze)",
    )
    parser.add_argument("--plan")
    parser.add_argument("--native", help="the card-less check's FACTS lines (seal)")
    parser.add_argument("--tree")
    parser.add_argument("--image", help="the image of the card's machine, by digest (seal, run)")
    parser.add_argument("--out")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    needs = {
        "freeze": ("list", "tree", "out"),
        "seal": ("plan", "native", "tree", "image"),
        "run": ("plan", "tree", "image", "out"),
    }
    if missing := [f"--{name}" for name in needs[args.step] if not getattr(args, name)]:
        parser.error(f"{args.step} needs {', '.join(missing)}")
    if args.step == "seal":
        number = seal(Path(args.plan).resolve(), Path(args.native), Path(args.tree).resolve(), args.image)
        print(f"sealed; freeze number {number}")
        return
    tree, out = Path(args.tree).resolve(), Path(args.out).resolve()
    if args.step == "freeze":
        plan = freeze(args.list, tree, out, args.launches)
        print(f"{len(plan['entries'])} schema files to judge, frozen in {out}")
        return
    plan_dir = Path(args.plan).resolve()
    out.mkdir(parents=True)
    seeds = json.loads((plan_dir / "plan.json").read_text())["seeds"]
    card = Card(tree, plan_dir, out, args.device, seeds, args.image)
    from aklr.core.platform.env import DEFAULT_MIN_SPEEDUP

    results = run(plan_dir, out, card, DEFAULT_MIN_SPEEDUP)
    print(f"{sum(r['suggested'] for r in results)} of {len(results)} can be suggested; see {out / 'note.md'}")


if __name__ == "__main__":
    main()

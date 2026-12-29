"""From one sample to checked plugin patches and kernel targets, with one command and no hand in between.

    python3 chain.py --capture CAPTURE --tree AKLR --image IMAGE --out NEW_DIR
        [--aiter-stack image] [--regression] [--engine-source DIR] [--pack PACK] [--run RUN_OUT]
        [--target-python PYTHON] [--verified RECORDS] [--only ID ...] [--minutes N] [--parallel N] [--sandbox-uid UID]
        [--aiter-repo REPO] [--budget FILE] [-- arguments of run.py]

The steps: the evidence pack of the sample (evidence/pack.py, unless ``--pack`` gives one; the engine's and AITER's
sources are those the sample carries), its diagnosis (run.py, unless ``--run`` gives its output), the handoff of the questions it
confirms (handoff.py), a check that the tree's routes import in the image with the sample's AITER (no agent is
started where they do not), one agent per question writing the plugin change (write.py), the card-less check of each
change (verify.py, after calls.py where the sample does not give the call's outer arguments), and for a change whose
route is taken but that no kernel serves yet, the kernel target of the calls it recorded (target.py), with the schema
points that are missing. A kernel target does not wait for the numbers: they stay a column of their own. Nothing is pushed and
nothing runs on a GPU. AKLR is a git checkout without local changes; its HEAD is what every step reads and patches.

Every question of the diagnosis has a row in summary.md: how it ended, or where it stopped and why; the run stops
with an error where the rows and the questions do not add up.

A question ends as one of these, and summary.md keeps them apart. Wiring and numbers both have to pass: a row passes
only where its numbers column says match.
  served            the route is taken, the numbers match and a committed kernel serves the sampled call
  wired_kernel      taken, but the committed kernel there is not usable as it stands: a kernel is wanted
  wired_native      taken; the call still runs as before until a kernel is added: a kernel is wanted
  numbers_unchecked taken, a committed kernel serves it, but nothing could be compared
  wrong_numbers     taken, but what comes back differs from the engine's
  not_taken, undecided (whether it is taken could not be told), no_patch
  reason_unknown    a route declines the call and the writer could not say why it may be opened
  not_asked         handed over, and left out by --only
  not_handed_over   no patch is written for it: the row says why
"""

import argparse
import collections
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from discover import job, run
from discover.patch import calls, handoff, reads, verdict, verify, write

HERE = Path(__file__).resolve().parent
LEVELS = {
    "wired_and_served": "served",
    "wired_kernel_not_usable": "wired_kernel",
    "wired_still_native": "wired_native",
    "wired_numbers_differ": "wrong_numbers",
    "wired_numbers_unchecked": "numbers_unchecked",
    "not_taken": "not_taken",
    "undecided": "undecided",
    "nothing_written": "no_patch",
    "does_not_apply": "no_patch",
    "no_tree": "no_patch",
    "reason_unknown": "reason_unknown",
    "condition_removed": "no_patch",
    # taken beyond the sampled values: it counts only once a person has read why
    "widened_for_a_person": "for_a_person",
}
WANTS_KERNEL = ("wired_kernel", "wired_native")
# the check says this where the sample gives a method's object but not its contents: a builder makes them
NEEDS_BUILDER = "the sample gives no value for parameter"


def arguments(argv):
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        at = argv.index("--")
        argv, rest = argv[:at], argv[at + 1 :]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("capture", "tree", "image", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument(
        "--engine-source", help="the engine's installed package, where it is not the one the sample carries"
    )
    parser.add_argument("--pack", help="one built before from this sample, to start from")
    parser.add_argument(
        "--aiter-repo",
        help="a git repository of AITER: where the image holds another than the sample was served on, the check takes "
        "the sample's from it",
    )
    parser.add_argument(
        "--aiter-stack",
        choices=("stack", "image"),
        default="stack",
        help="image: the sample was served on the image's own AITER on purpose",
    )
    parser.add_argument(
        "--regression",
        action="store_true",
        help="a sample kept for regression: no admission line, no gain figure",
    )
    parser.add_argument("--run", help="the output of a run.py of this pack, to start from")
    parser.add_argument(
        "--target-python",
        default=sys.executable,
        help="a Python with AKLR's dependencies and a CPU torch, for the kernel target",
    )
    parser.add_argument("--verified", help="what a person read in both sources, for ranking and handoff only")
    parser.add_argument("--only", nargs="+", help="ids of the questions to write patches for")
    parser.add_argument("--minutes", type=int, default=40, help="of one patch writer")
    parser.add_argument(
        "--parallel", type=int, default=5, help="how many agents at once, in every step that asks a model"
    )
    parser.add_argument(
        "--sandbox-uid", type=int, help="another unprivileged user than nobody for the agents"
    )
    parser.add_argument(
        "--budget",
        help="what the diagnosis, the writers and the builders may together ask of the model (JSON)",
    )
    args = parser.parse_args(argv)
    args.rest = rest
    if not args.engine_source:
        sources = Path(args.capture) / "sources"
        framework = "vllm" if (sources / "vllm").is_dir() else "sglang"
        args.engine_source = str(sources / framework / framework)
    return args


def head_of(tree):
    """The commit of ``tree``, a checkout with nothing changed: the diagnosis reads the files, the check the commit."""
    git = ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "-C", str(tree)]
    changed = subprocess.run(
        [*git, "status", "--porcelain", "--untracked-files=no"], check=True, capture_output=True, text=True
    )
    if changed.stdout.strip():
        raise SystemExit(f"{tree} has local changes: commit them or give a clean checkout")
    return subprocess.run(
        [*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def image_fault(image):
    """What keeps ``image`` from being a serving image the check can use, or nothing."""
    missing = [
        n
        for n, there in (("rootfs/", Path.is_dir), ("config.json", Path.is_file))
        if not there(Path(image, n))
    ]
    return f"--image {image} does not hold {' and '.join(missing)}" if missing else None


def why_stopped(ran):
    """The reason a stopped diagnosis left in its record."""
    try:
        record = json.loads(Path(ran, "run_record.json").read_text())
    except (OSError, ValueError):
        return "it left no run_record.json; see its output above"
    return str(record.get("stopped") or record.get("outcome"))


def build_pack(args, out):
    """The evidence pack of the sample, built as the workflow builds it, from the sources the sample carries."""
    sources = Path(args.capture).resolve() / "sources"
    framework = "vllm" if (sources / "vllm").is_dir() else "sglang"
    entry = {
        "capture": str(Path(args.capture).resolve()),
        "tree": {"path": args.tree},
        framework: {"path": str(sources / framework)},
        "aiter": {"path": str(sources / "aiter")},
        "aiter_stack": args.aiter_stack,
        "kind": "regression" if args.regression else "",
    }
    try:
        job.pack_sample(entry, out)
    except job.Failed as error:
        raise SystemExit(f"no pack of the sample: {error.why}") from None


def sampled_aiter(capture):
    """The AITER commit the sample records that it was served on, or None."""
    try:
        return json.loads(Path(capture, "manifest.json").read_text())["aiter"]["commit"] or None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def diagnose(args, out):
    command = [sys.executable, str(HERE.parent / "run.py"), "--pack", args.pack, "--out", str(out)]
    command += ["--tree", args.tree, "--capture", args.capture]
    command += ["--rank", str(HERE.parent / "campaign/rank/rank.py")]
    command += ["--parallel", str(args.parallel)]
    if args.verified:
        command += ["--verified", args.verified]
    if args.sandbox_uid:
        command += ["--sandbox-uid", str(args.sandbox_uid)]
    if args.aiter_repo and "--aiter-repo" not in args.rest and (commit := sampled_aiter(args.capture)):
        command += ["--aiter-repo", args.aiter_repo, "--aiter-commit", commit]
    if args.budget:
        command += ["--budget", args.budget]
    if subprocess.run(command + args.rest).returncode:
        raise SystemExit(
            f"the diagnosis did not finish: {why_stopped(out)}\nResume it with run.py --resume {out}"
        )


def hand_over(args, ran, out):
    """The questions of every phase of the pack, as one directory of targets with one index."""
    targets = out / "targets"
    targets.mkdir()
    index = []
    for phase, directory in run.phases_of(args.pack):
        reviewed = Path(ran, phase, "reviewed.json")
        if not reviewed.is_file():
            index.append(
                {"id": phase or "all", "handed_over": False, "why": "the run left no reviewed questions"}
            )
            continue
        evidence = directory / "evidence" if (directory / "evidence/index.json").is_file() else directory
        part = out / "handoff" / (phase or "all")
        part.parent.mkdir(exist_ok=True)
        options = ["--reviewed", str(reviewed), "--pack", str(evidence), "--capture", args.capture]
        options += ["--tree", args.tree, "--out", str(part), "--phase", phase or "all"]
        if args.verified:
            options += ["--verified", args.verified]
        handoff.main(options)
        for row in json.loads((part / "index.json").read_text()):
            if row["handed_over"]:
                shutil.copytree(part / row["id"], targets / row["id"])
            index.append(row)
    (targets / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    return index


def import_fault(said):
    """Why nothing can be checked here, from the record of a check of the unpatched tree; None where its routes and
    the sample's AITER import."""
    aiter, why = said.get("aiter") or {}, str(said.get("why"))
    if aiter and aiter.get("from") is None:
        return why
    if "routes do not import" in why or "the check ended with exit" in why or "did not end in" in why:
        return why + "".join(f"\n{line}" for line in said.get("log") or [])
    return None  # a question the check cannot put together is that question's own


def check_environment(args, base, out, index):
    """Stop before an agent is asked where the check could not judge what it writes."""
    wanted = [r["id"] for r in index if r.get("handed_over") and (not args.only or r["id"] in args.only)]
    if not wanted:
        return
    case = json.loads((out / "targets" / wanted[0] / "case.json").read_text())
    said = verify.check(args.tree, base, case, None, args.image, **write.taking(args.aiter_repo))
    (out / "environment.json").write_text(json.dumps(said, indent=1) + "\n")
    if why := import_fault(said):
        raise SystemExit(f"the check cannot run here, so no agent was started: {why}")


def agents_options(args):
    options = ["--engine-source", args.engine_source, "--image", args.image, "--parallel", str(args.parallel)]
    if args.sandbox_uid:
        options += ["--sandbox-uid", str(args.sandbox_uid)]
    if args.aiter_repo:
        options += ["--aiter-repo", args.aiter_repo]
    if args.budget:
        options += ["--budget", args.budget]
    return options


def budget_left(budget, ledger_of):
    """``budget`` less what ``ledger_of``, a record with "model_use", says was used; None where a limit is reached."""
    limits = json.loads(Path(budget).read_text())
    used = (json.loads(Path(ledger_of).read_text()).get("model_use") or {}).get("used") or {}
    left = {name: said if name == "weights" else said - used.get(name, 0) for name, said in limits.items()}
    return None if any(said <= 0 for name, said in left.items() if name != "weights") else left


def with_built_arguments(args, base, out, rows):
    """For the changes the check could not call, a builder makes the outer arguments and the check runs again.
    {id: the build.py's source}."""
    wanted = [
        r["id"]
        for r in rows
        if r.get("verdict") == "undecided" and (r.get("needs_builder") or NEEDS_BUILDER in str(r.get("why")))
    ]
    if not wanted:
        return {}
    if args.budget:
        if (left := budget_left(args.budget, out / "write" / "rows.json")) is None:
            for row in rows:
                if row["id"] in wanted:
                    row["why"] = f"{row['why']}; no builder was asked: the model budget is used up"
            return {}
        (out / "builders_budget.json").write_text(json.dumps(left, indent=1) + "\n")
        args = argparse.Namespace(**vars(args) | {"budget": str(out / "builders_budget.json")})
    options = [
        "--repo",
        args.tree,
        "--base",
        base,
        "--targets",
        str(out / "targets"),
        "--out",
        str(out / "calls"),
    ]
    calls.main([*options, *agents_options(args), "--only", *wanted])
    built = {}
    tried = builds(out / "calls" / "builds.json")
    for row in rows:
        source = out / "calls" / row["id"] / "build.py"
        if row["id"] not in wanted:
            continue
        if not source.is_file():
            row["why"] = f"{row['why']}; no builder made them: {tried.get(row['id']) or 'it left no record'}"
            continue
        built[row["id"]] = source.read_text(errors="replace")
        case = json.loads((out / "targets" / row["id"] / "case.json").read_text())
        patch = out / "write" / row["id"] / "plugin.patch"
        asked = case | {"builder": built[row["id"]]}
        checked = write.checked_change(args.tree, base, asked, patch, args.image, args.aiter_repo)
        (out / "write" / row["id"] / "verify_built.json").write_text(json.dumps(checked, indent=1) + "\n")
        kept = (
            "applied",
            "verdict",
            "wiring",
            "numbers",
            "why",
            "cause_code",
            "kernel_state",
            "needs_builder",
        )
        row |= {k: checked.get(k) for k in kept}
        row["outcome"] = write.outcome_of(True, checked)
        row |= write.widening(out / "write", row, checked)
        if row["outcome"] == "condition_removed":
            write.set_aside(out / "write" / row["id"])
    return built


def builds(record):
    """{id: why the last try of its builder was not accepted, and after how many}."""
    if not record.is_file():
        return {}
    return {
        row["id"]: f"{len(row['tries'])} tries, the last: {row['tries'][-1].get('why')}"
        for row in json.loads(record.read_text())["rows"]
        if row.get("tries") and not row.get("built")
    }


def kernel_target(args, base, out, row, builder):
    """The campaign target of the calls the dispatch records when the checked change runs, or why there is none."""
    here = out / "kernel" / row["id"]
    here.mkdir(parents=True)
    case = json.loads((out / "targets" / row["id"] / "case.json").read_text())
    if builder:
        case |= {"builder": builder}
    patch = out / "write" / row["id"] / "plugin.patch"
    checked = verify.check(
        args.tree, base, case, patch, args.image, calls=here / "calls", **write.taking(args.aiter_repo)
    )
    if checked.get("wiring") != "taken" or (checked.get("numbers") or {}).get("status") == "differ":
        return {"ready": False, "why": f"the check that records the calls ended {checked.get('verdict')}"}
    command = [args.target_python, "-B", str(HERE / "target.py"), "--repo", args.tree, "--base", base]
    done = subprocess.run(
        [*command, "--calls", str(here / "calls"), "--out", str(here / "target")],
        capture_output=True,
        text=True,
    )
    report = here / "target" / "report.json"
    if not report.is_file():
        return {"ready": False, "why": (done.stderr or done.stdout).strip()[-400:]}
    said = json.loads(report.read_text())
    return {
        "ready": done.returncode == 0,
        "targets": [t["target"]["id"] for t in said["targets"]],
        "points": [point for t in said["targets"] for point in t.get("workloads", [])],
        "why": "; ".join(n if isinstance(n, str) else n["why"] for n in said["no_target"]) or None,
    }


def tests_said(tests):
    """How the patch's own tests ended; a test that stood something in for AKLR which nothing held to the op's
    contract is no evidence that the op takes the call."""
    if not tests:
        return "-"
    said = "passed" if tests.get("exit") == 0 else "failed"
    if tests.get("doubles_unheld"):
        return f"{said}, unheld doubles (no evidence)"
    return said if tests.get("wired") is True else f"{said}, no case reaches the op"


def table(rows):
    said = [
        "| question | level | wiring | numbers | tests | kernel target | why |",
        "|---|---|---|---|---|---|---|",
    ]
    cannot = set()
    for r in rows:
        target = r.get("kernel_target")
        kernel = "-" if not target else ("ready" if target["ready"] else "none")
        if target and target.get("points"):
            kernel += f": {json.dumps(target['points'], separators=(',', ':'))[:200]}"
        why = str(r.get("why") or "").replace("|", "\\|").replace("\n", " ")[:300]
        compared = r.get("numbers") or {}
        numbers = compared.get("status") or "-"
        if kind := next((k for k in verdict.CANNOT if k == compared.get("cannot")), None):
            numbers += f" ({kind})"
            cannot.add(kind)
        cells = [
            r["id"],
            r["level"],
            r.get("wiring") or "-",
            numbers,
            tests_said(r.get("tests")),
            kernel,
            why,
        ]
        said.append(f"| {' | '.join(cells)} |")
    if cannot:
        said += ["", "Numbers not compared, by why, and what would compare them:", ""]
        said += [f"- `{kind}`: {how}" for kind, how in verdict.CANNOT.items() if kind in cannot]
    return "\n".join(said) + "\n"


class Steps:
    """How long each step of the run took."""

    def __init__(self):
        self.rows = []

    @contextlib.contextmanager
    def __call__(self, name):
        started = time.time()
        try:
            yield
        finally:
            self.rows.append({"step": name, "seconds": round(time.time() - started)})


def model_use(ran, out):
    """What each step that asks a model used, as its own record says."""
    records = {
        "diagnosis": Path(ran, "run_record.json"),
        "writing": out / "write/rows.json",
        "building": out / "calls/builds.json",
    }
    found = {}
    for step, record in records.items():
        if record.is_file():
            found[step] = (json.loads(record.read_text()).get("model_use") or {}).get("used")
    return found


def given_by_hand(args):
    """What a person put into the run beside the sample, the tree and the image: each is a step that is not automatic."""
    given = []
    if args.pack:
        given.append("the evidence pack: built before the run (--pack)")
    if args.aiter_stack == "image":
        given.append("that the sample was served on the image's own AITER (--aiter-stack image)")
    if args.regression:
        given.append("that the sample is kept for regression (--regression)")
    if args.run:
        given.append("the diagnosis: the output of an earlier run.py (--run)")
    if args.verified:
        given.append("comparison records a person wrote (--verified)")
    if args.only:
        given.append(f"which questions to write patches for (--only {' '.join(args.only)})")
    if args.rest:
        given.append(f"arguments of the diagnosis: {' '.join(args.rest)}")
    return given


def steps_table(record):
    said = ["", "| step | seconds |", "|---|---|"]
    said += [f"| {s['step']} | {s['seconds']} |" for s in record["steps"]]
    said += ["", f"Model use: {json.dumps(record['model_use'])}", "", "Given by a person:"]
    said += [f"- {one}" for one in record["given_by_a_person"]] or ["- nothing beside the inputs"]
    return "\n".join(said) + "\n"


def summarize(index, rows, only=None):
    """One row per entry of the handoff's index, in its order: how it ended, or where it stopped and why."""
    written = {r["id"]: r for r in rows}
    out = []
    for entry in index:
        said = {"question": entry.get("question"), "diagnosed": entry.get("verdict")}
        row = written.pop(entry["id"], None)
        if row is None:
            if entry.get("handed_over") and (not only or entry["id"] in only):
                raise SystemExit(f"{entry['id']} was handed over and no step says how it ended")
            level = "not_asked" if entry.get("handed_over") else "not_handed_over"
            why = entry.get("why") or "not asked for with --only"
            out.append(said | {"id": entry["id"], "level": level, "why": why})
            continue
        row = said | row | {"level": LEVELS.get(row.get("outcome"), "undecided")}
        if not row.get("why"):
            row["why"] = f"ended {row.get('outcome')} with no reason given"
        out.append(row)
    if written:
        raise SystemExit(f"rows of questions the handoff does not list: {', '.join(written)}")
    return out


def accounted(args, ran, rows):
    """Stop where a phase's rows and the questions its diagnosis left do not add up."""
    for phase, _ in run.phases_of(args.pack):
        reviewed = Path(ran, phase, "reviewed.json")
        if not reviewed.is_file():
            continue
        asked = [str(q.get("id")) for q in json.loads(reviewed.read_text())["questions"]]
        here = [r for r in rows if str(r["id"]).startswith(f"{phase or 'all'}-") and r.get("question")]
        if sorted(str(r["question"]) for r in here) != sorted(asked):
            raise SystemExit(
                f"the {phase or 'all'} diagnosis left {len(asked)} questions and the summary has {len(here)} rows"
            )


def totals(rows):
    levels = collections.Counter(r["level"] for r in rows)
    return f"{len(rows)} rows: " + ", ".join(f"{level} {n}" for level, n in sorted(levels.items()))


def main(argv=None):
    args = arguments(argv)
    args.tree = str(Path(args.tree).resolve())
    out = Path(args.out).resolve()
    if fault := image_fault(args.image):
        raise SystemExit(fault)
    base = head_of(args.tree)
    out.mkdir(parents=True)
    started, step = time.time(), Steps()
    given = given_by_hand(args)  # before the run adds what it makes itself
    if not args.pack:
        with step("evidence pack"):
            build_pack(args, out / "pack")
        args.pack = str(out / "pack")
    ran = Path(args.run).resolve() if args.run else out / "run"
    if not args.run:
        with step("diagnosis"):
            diagnose(args, ran)
    with step("handoff"):
        index = hand_over(args, ran, out)
    with step("environment check"):
        check_environment(args, base, out, index)
    options = [
        "--repo",
        args.tree,
        "--base",
        base,
        "--targets",
        str(out / "targets"),
        "--out",
        str(out / "write"),
    ]
    options += [*agents_options(args), "--minutes", str(args.minutes)]
    if args.only:
        options += ["--only", *args.only]
    with step("writing and checking"):
        write.main(options)
    rows = json.loads((out / "write" / "rows.json").read_text())["rows"]
    with step("built calls"):
        builders = with_built_arguments(args, base, out, rows)
    with step("kernel targets"):
        for row in rows:
            if LEVELS.get(row.get("outcome")) in WANTS_KERNEL:
                row["kernel_target"] = kernel_target(args, base, out, row, builders.get(row["id"]))
    summary = summarize(index, rows, args.only)
    accounted(args, ran, summary)
    record = {
        "base": base,
        "run": str(ran),
        "wall_seconds": round(time.time() - started),
        "steps": step.rows,
        "model_use": model_use(ran, out),
        "given_by_a_person": given,
        "rows": summary,
    }
    (out / "summary.json").write_text(json.dumps(record, indent=1) + "\n")
    text = table(summary) + f"\n{totals(summary)}\n" + steps_table(record)
    (out / "summary.md").write_text(text)
    # what each agent of the run was given and did, for whoever checks that none of them saw an answer
    logs = [str(p) for p in (ran, out / "write", out / "calls") if p.is_dir()]
    reads.main(["--logs", *logs, "--out", str(out / "reads.json")])
    print(text)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("DISCOVER_STAGE_PARENT", "/var/tmp")
    sys.exit(main())

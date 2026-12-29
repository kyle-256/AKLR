"""What the card check is to run, written before a card is asked for and not changed after.

    python3 -I plan.py --tree AKLR --reviewed FILE --out NEW_DIR [--chain OUT]
        [--schemas DIR --site CONTRACT=module.Class.method ...] [--server case.json] [--tokens N,N]
        [--measured DIR] [--concurrency N] [--settle SECONDS] [--glue FAR] [--every N] [--compared N] [--image-env config.json]
        [--frozen DIR]
        [--review-record FILE ...] [--compare FILE ...]
        [--constants-record FILE ... --constants-review FILE ... --source PACKAGE=DIR ...]
        [--first-seconds SECONDS] [--collective module.Class.method ...] [--trial]

Two kinds of change go on a card, in one plan or each in its own:

- a patch of the plugins, from ``OUT``, what patch/chain.py wrote. It has to apply, change the plugins and their tests
  alone, have passed its tests with no unheld double and have been found "taken" without a card, on the sample's AITER,
  with its numbers matching. Where the check without a card decided nothing ("undecided", or on another AITER), a review
  record of the patch, ``--review-record``, may stand for it: a person's, or the automatic review's together with the
  check's own code that this is its environment (README.md). A question held on a small constant gets a card only when
  that hold is released by what was measured on one card, ``--compare``, and where the two sides were read to differ, by
  a person's reading of both sources that a second person confirmed (README.md).
- schema files with their measurements and no change of code, from ``DIR``, what supplement/measure.py wrote: the files
  it suggests, under accepted/. ``--site`` names the function whose route asks each contract. A file that the tree
  already has may differ from it in its measurements alone. Where the files were measured after the reviewer passed
  them, ``--frozen`` is the sealed plan they were measured from: each has to be its file of that plan in all but the
  numbers measured, and the reviewer's list holds the frozen file.

Every patch and every schema file has to be in ``FILE``, one sha256 a line, put there by a reviewer. The server is the
sample's: the one the handed-over questions name, or that of ``--server``, a case.json of the sample.

Changes that can share a server do, and where there is more than one, each also gets a server of its own, which job.py
runs when they do not pass together. ``NEW_DIR`` gets plan.json, the patches, the schema files and the requests; the
machine needs it and the base checkout. ``--tokens`` adds a prompt of each of those token counts to the requests, as do
the sizes of the schema files' rows: a kernel is served at its listed sizes alone. ``--measured`` holds the schemas with
measurements that a patch's new kernels need to be served (benchmarks/README.md). ``--image-env`` is the config of the
serving image, whose environment a server is given. ``--glue`` is how far what a sampled function returns with a kernel
serving may be from what it returns without AKLR: the relative L2 of a floating tensor, the share of differing elements
of any other. It is there to catch a route that does other than the engine around the op; implementations that differ by
more on their own, as 4-bit activations do, need it raised.

``--first-seconds`` is how long each of a server's first two requests has to return in, and ``--collective`` what is
counted as each rank's collectives (by default the engine's all-gather).
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release  # noqa: E402

ALLOWED = ("aklr/plugins/", "tests/")
SEED = 20261228
# what a validation writes into a row of a schema file (supplement/measure.py)
MEASURED = ("accuracy", "speedup", "microseconds")
WORDS = "model kernel batch token layer weight cache stream shard node graph tensor vector matrix logit head".split()
# prompts of set token counts: ids any tokenizer of a large model knows
IDS = range(100, 30000)
COLLECTIVES = ("sglang.srt.distributed.parallel_state.GroupCoordinator.all_gather",)
MOST_SIZES, LARGEST = 8, 65536
# A patch the check without a card decided nothing about gets a card only with a review record of it that puts this
# down to the check's environment. Two conclusions say yes. verify_on_card is a person's, who read the patch.
# isolated_run_ok is the automatic review's (discover/flow): it says only that the patch may be run on an isolated
# machine, so the check's own code, cause_code, has to name the environment too (another AITER is one plan.py sees
# itself). Neither says anything of the numbers: the card does.
RECORD = ("patch_sha256", "reviewer", "conclusion", "why")  # a record for a trial alone may name no cause
CARRIED = "check_environment"
BY_PERSON, ISOLATED_OK = "verify_on_card", "isolated_run_ok"
ENVIRONMENT = (
    "missing_module",
    "aiter_version",
    "too_large_here",
    "no_reference",
    "config_unpublished",
    "reads_values",
)
# what a trial (--trial) also takes: the patch is safe to serve on a machine, hands back what it does not take and
# passes its tests. It says nothing of the numbers, and a plan that can accept anything never takes it.
TRIAL_ONLY = "safe_to_trial"


def read(path):
    return json.loads(Path(path).read_text())


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git(tree, *words, env=None):
    return subprocess.run(
        ["git", "-C", str(tree), *words], capture_output=True, text=True, timeout=300, env=env
    )


def changed(tree, patch):
    """The files ``patch`` changes, or None where it cannot be read."""
    listed = git(tree, "apply", "--numstat", str(patch))
    if listed.returncode:
        return None
    return [line.split("\t")[2] for line in listed.stdout.splitlines() if line.count("\t") >= 2]


def patch_faults(tree, patch):
    """What keeps ``patch`` off a card by what it is: the files it changes and their kinds."""
    names = changed(tree, patch)
    if names is None:
        return ["the patch cannot be read"]
    faults = [f"the patch changes {name}" for name in names if not name.startswith(ALLOWED) or ".." in name]
    if not names:
        faults.append("the patch changes no file")
    lines = patch.read_text(errors="replace").splitlines()
    if any(
        line.startswith(("new file mode 120000", "new mode 120000", "rename ", "copy ")) for line in lines
    ):
        faults.append("the patch makes a link, or renames or copies a file")
    return faults


def review_records(paths):
    """{sha256 of a patch: the review records of it}. A file that is no record stops the plan."""
    records = {}
    for path in paths:
        try:
            said = read(path)
        except ValueError:
            said = None
        if not isinstance(said, dict) or not all(
            isinstance(said.get(k), str) and said[k].strip() for k in RECORD
        ):
            raise SystemExit(f"{path} is not a review record: it needs {', '.join(RECORD)}")
        cause = {"cause": said["cause"]} if isinstance(said.get("cause"), str) else {}
        records.setdefault(said["patch_sha256"], []).append({k: said[k] for k in RECORD} | cause)
    return records


def verdict_faults(verdict, records, sample, trial=False):
    """(what the check without a card leaves against a patch, the review record that stood for the check). ``sample`` is
    the commit of the AITER the sample ran: a check on another one, or on one it does not name, decided nothing. A
    record stands for a check that decided nothing, and for no other; a ``trial`` also takes TRIAL_ONLY."""
    found, status = verdict.get("verdict"), (verdict.get("numbers") or {}).get("status")
    ran = release.commit_of(verdict)
    other = None
    if not release.same_commit(ran, sample):
        other = f"the check without a card ran AITER {ran or 'it does not name'}, the sample {sample or 'names none'}"
    if found == "taken" and status == "match" and not other:
        return [], None
    if found == "taken" and status != "match" and not other:
        return [f"without a card its numbers were not found to match: {status or 'not compared'}"], None
    if status == "differ" or (found != "undecided" and not other):
        return [f"without a card its call was not found taken: {found or 'not checked'}"], None
    said = verdict.get("why") if found == "undecided" else None
    why = "; ".join(w for w in (said, other) if w) or "no reason given"
    if not records:
        return [f"nothing was decided without a card ({why}) and no review record is of this patch"], None
    codes = [verdict.get("cause_code")] if found == "undecided" else []
    codes += ["aiter_version"] if other else []
    for record in records:
        if trial and record["conclusion"] == TRIAL_ONLY:
            continue
        if record["conclusion"] not in (BY_PERSON, ISOLATED_OK):
            return [f"a review record of this patch says {record['conclusion']}"], None
        if record.get("cause") != CARRIED:
            cause = record.get("cause") or "nothing"
            return [f"a review record puts it down to {cause}, not to the environment of the check"], None
        foreign = [code for code in codes if code not in ENVIRONMENT]
        if record["conclusion"] == ISOLATED_OK and foreign:
            return [
                f"the check gives {foreign[0] or 'no cause code'} for what it did not decide ({why}), and only a cause "
                f"of its environment goes on a card: {', '.join(ENVIRONMENT)}"
            ], None
    return [], records[0] | {"check_said": why, "cause_codes": codes}


def question_faults(row, handed, verdict):
    """What keeps a question off a card by what the chain found of it, beside the verdict of the check. What was not
    found keeps it off too."""
    faults = []
    tests = row.get("tests") or {}
    if tests.get("exit") != 0:
        faults.append("its tests did not pass")
    if tests.get("doubles_unheld"):
        faults.append("its tests stand in for AKLR in a way nothing held to the op's contract")
    if tests.get("wired") is not True:
        faults.append(
            "no record that one of its tests passed with the op's double taking a call of its contract"
        )
    if fixed := (verdict.get("values") or {}).get("fixed_constants"):
        faults.append(f"the patch keeps {fixed[0]} where the engine's own follows what the call holds")
    return faults


def target_of(site):
    return f"{site['file'].removesuffix('.py').replace('/', '.')}.{site['function']}"


def patch_questions(chain, tree, reviewed, records, readings, compared, files, trial=False):
    """{id: what the plan says of the question}, {sha256: patch file}, the servers the sample ran and the commits of
    their AITER. ``compared`` is {contract: comparisons on one card}, ``files`` the schema files of the plan."""
    questions, patches, servers, samples = {}, {}, [], []
    for row in read(chain / "summary.json")["rows"]:
        name = row["id"]
        side = name.split("-")[0]
        index = chain / "handoff" / side / "index.json"
        handed = next((r for r in read(index) if r["id"] == name), {}) if index.is_file() else {}
        case = chain / "handoff" / side / name / "case.json"
        said = {"kind": "patch", "schemas": {}, "rows": [], "refused": []}
        questions[name] = said
        if not case.is_file():
            said["refused"] = ["it was not handed over"]
            continue
        case = read(case)
        said |= {"target": target_of(case["call_site"]), "contract": case["takeover"]["contract"]}
        said["native"] = case.get("native")  # what the sample launched for the call
        write = chain / "write" / name
        verdict = next(
            (read(p) for p in (write / "verify_built.json", write / "verify.json") if p.is_file()), {}
        )
        patch = write / "plugin.patch"
        if not patch.is_file() or not patch.stat().st_size:
            said["refused"] = ["no patch was written"]
            continue
        said["patch"] = sha256(patch.read_bytes())
        sample = release.commit_of(case)
        undecided, review = verdict_faults(verdict, records.get(said["patch"], []), sample, trial)
        said["refused"] = patch_faults(tree, patch) + undecided + question_faults(row, handed, verdict)
        if not sample:
            said["refused"].append(
                "the handover does not say which AITER the sample ran, so a card cannot be held to it"
            )
        ours, released = compared.get(said["contract"], []), []
        if "constants" in (handed.get("holds") or []):
            held, released = release.constants_hold(case, readings, ours, sample, files, tree)
        else:  # a comparison that was given has to hold, hold or no hold
            held = [
                f"{path.name}: {why}"
                for path, what in ours
                for why in release.measured_faults(what, case, sample, files, tree, floor_rows=False)
            ]
        said["refused"] += held
        if said["patch"] not in reviewed:
            said["refused"].append("no reviewer passed this patch")
        if not said["refused"]:
            said |= {"review": review} if review else {}
            said |= {"released": released} if released else {}
            said["measured"] = [str(what.get("schema")) for _, what in ours]
            patches[said["patch"]] = patch
            servers.append(case["server"])
            samples.append(sample)
    touched = {p for patch in patches.values() for p in changed(tree, patch) or []}
    for said in questions.values():
        if clash := sorted(touched & set(said.pop("measured", []))):
            said["refused"].append(f"a patch changes {clash[0]}, the schema file its measurement is of")
            said.pop("released", None)
            said.pop("review", None)
    carded = {q["patch"] for q in questions.values() if not q["refused"]}
    return questions, {n: p for n, p in patches.items() if n in carded}, servers, samples


def sampled_env(manifest, server):
    """The environment the sample's server was launched with, by ``manifest``, the sample's capture/manifest.json; what
    ``server``, the one the plan serves, says of its environment has to agree with it."""
    try:
        env = read(manifest)["launch"]["profile"]["env"]
        if not env or not all(isinstance(value, str) for value in env.values()):
            raise ValueError("no names and values")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise SystemExit(
            f"{manifest} does not say what the sample's server was launched with: {error!r}"
        ) from None
    said = {k: str(v) for k, v in ((server or {}).get("env") or {}).items() if "${" not in str(v)}
    if other := sorted(name for name, value in said.items() if env.get(name) != value):
        raise SystemExit(f"{manifest} is of another server than the plan serves: {', '.join(other)}")
    return env


def one_aiter(samples):
    """The commit of the one AITER the plan's samples ran, at its longest."""
    longest = max(samples, key=len)
    if any(not release.same_commit(sample, longest) for sample in samples):
        raise SystemExit(f"the questions ran different AITER: {', '.join(sorted(set(samples)))}")
    return longest


def baseline_shown(result):
    """Whether measure.py found, on a card, that the contract's Baseline runs what the sample ran."""
    checks = result.get("native_check")
    return (
        bool(checks)
        and isinstance(checks, list)
        and all((one.get("said") or {}).get("status") == "same" for one in checks)
    )


def unmeasured(said):
    """A schema file's content without what a validation writes into its rows."""
    rows = [{k: v for k, v in row.items() if k not in MEASURED} for row in said["workloads"]]
    return said | {"workloads": rows}


def frozen_of(frozen, name, data):
    """``(the digest of the frozen file of ``name``, [what keeps ``data`` from being it but for its numbers])``."""
    held, plan = frozen / "schemas" / name, frozen / "plan.json"
    if held.is_symlink() or not held.is_file() or plan.is_symlink() or not plan.is_file():
        return None, [f"{name} has no frozen file"]
    text = held.read_bytes()
    try:
        sealed = {one["schema"]: one["sha256"] for one in json.loads(plan.read_bytes())["entries"]}
        before, after = unmeasured(json.loads(text)), unmeasured(json.loads(data))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, [f"{name}, its frozen file or the frozen plan cannot be read"]
    if sealed.get(name) != sha256(text):
        return None, [f"the frozen file of {name} is not the one its plan was sealed with"]
    changed_more = (
        [] if before == after else [f"{name} changes more than the numbers measured of its frozen file"]
    )
    return sha256(text), changed_more


def schema_faults(tree, base, contract, name, given, reviewed, frozen=None):
    """What keeps one suggested schema file off a card."""
    parts = Path(name).parts
    if not (
        name.startswith("aklr/plugins/") and "impls" in parts and name.endswith(".json") and ".." not in parts
    ):
        return [f"{name} is not a schema file of a plugin"]
    if given.is_symlink() or not given.is_file():
        return [f"{name} was suggested and is not under accepted/"]
    data = given.read_bytes()
    try:
        said = json.loads(data)
        found = said.get("contract_id")
    except (ValueError, AttributeError):
        return [f"{name} is not a schema file"]
    faults = [] if found == contract else [f"{name} is a schema of {found}"]
    held = git(tree, "show", f"{base}:{name}")
    if not held.returncode:
        before = json.loads(held.stdout)
        kept = {k: v for k, v in before.items() if k != "workloads"}
        if kept != {k: v for k, v in said.items() if k != "workloads"}:
            faults.append(f"{name} changes more than the measurements of the tree's file")
    passed = sha256(data)
    if frozen is not None:
        passed, more = frozen_of(frozen, name, data)
        faults += more
    if passed not in reviewed:
        faults.append(f"no reviewer passed {name}")
    return faults


def schema_questions(directory, tree, base, sites, reviewed, frozen=None):
    """{id: what the plan says of each contract measure.py tried}, {path in the tree: the file to put there}."""
    results = read(directory / "results.json")
    questions, files = {}, {}
    for contract in sorted({one["contract"] for one in results}):
        suggested = [one for one in results if one["contract"] == contract and one.get("suggested")]
        said = {"kind": "schema", "contract": contract, "schemas": {}, "rows": [], "refused": []}
        questions[f"schema:{contract}"] = said
        if not suggested:
            said["refused"].append("measure.py suggested no schema file of it")
            continue
        if contract in sites:
            said["target"] = sites[contract]
        else:
            said["refused"].append("no function was named for its contract (--site)")
        for one in suggested:
            name, given = one["schema"], directory / "accepted" / one["schema"]
            faults = schema_faults(tree, base, contract, name, given, reviewed, frozen)
            if not baseline_shown(one):
                faults.append(f"nothing shows that the Baseline {name} was measured against is the engine's")
            if faults:
                said["refused"] += faults
                continue
            said["schemas"][name] = sha256(given.read_bytes())
            said["rows"] += [row for row in one["rows"] if row not in said["rows"]]
        if not said["refused"]:
            files |= {name: directory / "accepted" / name for name in said["schemas"]}
    return questions, files


def grouped(tree, base, patches):
    """The patches in groups that apply together, each to the base: one server a group."""
    groups = []
    with tempfile.TemporaryDirectory() as scratch:
        for name, patch in patches.items():
            for index, members in groups:
                if not git(tree, "apply", "--cached", str(patch), env=index).returncode:
                    members.append(name)
                    break
            else:
                index = os.environ | {"GIT_INDEX_FILE": str(Path(scratch) / f"index{len(groups)}")}
                for words in (("read-tree", base), ("apply", "--cached", str(patch))):
                    if (done := git(tree, *words, env=index)).returncode:
                        raise ValueError(
                            f"{patch.parent.name}: the patch does not apply: {done.stderr[:200]}"
                        )
                groups.append((index, [name]))
    return [members for _, members in groups]


def group_of(questions, names, **said):
    """One server: what it takes to serve the questions ``names``."""
    held = [questions[name] for name in names]
    return {
        "patches": sorted({q["patch"] for q in held if q["kind"] == "patch"}),
        "schemas": {path: digest for q in held for path, digest in q["schemas"].items()},
        "questions": sorted(names),
        "targets": sorted({q["target"] for q in held}),
        "contracts": sorted({q["contract"] for q in held}),
    } | said


def groups_of(tree, base, questions, patches):
    """The shared servers, then one for each question that shares one."""
    carded = {name for name, q in questions.items() if not q["refused"]}
    shared = [
        [n for n in carded if questions[n]["kind"] == "patch" and questions[n]["patch"] in members]
        for members in grouped(tree, base, patches)
    ]
    if schemas := [n for n in carded if questions[n]["kind"] == "schema"]:
        shared = shared or [[]]
        shared[0] += schemas
    groups = [group_of(questions, names) for names in shared]
    groups += [group_of(questions, [name], alone=name) for g in shared if len(g) > 1 for name in sorted(g)]
    return groups


def sizes_of(questions, tokens):
    """The token counts to send a prompt of, and those left out."""
    rows = [v for q in questions.values() if not q["refused"] for row in q["rows"] for v in row.values()]
    sizes = sorted({v for v in [*rows, *tokens] if isinstance(v, int) and 0 < v <= LARGEST})
    if len(sizes) <= MOST_SIZES:
        return sizes, []
    kept = sorted({sizes[round(i * (len(sizes) - 1) / (MOST_SIZES - 1))] for i in range(MOST_SIZES)})
    return kept, [size for size in sizes if size not in kept]


def requests(concurrency, sizes):
    """The requests, the same for every server. ``serial`` go one at a time, so that two servers see the same calls in
    the same order: prompts of words, then one of token ids for each of ``sizes``. ``load`` go ``concurrency`` at once,
    so that the batched shapes are reached."""
    said = random.Random(SEED)

    def prompt(number, words):
        return f"Request {number}. " + " ".join(said.choice(WORDS) for _ in range(words))

    serial = [prompt(n, words) for n, words in enumerate((8, 60, 400, 2000, 18000))]
    load = [prompt(100 + n, 6000) for n in range(concurrency)]
    # ids of their own: prompts that begin alike would share a cached prefix and reach the op with fewer rows
    serial += [said.choices(IDS, k=size) for size in sizes]
    return {"serial": serial, "load": load, "concurrency": concurrency, "max_tokens": 16}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("tree", "reviewed", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("chain", "schemas", "server", "measured", "image-env", "frozen"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--site", action="append", default=[], metavar="CONTRACT=module.Class.method")
    for name in ("review-record", "compare", "constants-record", "constants-review"):
        parser.add_argument(f"--{name}", action="append", default=[], type=Path, metavar="FILE")
    parser.add_argument("--source", action="append", default=[], metavar="PACKAGE=DIR")
    parser.add_argument("--trial", action="store_true", help="try the tool: the job accepts nothing")
    parser.add_argument("--tokens", default="")
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--settle", type=float, default=3.0)
    parser.add_argument("--glue", type=float, default=0.1)
    parser.add_argument("--every", type=int, default=7)
    parser.add_argument("--compared", type=int, default=6)
    parser.add_argument("--first-seconds", type=float, default=600.0)
    parser.add_argument("--request-seconds", type=float, default=900.0)
    parser.add_argument("--ready-seconds", type=float, default=3600.0)
    parser.add_argument(
        "--capture-manifest", type=Path, metavar="FILE", help="the sample's capture/manifest.json"
    )
    parser.add_argument("--collective", action="append", default=[], metavar="module.Class.method")
    args = parser.parse_args(argv)
    if args.every < 1 or args.compared < 1:
        parser.error("--every and --compared count calls: 1 or more")
    if not (args.chain or args.schemas):
        parser.error("give --chain, --schemas or both")
    if args.frozen and not args.schemas:
        parser.error("--frozen says what the files of --schemas were measured from: give --schemas")
    tree = args.tree.resolve()
    reviewed = {line.split()[0] for line in args.reviewed.read_text().splitlines() if line.strip()}
    if args.chain:
        base = read(args.chain / "summary.json")["base"]
    else:
        base = git(tree, "rev-parse", "HEAD").stdout.strip()
    found, files = {}, {}
    if args.schemas:
        sites = dict(site.split("=", 1) for site in args.site)
        frozen = args.frozen.resolve() if args.frozen else None
        found, files = schema_questions(args.schemas.resolve(), tree, base, sites, reviewed, frozen)
    compared = release.comparisons(args.compare)
    questions, patches, servers, samples = {}, {}, [], []
    if args.chain:
        records = review_records(args.review_record)
        readings = release.Readings(args.constants_record, args.constants_review, args.source, tree)
        questions, patches, servers, samples = patch_questions(
            args.chain.resolve(), tree, reviewed, records, readings, compared, files, args.trial
        )
    if stray := sorted(set(compared) - {q.get("contract") for q in questions.values()}):
        raise SystemExit(f"--compare names a contract no question takes: {', '.join(stray)}")
    questions |= found
    for question in found.values():
        clash = {p for patch in patches.values() for p in changed(tree, patch) or []} & set(
            question["schemas"]
        )
        if clash:
            question["refused"].append(f"a patch changes the same file: {sorted(clash)[0]}")
    if args.server:
        case = read(args.server)
        servers.append(case["server"])
        if sample := release.commit_of(case):
            samples.append(sample)
    if any(server != servers[0] for server in servers):
        raise SystemExit("the questions name different servers: one plan is for one sample")
    groups = groups_of(tree, base, questions, patches)
    if groups and not servers:
        raise SystemExit("no server to run: give --server, a case.json of the sample")
    if groups and not samples:
        raise SystemExit("the server's case.json does not say which AITER the sample ran")
    launched = None
    if args.capture_manifest and groups:
        launched = sampled_env(args.capture_manifest, servers[0])
    out = args.out.resolve()
    (out / "patches").mkdir(parents=True)
    for name, patch in patches.items():
        shutil.copyfile(patch, out / "patches" / f"{name}.patch")
    for name, given in files.items():
        (out / "schemas" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(given, out / "schemas" / name)
    if args.measured:
        shutil.copytree(args.measured, out / "measured")
    if args.image_env:
        given = dict(entry.split("=", 1) for entry in read(args.image_env)["config"]["Env"])
        (out / "image_env.json").write_text(json.dumps(given, indent=1) + "\n")
    sizes, left = sizes_of(questions, [int(n) for n in args.tokens.split(",") if n])
    said = requests(args.concurrency, sizes)
    (out / "requests.json").write_text(json.dumps(said) + "\n")
    plan = {
        "schema": "discover-card-plan/2",
        "trial": args.trial,
        "base": base,
        "server": servers[0] if servers else None,
        # what the sample's server was launched with: each server gets it, and is stopped where it did not (serve.py)
        "sampled_env": launched,
        # the commit of the AITER the sample ran: the card has to have that one installed (job.py)
        "aiter": one_aiter(samples) if samples else None,
        "measured": bool(args.measured),
        "questions": questions,
        "groups": groups,
        "requests_sha256": sha256((out / "requests.json").read_bytes()),
        "sizes": sizes,
        "sizes_left_out": left,
        "passes": 2,
        "limit": 100,
        # arm S, for each request, function and set of input shapes: the first call is compared, after it one in
        # "shadow_every", "shadow_calls" of them at the most; "shadow_total" beyond the first ones in one process
        "shadow_every": args.every,
        "shadow_calls": args.compared,
        "shadow_total": 96,
        "shadow_ranks": [0],
        # how far what a function returns with AKLR serving may be from what it returns without, at worst
        "glue": args.glue,
        "settle_s": args.settle,
        "first_s": args.first_seconds,
        "request_s": args.request_seconds,
        "collectives": args.collective or list(COLLECTIVES),
        "ready_timeout_s": args.ready_seconds,
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    for name, question in questions.items():
        card = "on a card by a review record" if question.get("review") else "on a card"
        card = "; ".join([card, *question.get("released", [])])
        print(name, card if not question["refused"] else f"refused: {'; '.join(question['refused'])}")
    shared = sum("alone" not in group for group in groups)
    print(f"{shared} server groups, {len(groups) - shared} more for a question alone")
    if left:
        print(f"no prompt of these token counts: {left}")
    return 0 if groups else 3


if __name__ == "__main__":
    sys.exit(main())

"""What the card check is to run, written before a card is asked for and not changed after.

    python3 -I plan.py --chain OUT --tree AKLR --reviewed FILE --out NEW_DIR [--measured DIR] [--concurrency N]
        [--settle SECONDS] [--image-env config.json]

``OUT`` is what patch/chain.py wrote. A question goes on a card only with a patch that applies, changes the plugins
and their tests alone, passed its tests, was found "taken" without a card with its numbers matching, has no number the
question and the engine disagree on, and whose sha256 a reviewer put in ``FILE``, one a line. ``NEW_DIR`` gets plan.json, the patches
and the requests: the machine needs it and the base checkout. ``--measured`` holds the schemas with measurements that
the new kernels need to be served (benchmarks/README.md). ``--image-env`` is the config of the serving image, whose
environment a server is given.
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

ALLOWED = ("aklr/plugins/", "tests/")
GRAPH_SEED = 20261228
WORDS = "model kernel batch token layer weight cache stream shard node graph tensor vector matrix logit head".split()


def read(path):
    return json.loads(Path(path).read_text())


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git(tree, *words, env=None):
    return subprocess.run(
        ["git", "-C", str(tree), *words], capture_output=True, text=True, timeout=300, env=env
    )


def patch_faults(tree, patch):
    """What keeps ``patch`` off a card by what it is: the files it changes and their kinds."""
    listed = git(tree, "apply", "--numstat", str(patch))
    if listed.returncode:
        return [f"the patch cannot be read: {listed.stderr.strip()[:200]}"]
    names = [line.split("\t")[2] for line in listed.stdout.splitlines() if line.count("\t") >= 2]
    faults = [f"the patch changes {name}" for name in names if not name.startswith(ALLOWED) or ".." in name]
    if not names:
        faults.append("the patch changes no file")
    lines = patch.read_text(errors="replace").splitlines()
    if any(
        line.startswith(("new file mode 120000", "new mode 120000", "rename ", "copy ")) for line in lines
    ):
        faults.append("the patch makes a link, or renames or copies a file")
    return faults


def question_faults(row, handed, verdict):
    """What keeps a question off a card by what the chain found of it. What was not found keeps it off too."""
    faults = []
    if (found := verdict.get("verdict")) != "taken":
        faults.append(f"without a card its call was not found taken: {found or 'not checked'}")
    if (status := (verdict.get("numbers") or {}).get("status")) != "match":
        faults.append(f"without a card its numbers were not found to match: {status or 'not compared'}")
    if (row.get("tests") or {}).get("exit") != 0:
        faults.append("its tests did not pass")
    if "constants" in (handed.get("holds") or []):
        faults.append("the question holds a number that was not read or does not agree")
    if fixed := (verdict.get("values") or {}).get("fixed_constants"):
        faults.append(f"the patch keeps {fixed[0]} where the engine's own follows what the call holds")
    return faults


def target_of(site):
    return f"{site['file'].removesuffix('.py').replace('/', '.')}.{site['function']}"


def questions_of(chain, tree, reviewed):
    """{id: what the plan says of the question}, {sha256: patch file}, the server the sample ran."""
    questions, patches, servers = {}, {}, []
    for row in read(chain / "summary.json")["rows"]:
        name = row["id"]
        side = name.split("-")[0]
        index = chain / "handoff" / side / "index.json"
        handed = next((r for r in read(index) if r["id"] == name), {}) if index.is_file() else {}
        case = chain / "handoff" / side / name / "case.json"
        said = {"refused": []}
        questions[name] = said
        if not case.is_file():
            said["refused"] = ["it was not handed over"]
            continue
        case = read(case)
        said |= {"target": target_of(case["call_site"]), "contract": case["takeover"]["contract"]}
        write = chain / "write" / name
        verdict = next(
            (read(p) for p in (write / "verify_built.json", write / "verify.json") if p.is_file()), {}
        )
        patch = write / "plugin.patch"
        if not patch.is_file() or not patch.stat().st_size:
            said["refused"] = ["no patch was written"]
            continue
        said["patch"] = sha256(patch.read_bytes())
        said["refused"] = patch_faults(tree, patch) + question_faults(row, handed, verdict)
        if said["patch"] not in reviewed:
            said["refused"].append("no reviewer passed this patch")
        if not said["refused"]:
            patches[said["patch"]] = patch
            servers.append(case["server"])
    return questions, patches, servers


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


def requests(concurrency):
    """The prompts, the same for every server. ``serial`` go one at a time, so that two servers see the same calls in
    the same order; ``load`` go ``concurrency`` at once, so that the batched shapes are reached."""
    said = random.Random(GRAPH_SEED)

    def prompt(number, words):
        return f"Request {number}. " + " ".join(said.choice(WORDS) for _ in range(words))

    return {
        "serial": [prompt(n, words) for n, words in enumerate((8, 60, 400, 2000, 18000))],
        "load": [prompt(100 + n, 6000) for n in range(concurrency)],
        "concurrency": concurrency,
        "max_tokens": 16,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("chain", "tree", "reviewed", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--measured", type=Path)
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--settle", type=float, default=3.0)
    parser.add_argument("--image-env", type=Path)
    args = parser.parse_args(argv)
    chain, tree = args.chain.resolve(), args.tree.resolve()
    base = read(chain / "summary.json")["base"]
    reviewed = {line.split()[0] for line in args.reviewed.read_text().splitlines() if line.strip()}
    questions, patches, servers = questions_of(chain, tree, reviewed)
    if any(server != servers[0] for server in servers):
        raise SystemExit("the questions name different servers: one plan is for one sample")
    out = args.out.resolve()
    (out / "patches").mkdir(parents=True)
    groups = []
    for members in grouped(tree, base, patches):
        held = {n: q for n, q in questions.items() if q.get("patch") in members and not q["refused"]}
        groups.append(
            {
                "patches": members,
                "questions": sorted(held),
                "targets": sorted({q["target"] for q in held.values()}),
                "contracts": sorted({q["contract"] for q in held.values()}),
            }
        )
    for name, patch in patches.items():
        shutil.copyfile(patch, out / "patches" / f"{name}.patch")
    if args.measured:
        shutil.copytree(args.measured, out / "measured")
    if args.image_env:
        given = dict(entry.split("=", 1) for entry in read(args.image_env)["config"]["Env"])
        (out / "image_env.json").write_text(json.dumps(given, indent=1) + "\n")
    said = requests(args.concurrency)
    (out / "requests.json").write_text(json.dumps(said) + "\n")
    plan = {
        "schema": "discover-card-plan/1",
        "base": base,
        "server": servers[0] if servers else None,
        "measured": bool(args.measured),
        "questions": questions,
        "groups": groups,
        "requests_sha256": sha256((out / "requests.json").read_bytes()),
        "passes": 2,
        "limit": 100,
        "shadow_calls": 4,
        "shadow_ranks": [0],
        "settle_s": args.settle,
        "request_s": 900,
        "ready_timeout_s": 3600,
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    for name, question in questions.items():
        print(name, "on a card" if not question["refused"] else f"refused: {'; '.join(question['refused'])}")
    print(f"{len(groups)} server groups")
    return 0 if groups else 3


if __name__ == "__main__":
    sys.exit(main())

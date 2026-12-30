"""Rounds: what a run that ended leaves for the next one, and what the next one takes over. A round is a run.

    <run>/next/next.json      what the next round is: "merge", "continue", or "none" and why
    <run>/next/open/          what the stage that judged it left of every candidate that still has somewhere to go
    <run>/next/flow.json      its configuration
    <run>/next/runner.json    its runner: the same one, for "merge" on the approved tree
    <run>/next/repo.git       of "merge": the commit, what was kept applied to the run's base
    <run>/next/next.diff      of "merge": that commit's change, for the person who approves it
    <run>/next/approval.json  of "merge": written by a person, {"commit", "patches": [sha256], "by", "why"}
    <run>/next/approved/      of "merge": the checkout of the approved commit, made by the next round
    <run>/next/taken.json     the run that went on from this one; there is one

A commit is put together in an index, so nothing of a candidate is written out as a file and nothing is imported. The
next round (--after) takes it as its tree only on a person's record that names the commit and every patch by digest,
and only after making the same tree again from the base and the patches. For now it does so in a rehearsal alone: the
later stages import a run's tree on this machine, and a kept tree of a real run holds what a model wrote. Of such a tree
this machine runs benchmarks/ as it is (①), so before any stage that part has to be, byte for byte, what the commit the
first round was started on holds (as_reviewed).

A run that kept nothing and held candidates back for the limit on their number is gone on with on the same
sample and the same list, and nobody has to say yes: the tree does not change.

Counted over all rounds: rounds, machine starts, card hours and model use. The limits are those of the round's own
configuration, so a raised one is written there. What an earlier round judged is not done again unless the sample, the
AKLR commit or the programs are others, and the report says which.

A candidate that was judged and still needs something done (a measurement, a kernel, a person) keeps where it goes and
the files that say what: each round copies on what the one before held, so the last one has all of them.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

from discover.flow import state
from discover.flow.interface import JUDGED, Outcome

SCHEMA = "discover-flow-next/1"
MAY_CHANGE = ("aklr/plugins/", "tests/")  # where a kept change may lie
HOST_RUNS = "benchmarks"  # what of a run's tree is run on this machine as it is (①)
# judged, and there is still something for somebody to do
OPEN = ("to_measure", "kernel_target", "waits_for_person", "cannot_judge")
NOBODY = ("discover.flow", "discover-flow@localhost")  # where the runner's checkout names no author
# one of them is ⑧'s gate: gate.resolved() imports the tree's benchmarks here before a machine is asked for. It has
# to run shut in, as the others have, before a merged tree is gone on with
WHY_NOT_ON = "the later stages import its tree on this machine, and it holds what a model wrote"
NOT_SHUT_IN = (
    f"going on from what was kept is not possible yet: {WHY_NOT_ON}. That step has to run shut in first; "
    "next/next.diff is the change"
)


class Refused(Exception):
    """No round starts after that run as asked. Nothing was run and no record changed."""


def key_of(row):
    """What says that two rounds' candidates are about the same change: the phase, the contract and the function that
    calls it; None where one of them is not told. Line numbers and ids are of one analysis."""
    site = row.get("call_site") or {}
    found = [row.get("phase"), row.get("contract"), site.get("file"), site.get("function")]
    return found if all(found) else None


def basis(context):
    """What a judgement of this round rests on."""
    return {
        "sample": context.facts("sample")["sample"],
        "AKLR commit": context.fixed["tree"],
        "programs": state.programs_digest(),
    }


def _earlier(context, item, row):
    """What an earlier round said of this candidate, or None. A round that goes on with a list knows its candidates by
    their names; one that analysed anew, by what they are about."""
    key, decided = key_of(row), context.after["decided"]  # the newest entry of a candidate stands first
    if context.after["kind"] == "continue":
        return next((e for e in decided if (e["candidate"], e["key"]) == (item, key)), None)
    return next((e for e in decided if key and e["key"] == key), None)


def held(context, items):
    """``{candidate: Outcome}`` of those an earlier round judged and for which nothing has changed since."""
    if not context.after:
        return {}
    found, now, outcomes = state.read_json(context.output("discover", "candidates")), basis(context), {}
    for item in items:
        entry = _earlier(context, item, found[item])
        if entry and entry["basis"] == now:
            outcomes[item] = Outcome(
                JUDGED,
                f"decided_in_round_{entry['round']}",
                "looking at earlier rounds",
                entry["reason"],
                entry["destination"],
            )
    return outcomes


def _git(repository, *argv, env=None, data=None):
    command = ["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false"]
    command += ["-c", f"safe.directory={repository}", "-C", str(repository), *argv]
    env = (os.environ.copy() if env is None else env) | {"GIT_NO_LAZY_FETCH": "1"}
    done = subprocess.run(command, capture_output=True, env=env, input=data, timeout=600, check=False)
    if done.returncode:
        raise Refused(f"git {argv[0]} failed: {done.stderr.decode(errors='replace')[-500:]}")
    return done.stdout.decode(errors="replace").strip()


def _stores(repository):
    """Every object store ``repository`` reads from, its own first."""
    found, todo = (
        [],
        [(Path(repository) / _git(repository, "rev-parse", "--git-common-dir") / "objects").resolve()],
    )
    while todo:
        store = todo.pop(0)
        if store in found:
            continue
        found.append(store)
        if (listed := store / "info/alternates").is_file():
            todo += [
                (store / line).resolve()
                for line in listed.read_text().splitlines()
                if line[:1] not in ("", "#")
            ]
    return found


def _beside(repository, source, *argv):
    """A new repository that reads the objects of ``source``. Every store is named, none is reached through another,
    so that it does not matter how many rounds there have been: git follows only a few of those steps."""
    repository.mkdir(parents=True)
    _git(repository, "init", "-q", *argv)
    listed = Path(repository) / _git(repository, "rev-parse", "--git-common-dir") / "objects/info/alternates"
    listed.parent.mkdir(exist_ok=True)
    listed.write_text("".join(f"{store}\n" for store in _stores(source)))


def _tree_of(repository, base, patches, files):
    """The git tree of ``base`` with ``patches``, files of diffs, applied and ``files``, {path: bytes}, put in place,
    made in an index of its own."""
    index = Path(repository) / "flow-index"
    index.unlink(missing_ok=True)
    env = os.environ | {"GIT_INDEX_FILE": str(index)}
    _git(repository, "read-tree", base, env=env)
    for patch in patches:
        _git(repository, "apply", "--cached", "--whitespace=nowarn", str(patch), env=env)
    for name, data in sorted(files.items()):
        blob = _git(repository, "hash-object", "-w", "--stdin", data=data, env=env)
        _git(repository, "update-index", "--add", "--cacheinfo", f"100644,{blob},{name}", env=env)
    tree = _git(repository, "write-tree", env=env)
    index.unlink(missing_ok=True)
    outside = [
        name
        for name in _git(repository, "diff", "--name-only", "--no-renames", base, tree).split("\n")
        if name and not name.startswith(MAY_CHANGE)
    ]
    if outside:
        raise Refused(f"what was kept changes {outside[0]}, which a kept change may not")
    return tree


def _accepted(path, name, digest):
    """The bytes of ``path``, the schema file ``name`` as ⑩ kept it: of a plugin, no link, and of that digest."""
    parts = Path(name).parts
    below = [path, *path.parents[: len(parts) + 1]]
    if not name.startswith("aklr/plugins/") or ".." in parts or any(one.is_symlink() for one in below):
        raise Refused(f"{path} is a link, or no schema file of a plugin")
    data = path.read_bytes() if path.is_file() else None
    if data is None or state.digest_bytes(data) != digest:
        raise Refused(f"{path} is not the schema file the run kept")
    return data


def _identity(tree):
    said = []
    for name, otherwise in zip(("user.name", "user.email"), NOBODY):
        done = subprocess.run(
            ["git", "-c", f"safe.directory={tree}", "-C", str(tree), "config", name],
            capture_output=True,
            text=True,
            check=False,
        )
        said.append(done.stdout.strip() or otherwise)
    return said


def _commit(context, directory, kept):
    """One commit of what was kept on the run's base, in ``directory``/repo.git; returns ``(commit, measured)``."""
    base, tree = context.fixed["tree"], context.runner["tree"]
    repository = directory / "repo.git"
    shutil.rmtree(repository, ignore_errors=True)
    _beside(repository, tree, "--bare")
    patches, files, measured, lines = [], {}, [], []
    for held_one in kept:  # ⑩'s list: the patch of a candidate, or the schema files its measurement accepted
        item = held_one["candidate"]
        if "patch" in held_one:
            patches.append(context.out / held_one["patch"])
        for name, digest in sorted(held_one.get("schemas", {}).items()):
            source = context.out / held_one["accepted"] / name
            data = _accepted(source, name, digest)
            if files.setdefault(name, data) != data:
                raise Refused(f"two of what was kept change {name}, each in its own way")
            said = {"candidate": item, "path": name, "sha256": digest}
            measured.append(said | {"source": source.relative_to(context.out).as_posix()})
        note = f": {held_one['before_merge']}" if "before_merge" in held_one else ""
        lines.append(f"- {item}{note}")
    made = _tree_of(repository, base, patches, files)
    name, email = _identity(tree)
    env = os.environ.copy()
    for role in ("AUTHOR", "COMMITTER"):
        env.setdefault(f"GIT_{role}_NAME", name)
        env.setdefault(f"GIT_{role}_EMAIL", email)
        env[f"GIT_{role}_DATE"] = context.records.run()["log"][0]["at"]  # the same run makes the same commit
    message = "feat(shepherd): keep what a run measured as faster\n\n" + "\n".join(lines) + "\n"
    commit = _git(repository, "commit-tree", made, "-p", base, "-F", "-", env=env, data=message.encode())
    _git(repository, "update-ref", "refs/heads/next", commit)
    state.provider.put(directory / "next.diff", _git(repository, "diff", "--no-renames", base, commit) + "\n")
    return commit, measured


def _files(context, stage, item):
    """``{output: {"path", "sha256"}}`` of what ``stage`` left of one candidate."""
    left = context.items(stage).get(item, {}).get("outputs", {}) if stage != "discover" else {}
    return {
        name: {"path": str(context.output(stage, name, item)), "sha256": held["sha256"]}
        for name, held in left.items()
    }


def _copy_open(directory, entries):
    """Copy under ``directory``/open the files of ``entries`` and name them from ``directory``."""
    shutil.rmtree(directory / "open", ignore_errors=True)
    copied = []
    for entry in entries:
        files = {}
        for name, held in entry.get("files", {}).items():
            source = Path(held["path"])
            linked = source.is_symlink() or (
                source.is_dir() and any(p.is_symlink() for p in source.rglob("*"))
            )
            if linked or state.digest(source) != held["sha256"]:
                raise Refused(f"{source} is not what was left of {entry['candidate']}, or holds a link")
            into = directory / "open" / f"{entry['round']}-{entry['candidate']}" / name / source.name
            into.parent.mkdir(parents=True)
            (shutil.copytree if source.is_dir() else shutil.copyfile)(source, into)
            files[name] = {"path": into.relative_to(directory).as_posix(), "sha256": held["sha256"]}
        copied.append(entry | ({"files": files} if files else {}))
    return copied


def _decided(context, decisions, round_):
    """What has been judged up to this round, one entry a candidate, and which of what was rolled back before this
    round did again, with what had changed."""
    found = state.read_json(context.output("discover", "candidates"))
    now = basis(context)
    before = context.after["decided"] if context.after else []
    entries, retried, seen = [], [], []
    for item, decision in decisions.items():
        entry = _earlier(context, item, found[item]) if context.after else None
        if entry:
            seen.append(entry)
        if entry and entry["basis"] == now:  # held: what was said then stands
            entries.append(entry)
            continue
        if entry and entry["destination"] == "rolled_back":
            changed = [name for name in now if now[name] != entry["basis"].get(name)]
            retried.append({"candidate": item, "round": entry["round"], "changed": changed})
        if decision["destination"] != "not_tried":
            said = {"candidate": item, "key": key_of(found[item]), "round": round_, "basis": now}
            said |= {name: decision[name] for name in ("destination", "reason")}
            if said["destination"] in OPEN:
                said["files"] = _files(context, decision["stage"], item)
            entries.append(said)
    return entries + [e for e in before if e not in seen], retried


def write(context, complete):
    """Leave in the run's next/ what comes after it. ``complete``: it reached the end with everything confirmed. A run
    that another one went on from keeps what that one took over."""
    directory = context.out / "next"
    if (directory / "taken.json").exists():
        return
    directory.mkdir(exist_ok=True)
    run = context.records.run()
    round_ = run.get("round", 1)
    said = {"schema": SCHEMA, "kind": "none", "round": round_, "why": "", "rehearsal": context.rehearsal}
    if not complete:
        said["why"] = "the run did not end with everything confirmed: resume it first"
    else:
        decisions = context.record("decide")[0]["facts"]["candidates"]
        kept = state.read_json(context.output("decide", "kept"))["kept"]
        untried = sorted(item for item, d in decisions.items() if d["destination"] == "not_tried")
        decided, retried = _decided(context, decisions, round_)
        run["retried"] = retried
        said |= {
            "base_commit": context.fixed["tree"],
            # the commit the first round was started on, which a person chose
            "reviewed_commit": context.after["reviewed"] if context.after else context.fixed["tree"],
            "sample": context.facts("sample")["sample"],
            "target": {name: context.config[name] for name in ("workload", "concurrency", "goal")},
            "used": run["used"],
            "limits": context.config["limits"],
            "decided": _copy_open(directory, decided),
            "not_tried": untried,
        }
        config = context.config | {"runner": str(directory / "runner.json")}
        runner = state.read_json(context.runner_file)
        if kept:
            commit, measured = _commit(context, directory, kept)
            patches = [
                {name: k[name] for name in ("candidate", "patch", "sha256", "before_merge") if name in k}
                for k in kept
                if "patch" in k
            ]
            said |= {"kind": "merge", "commit": commit, "patches": patches, "measured": measured}
            config |= {"base_commit": commit, "sample": "new", "again": False}
            runner["tree"] = str(directory / "approved")
        elif untried:
            record, attempt = context.record("discover")
            found = attempt / record["outputs"]["candidates"]["path"]
            said |= {"kind": "continue"}
            said["candidates"] = {
                "path": str(found.relative_to(context.out)),
                "sha256": record["outputs"]["candidates"]["sha256"],
                "not_analysed": record.get("facts", {}).get("not_analysed", []),
            }
            config |= {"base_commit": context.fixed["tree"], "sample": said["sample"], "again": False}
        else:
            said["why"] = "nothing was kept and nothing is left untried"
            if cut := context.record("discover")[0].get("facts", {}).get("not_analysed"):
                said["why"] += f" of what was analysed; not analysed: {', '.join(cut)}"
        if said["kind"] != "none":
            state.write_json(directory / "flow.json", config)
            state.write_json(directory / "runner.json", runner)
    state.write_json(directory / "next.json", said)
    run["next"] = state.digest(directory / "next.json")
    context.records.save_run(run)


def command(run_directory):
    at = Path(run_directory) / "next/flow.json"
    return f"python3 -m discover.flow --config {at} --out <a new directory> --after {run_directory}"


def _approval(previous, said):
    """A person's record of yes, held to the commit and the patches."""
    path = previous / "next/approval.json"
    asked = {"commit": said["commit"], "patches": [p["sha256"] for p in said["patches"]]}
    how = (
        f"read {previous / 'next/next.diff'} and write {path} as "
        f"{json.dumps(asked | {'by': '<who>', 'why': '<why>'})}"
    )
    if not path.is_file() or path.is_symlink():
        raise Refused(f"this round waits for a person: {how}")
    try:
        record = state.read_json(path)
        wrong = [name for name in ("commit",) if record[name] != asked[name]]
        wrong += [] if sorted(record["patches"]) == sorted(asked["patches"]) else ["patches"]
        wrong += [name for name in ("by", "why") if not str(record[name]).strip()]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Refused(f"{path} cannot be read ({type(error).__name__}: {error}): {how}") from error
    if wrong:
        raise Refused(f"{path} is wrong or lacks {', '.join(wrong)}: {how}")
    return record


def _approved_tree(previous, said):
    """Make the same tree once more from the base and the patches, and check the approved commit out."""
    directory = previous / "next"
    repository, approved = directory / "repo.git", directory / "approved"
    patches, files = [], {}
    for held_one in said["patches"]:
        path = previous / held_one["patch"]
        if state.digest(path) != held_one["sha256"]:
            raise Refused(f"{path} is not the patch the run kept")
        patches.append(path)
    for held_one in said["measured"]:
        path = previous / held_one["source"]
        if path.is_symlink() or state.digest(path) != held_one["sha256"]:
            raise Refused(f"{path} is not the measurement the run kept")
        files[held_one["path"]] = path.read_bytes()
    made = _tree_of(repository, said["base_commit"], patches, files)
    if made != _git(repository, "rev-parse", f"{said['commit']}^{{tree}}"):
        raise Refused("the commit is not the run's base with the patches it kept")
    if not approved.is_dir():
        part = directory / "approved.part"
        shutil.rmtree(part, ignore_errors=True)
        _beside(part, repository)
        _git(part, "checkout", "-q", "--detach", said["commit"])
        part.rename(approved)
    changed = _git(
        approved, "status", "--porcelain", "--untracked-files=no"
    )  # trusted_tree looks at what was added
    if _git(approved, "rev-parse", "HEAD") != said["commit"] or changed:
        raise Refused(f"{approved} is not the approved commit as it was checked out")


def _from(directory, entry):
    """``entry`` of the next.json in ``directory``, its files named by where they are."""
    if "files" not in entry:
        return entry
    files = {name: held | {"path": str(directory / held["path"])} for name, held in entry["files"].items()}
    return entry | {"files": files}


def as_reviewed(tree, reviewed):
    """Raises Refused unless ``tree``/benchmarks, as it lies on disk, is byte for byte what the commit ``reviewed``
    holds. ① runs it on this machine, so of a tree with kept changes it has to be what a person chose: a kept change
    may not lie there (MAY_CHANGE), and this looks."""
    held = {}
    for entry in _git(tree, "ls-tree", "-r", "-z", reviewed, "--", HOST_RUNS).split("\0"):
        if entry:
            said, name = entry.split("\t", 1)
            mode, _, blob = said.split()
            held[name] = (mode == "120000", blob)
    found, top = {}, Path(tree) / HOST_RUNS
    for directory, folders, files in os.walk(top):  # which follows no link
        for one in files + [folder for folder in folders if Path(directory, folder).is_symlink()]:
            path = Path(directory, one)
            link, data = path.is_symlink(), None
            if link:
                data = os.readlink(path).encode()
            elif path.is_file():
                data = path.read_bytes()
            blob = None if data is None else _git(tree, "hash-object", "--no-filters", "--stdin", data=data)
            found[path.relative_to(tree).as_posix()] = (link, blob)
    other = sorted(name for name in held.keys() | found.keys() if held.get(name) != found.get(name))
    if top.is_symlink() or other:
        raise Refused(
            f"{Path(tree) / (other[0] if other else HOST_RUNS)} is not what commit {reviewed[:12]} holds: this "
            "machine runs that part of the tree, and only as a person chose it"
        )


def follow(previous, config, out, resume, runner):
    """What the round in ``out`` takes over from the run in ``previous``; raises Refused where it may not start."""
    previous, out = Path(previous).resolve(), Path(out).resolve()
    if out == previous or previous in out.parents:
        raise Refused("a round has a directory of its own, not the earlier run's or one below it")
    path = previous / "next/next.json"
    try:
        run = state.read_json(previous / "flow.json")
        if not path.is_file() or state.digest(path) != run["next"]:
            raise Refused(f"{path} is not what that run wrote")
        said = state.read_json(path)
    except (OSError, ValueError, KeyError) as error:
        raise Refused(f"{previous} holds no run that ended: {type(error).__name__}: {error}") from error
    if said["kind"] == "none":
        raise Refused(f"nothing comes after that run: {said['why']}")
    if said["kind"] == "merge" and not (runner["rehearsal"] and said["rehearsal"]):
        raise Refused(NOT_SHUT_IN)
    if not (reviewed := said.get("reviewed_commit")):
        raise Refused(
            "that run does not say which commit a person chose to start from: older programs wrote it"
        )
    round_ = said["round"] + 1
    if round_ > config["limits"]["rounds"]:
        raise Refused(
            f"limits.rounds is {config['limits']['rounds']} and this would be round {round_}: raise it in the "
            "configuration to go on"
        )
    other = [name for name, value in said["target"].items() if config[name] != value]
    wanted = {"base_commit": said["commit" if said["kind"] == "merge" else "base_commit"]}
    wanted["sample"] = "new" if said["kind"] == "merge" else said["sample"]
    other += [name for name, value in wanted.items() if config.get(name) != value]
    if other:
        raise Refused(f"the configuration differs from the round that comes after in: {', '.join(other)}")
    taken = previous / "next/taken.json"
    holder = Path(state.read_json(taken)["out"]) if taken.is_file() else None
    if holder and holder != out and (holder / "flow.json").is_file():  # one that never started holds nothing
        raise Refused(f"one run has one next round, and {holder} went on from it")
    if resume and holder != out:
        raise Refused(f"{out} is not a round that went on from {previous}")
    if said["kind"] == "merge":
        _approval(previous, said)
        _approved_tree(previous, said)
    if wanted["base_commit"] != reviewed:  # the round's tree holds what was kept
        as_reviewed(runner["tree"], reviewed)
    state.write_json(taken, {"out": str(out)})
    after = {name: said[name] for name in ("kind", "used")}
    after["decided"] = [_from(previous / "next", entry) for entry in said["decided"]]
    after |= {"round": round_, "previous": str(previous), "sha256": run["next"], "reviewed": reviewed}
    after["raised"] = sorted(n for n, v in config["limits"].items() if v != said["limits"].get(n))
    if said["kind"] == "continue":
        after["candidates"] = said["candidates"] | {"path": str(previous / said["candidates"]["path"])}
    return after

"""The samples a runner keeps that were taken here: each sealed in a directory of its own and listed in the runner's
samples.json, which discover.job reads. Only a sample that passed admission is kept, and only under the AITER that its
own record says it was taken with (manifest.json, ``aiter.source``): the plan's is not taken in its place.

Each entry says which provider of machines made it and whether stand-ins had a part in it. A runner that rehearses and
one that samples never answer each other's requests with a kept sample, and a kept sample is used again only while its
sealed record still holds everything admission has to have checked now.

A sample's id is computed from what it is (IDENTITY): the measurement that was asked for, and the sums of the files that
were sampled, of the step times and of admission's record. The same files with any of these different are another
sample, with another id and another record. A kept sample answers a request only where everything a request settles
(SAME) is the same, and only while its files are still those the sums were taken of.
"""

import fcntl
import json
import os
import re
import shutil
import time
from pathlib import Path

from discover import verdicts

SAME = (
    "workload",
    "concurrency",
    "commit",
    "image_digest",
    "aiter_stack",
    "recipe_sha256",
    "provider",
    "stand_in",
)
IDENTITY = (*SAME, "capture_sums_sha256", "step_time_sha256", "admission_sha256")
CHANGED = "A kept sample was changed after it was sealed: the runner's owner has to look."
COMMIT = re.compile(r"[0-9a-f]{7,40}")  # full, or abbreviated as a version string gives it


class Refused(Exception):
    """A sample that is not kept or not used. The message may be said outside the runner."""


def samples_of(listed):
    try:
        said = json.loads(Path(listed).read_text())["samples"]
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        raise Refused("The runner's list of kept samples cannot be read.") from error
    if not isinstance(said, list) or not all(isinstance(entry, dict) for entry in said):
        raise Refused("The runner's list of kept samples cannot be read.")
    return said


def image_digest(image):
    return image.rsplit("@", 1)[-1]


def name_of(entry):
    return f"s-{verdicts.digest(verdicts.canonical({name: entry[name] for name in IDENTITY}))[:16]}"


def files_of(directory):
    """Every file below ``directory``, which holds files and directories and nothing else: a link names a place."""
    out = []
    for at, directories, files in os.walk(directory):
        for name in directories + files:
            path = Path(at, name)
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise Refused("The sample holds something that is neither a file nor a directory.")
        out += [Path(at, name) for name in files]
    return out


def sums_of(directory):
    """One line ``<sha256>  <path below directory>`` per file, in the order of the paths."""
    named = {path.relative_to(directory).as_posix(): path for path in files_of(directory)}
    return "".join(f"{verdicts.digest(named[name].read_bytes())}  {name}\n" for name in sorted(named))


BASELINE = "baseline_results.json"


def digest_of(directory):
    """What names everything a capture holds: the sum of its list of sums."""
    return verdicts.digest(sums_of(directory).encode())


def verify(entry):
    """Refused unless the kept files are still the ones the entry was made of."""
    try:
        sums = Path(entry["sha256"])
        kept, capture = sums.parent, Path(entry["capture"])
        listed = sums_of(capture)
        same = (
            entry["id"] == name_of(entry)
            and capture == kept / "capture"
            and sums.read_text() == listed
            and verdicts.digest(listed.encode()) == entry["capture_sums_sha256"]
            and verdicts.digest((kept / "step_time.json").read_bytes()) == entry["step_time_sha256"]
            and verdicts.digest((kept / "admission.json").read_bytes()) == entry["admission_sha256"]
        )
    except (OSError, ValueError, KeyError, TypeError, Refused) as error:
        raise Refused(CHANGED) from error
    if not same:
        raise Refused(CHANGED)


def shortfall(entry, tree=None):
    """What the sealed records of a verified entry do not meet of what has to hold now: the names to say, or None.
    ``tree``: the AKLR checkout whose stack.json holds it now, where that is not the one the entry lists."""
    tree = tree or (entry.get("tree") or {}).get("path")
    kept = Path(entry["sha256"]).parent
    admission, step_time = verdicts.read(kept / "admission.json"), verdicts.read(kept / "step_time.json")
    if fault := verdicts.admission_fault(admission, entry["capture_sums_sha256"], entry["step_time_sha256"]):
        return fault[0] or ["its admission record"]
    if verdicts.step_time_fault(step_time):
        return ["its step times"]
    if admission.get("stand_in") and entry.get("stand_in") is not True:
        return ["a record that is not a stand-in's"]
    manifest = verdicts.read(kept / "capture/manifest.json")
    if registered_of(manifest) != entry.get("registered_sha256"):
        return ["its record of the registration"]
    try:
        served = served_aiter(manifest, entry.get("aiter_stack"), entry.get("stand_in") is True, tree)
    except Refused:
        served = None
    # what the entry lists is what the reply repeats: it has to be what the sealed record says
    if served is None or entry.get("aiter_served") != served:
        return ["its record of the AITER"]
    return None


def find(listed, plan, tree=None):
    """``(entry, lacking)``: the newest kept sample of the measurement ``plan`` settles that is verified and still passes,
    or None; and what the newer ones that do not pass lack. ``tree``: the runner's checkout of the plan's commit."""
    wanted = {name: plan[name] for name in SAME if name != "image_digest"}
    wanted["image_digest"] = image_digest(plan["image"])
    lacking = []
    for entry in reversed(samples_of(listed)):
        # not one of SAME: entries kept before there were registrations do not hold it, and their names stay theirs
        if not all(entry.get(name) == wanted[name] for name in SAME) or entry.get(
            "registered_sha256"
        ) != plan.get("registered_sha256"):
            continue
        sums = entry.get("sha256")
        if not isinstance(sums, str) or not Path(sums).parent.is_dir():
            continue  # the owner took the whole sample away
        verify(entry)
        if lacks := shortfall(entry, tree):
            lacking += [name for name in lacks if name not in lacking]
            continue
        return entry, lacking
    return None, lacking


def stack_commit(tree):
    """The commit of AITER that stack.json of the AKLR checkout ``tree`` names, or None."""
    said = verdicts.read(Path(tree) / "stack.json") if tree else None
    commit = said.get("aiter") if isinstance(said, dict) else None
    return commit if isinstance(commit, str) and COMMIT.fullmatch(commit) else None


def same_commit(one, other):
    """Whether two commit ids, of which either may be abbreviated, name the same one."""
    return one.startswith(other) or other.startswith(one)


def served_aiter(manifest, stack, stand_in, tree):
    """What a sample's ``manifest`` records of the AITER it was taken with, where that is the ``stack`` ("image" or
    "stack") one that was asked for and the record says which build it was: its version, the path it was installed at
    and a commit of it, which only a stand-in's sample does without. What the record says twice has to agree, and
    stack.json's AITER has to be at the commit that ``tree``'s stack.json names. Refused otherwise."""
    said = manifest.get("aiter") if isinstance(manifest, dict) else None
    source = said.get("source") if isinstance(said, dict) else None
    if source not in ("image", "stack"):
        raise Refused("The sample does not record which AITER it was taken with.")
    if source != stack:
        raise Refused(f"The sample was taken with the {source} AITER and the plan asked for the {stack} one.")
    served = {name: said.get(name) for name in ("version", "path")}
    if not all(isinstance(value, str) and value.strip() for value in served.values()):
        raise Refused("The sample does not record the version and the installed path of its AITER.")
    by_check = said.get("dependency_check")
    by_check = by_check if isinstance(by_check, dict) else {}
    # ``commit`` is the package's own, which the server's processes reported; the dependency check only lists one
    for name, commit in (("commit", said.get("commit")), ("listed_commit", by_check.get("commit"))):
        if isinstance(commit, str) and COMMIT.fullmatch(commit):
            served[name] = commit
    if by_check.get("from") not in (None, source):
        raise Refused(f"The sample records the {source} AITER, and its dependency check says another.")
    if said.get("replaced_by_install") not in (None, source == "stack"):
        raise Refused(f"The sample records the {source} AITER, and what the install replaced says otherwise.")
    if by_check.get("version") not in (None, served["version"]):
        raise Refused("The sample records two different versions of its AITER.")
    commits = [served[name] for name in ("commit", "listed_commit") if name in served]
    if len(commits) == 2 and not same_commit(*commits):
        raise Refused("The sample records two different commits of its AITER.")
    if source == "stack" and commits:
        wanted = stack_commit(tree)
        if not wanted or not all(same_commit(commit, wanted) for commit in commits):
            raise Refused("The sample records the stack AITER at a commit that stack.json does not name.")
    if not stand_in:
        if source == "stack" and "commit" not in served:
            raise Refused("The sample was taken with the stack AITER, which names no commit of its own.")
        if "commit" not in served and "listed_commit" not in served:
            raise Refused("The sample records no commit of its AITER.")
    return served


def seal(directory):
    """Make ``directory`` and all below it read-only."""
    for path in sorted(Path(directory).rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    Path(directory).chmod(0o555)


def checked(made, plan, tree):
    """``(phases, sum of the capture, admission.json, step_time.json, the AITER it records)`` of the sample below
    ``made``, the two files as the bytes that were judged, or Refused."""
    records = {}
    for name in ("admission.json", "step_time.json"):
        if (made / name).is_symlink() or not (made / name).is_file():
            raise Refused(f"The sample has no {name}.")
        records[name] = (made / name).read_bytes()
    try:
        admission, step_time = (json.loads(records[name]) for name in ("admission.json", "step_time.json"))
    except (ValueError, RecursionError) as error:
        raise Refused("The sample's admission record or step times cannot be read.") from error

    sums = digest_of(made / "capture")
    if verdicts.admission_fault(admission, sums, verdicts.digest(records["step_time.json"])):
        raise Refused("The sample did not pass admission.")
    if verdicts.step_time_fault(step_time):
        raise Refused("The sample's step times cannot be used.")

    manifest = verdicts.read(made / "capture/manifest.json")
    windows = manifest.get("windows") if isinstance(manifest, dict) else None
    if not isinstance(windows, list) or not all(
        isinstance(window, dict) and isinstance(window.get("phase"), str) for window in windows
    ):
        raise Refused("The sample has no readable manifest.")
    asked = (plan["workload"], plan["concurrency"])
    if (manifest.get("workload"), manifest.get("requests_in_flight")) != asked:
        raise Refused("The sample is not of the workload and concurrency that were asked for.")
    if registered_of(manifest) != plan.get("registered_sha256"):
        raise Refused("The sample is not of the registration the plan was made from.")
    served = served_aiter(manifest, plan["aiter_stack"], plan["stand_in"], tree)
    framework = plan["workload"].split("/")[2]
    if missing := [n for n in (framework, "aiter") if not (made / "capture/sources" / n).is_dir()]:
        raise Refused(f"The sample holds no copy of the served source of: {', '.join(missing)}.")
    phases = sorted({window["phase"] for window in windows})
    return phases, sums, records["admission.json"], records["step_time.json"], served


def at_checkouts(entry, tree, stack_aiter):
    """``entry`` with the checkouts the runner has: the tree the sample was served from, and, for a sample taken on the
    image's own AITER where the runner keeps a checkout of the one stack.json names, that one to compare with."""
    entry = {name: value for name, value in entry.items() if name != "stack_aiter"}
    entry["tree"] = {"path": str(Path(tree).resolve())}
    if entry["aiter_stack"] == "image" and stack_aiter:
        entry["stack_aiter"] = {"path": str(Path(stack_aiter).resolve())}
    return entry


def registered_of(manifest):
    """The digest of the registration a sample's manifest names, or None."""
    said = manifest.get("registered") if isinstance(manifest, dict) else None
    return said.get("sha256") if isinstance(said, dict) else None


def add(listed, directory, made, plan, tree, stack_aiter=None):
    """Keep the sample below ``made`` (capture/, admission.json, step_time.json) and list it. Returns its entry."""
    made, directory = Path(made), Path(directory).resolve()
    phases, sums, admission, step_time, served = checked(made, plan, tree)
    framework = plan["workload"].split("/")[2]
    entry = {
        **{name: plan[name] for name in SAME if name != "image_digest"},
        "image": plan["image"],
        "image_digest": image_digest(plan["image"]),
        "capture_sums_sha256": sums,
        "step_time_sha256": verdicts.digest(step_time),
        "admission_sha256": verdicts.digest(admission),
    }
    name = name_of(entry)
    kept = directory / name
    if plan.get("registered_sha256"):
        entry["registered_sha256"] = plan["registered_sha256"]
    entry = {
        "id": name,
        **entry,
        "capture": str(kept / "capture"),
        "sha256": str(kept / "SHA256SUMS"),
        "aiter_served": served,
        framework: {"path": str(kept / "capture/sources" / framework)},
        "aiter": {"path": str(kept / "capture/sources/aiter")},
        "phases": phases,
        "taken": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    entry = at_checkouts(entry, tree, stack_aiter)
    directory.mkdir(parents=True, exist_ok=True)
    listed = Path(listed)
    with open(f"{listed}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        samples = samples_of(listed)
        if same := next((other for other in samples if other.get("id") == name), None):
            verify(same)
            return same
        if not kept.exists():  # else a run ended before it listed it: it is held to the same as a new one
            partial = directory / f"{name}.partial"
            shutil.rmtree(partial, ignore_errors=True)
            shutil.copytree(made / "capture", partial / "capture")
            (partial / "admission.json").write_bytes(admission)
            (partial / "step_time.json").write_bytes(step_time)
            (partial / "SHA256SUMS").write_text(sums_of(partial / "capture"))
            (partial / "plan.json").write_text(json.dumps(plan, indent=1))
            # the two measurements without the profiler: what a later change is compared against
            measured = made / "baseline" / "results.json"
            if measured.is_file() and not measured.is_symlink():
                shutil.copyfile(measured, partial / BASELINE)
            partial.rename(kept)
            seal(kept)
        verify(entry)  # the copy is what was judged
        new = listed.with_name(f"{listed.name}.new")
        new.write_text(json.dumps({"samples": [*samples, entry]}, indent=1))
        os.replace(new, listed)
    return entry

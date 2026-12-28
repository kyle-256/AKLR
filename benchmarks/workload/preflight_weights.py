# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Are the weights a server will load in the hub cache, at the revision it will take, and may they be used: part of
the dependency check (preflight.py). Nothing is downloaded and no weight is read: files are looked for by name."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

try:
    from . import preflight_license as licensing
except ImportError:  # run as a file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import preflight_license as licensing

NAME = re.compile(r"[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?")
REVISION = re.compile(r"\w[\w.-]*")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt")
SHARD = re.compile(r"(.*)-(\d{5})-of-(\d{5})(\.safetensors|\.bin|\.gguf|\.pt)$")
# numbered, with whatever number of digits: what SHARD does not read of these is said, and taken as unnumbered
ANY_SHARD = re.compile(r"-\d+-of-\d+(\.safetensors|\.bin|\.gguf|\.pt)$")
CARD_BYTES = 1 << 16
# how a license identifier is written, and the words that stand where none is named
LICENSE_ID = re.compile(r"(?=[0-9._+-]*[A-Za-z])[A-Za-z0-9][A-Za-z0-9._+-]*")
NOT_A_LICENSE = {
    "other",
    "unknown",
    "none",
    "null",
    "n-a",
    "na",
    "tbd",
    "todo",
    "pending",
    "undefined",
    "unspecified",
    "unlicensed",
    "true",
    "false",
    "yes",
    "no",
}
# a top-level line of a model card's front matter, and a value that ends on its line
KEY_LINE = re.compile(r"([A-Za-z_][\w.-]*)[ \t]*:(?:[ \t]+(.*))?$")
ENDED = re.compile(r"""("(?:[^"\\]|\\.)*"|'(?:[^']|'')*'|\[.*\]|\{.*\})([ \t]+#.*)?""")
HEADER_BYTES = 100 << 20  # a safetensors header is at most this
# the bits of one element of each safetensors dtype; a tensor of a dtype that is not here is not held against its shape
DTYPE_BITS = {
    "F4": 4,
    **dict.fromkeys(("F6_E2M3", "F6_E3M2"), 6),
    **dict.fromkeys(("BOOL", "U8", "I8", "F8_E4M3", "F8_E4M3FNUZ", "F8_E5M2", "F8_E5M2FNUZ", "F8_E8M0"), 8),
    **dict.fromkeys(("I16", "U16", "F16", "BF16"), 16),
    **dict.fromkeys(("I32", "U32", "F32"), 32),
    **dict.fromkeys(("I64", "U64", "F64", "C64"), 64),
}
# what reading a file that is not what it should be can raise: whatever it is, the file is not verified
UNREADABLE = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError)
# said with every result, so that "present" is not read as "the weights are right"
CHECKED = "file names, sizes and safetensors headers; no tensor data is read or hashed"


def server_files():
    """benchmarks/utils/files.py: the servers' own way to the snapshot a hub cache holds."""
    source = Path(__file__).resolve().parents[1] / "utils" / "files.py"
    spec = importlib.util.spec_from_file_location("preflight_server_files", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def option(command: list[str], name: str) -> str | None:
    """The value a launch command gives `name`, as `name value` or `name=value`; None without it."""
    for index, arg in enumerate(command):
        if arg == name and index + 1 < len(command):
            return command[index + 1]
        if arg.startswith(f"{name}="):
            return arg[len(name) + 1 :]
    return None


def drafts(command: list[str]) -> list[dict]:
    """The draft models a launch command names. ValueError when its speculative config is not JSON."""
    out = []
    if path := option(command, "--speculative-draft-model-path"):
        out.append({"repo": path, "revision": option(command, "--speculative-draft-model-revision")})
    if config := option(command, "--speculative-config"):
        held = json.loads(config)
        if isinstance(held, dict) and held.get("model"):
            out.append({"repo": str(held["model"]), "revision": held.get("revision")})
    return out


def named(asked, from_recipe: list[dict]) -> list[dict]:
    """What to look for: the request's weights and the recipe's draft models, each repository and revision once.
    ValueError when the request's are not {"repo", "revision"} entries."""
    listed = [asked] if isinstance(asked, dict) else list(asked or [])
    if not all(isinstance(item, dict) and isinstance(item.get("repo"), str) for item in listed):
        raise ValueError('weights must be {"repo": name, "revision": commit or absent}, or a list of them')
    out: dict = {}
    for role, items in (("model", listed), ("draft", from_recipe)):
        for item in items:
            repo, revision = item["repo"], item.get("revision")
            if "${" not in repo:  # the run's own placeholder: the request names what it stands for
                out.setdefault((repo, revision), {"repo": repo, "revision": revision, "role": role})
    # a repository named both with and without a revision is the pinned one
    return [
        entry
        for (repo, revision), entry in out.items()
        if revision or not any(other == repo and pinned for other, pinned in out)
    ]


def once_each(pairs: list) -> dict:
    """A JSON object of a header, which says every key once: a later one would silently replace the first."""
    held: dict = {}
    for key, value in pairs:
        if key in held:
            raise ValueError(f"its header names {key} twice")
        held[key] = value
    return held


def safetensors_held(path: Path, notes: list[str]) -> tuple[int, list[str]]:
    """(the bytes of tensors a safetensors file holds, their names). ValueError when its size is not what its header
    promises, or a tensor is not as long as its shape and type make it; only the header is read. `notes` is told of a
    type whose length is not known here."""
    size = path.stat().st_size
    with path.open("rb") as file:
        length = int.from_bytes(file.read(8), "little")
        if not 0 < length <= min(HEADER_BYTES, size - 8):
            raise ValueError("its header does not fit the file")
        header = json.loads(file.read(length), object_pairs_hook=once_each)
    names = [name for name in header if name != "__metadata__"]
    ends = []
    for name in names:
        begin, end = header[name]["data_offsets"]
        dtype = header[name]["dtype"]
        if bits := DTYPE_BITS.get(dtype):
            stated = bits * math.prod(header[name]["shape"])
            if stated != 8 * (end - begin):
                raise ValueError(f"{name} is {end - begin} bytes, its shape and type make {stated / 8:g}")
        elif (note := f"tensors of dtype {dtype} are not held against their shapes") not in notes:
            notes.append(note)
        ends.append(end)
    if not ends:
        raise ValueError("it holds no tensor")
    if 8 + length + max(ends) != size:
        raise ValueError(f"{size} bytes, its header promises {8 + length + max(ends)}")
    return max(ends), names


def file_problem(path: Path, notes: list[str]) -> tuple[str | None, int, list[str] | None]:
    """(why a weight file cannot be taken as there, the bytes of tensors its header promises, their names); no names
    where the file has no header read here."""
    if not path.is_file():
        return f"{path.name} is not there", 0, None
    try:
        if path.stat().st_size == 0:
            return f"{path.name} is empty", 0, None
        return (None, *(safetensors_held(path, notes) if path.suffix == ".safetensors" else (0, None)))
    except UNREADABLE as error:
        return f"{path.name} cannot be taken as whole ({error})", 0, None


def numbered_sets(names: list[str], notes: list[str]) -> dict:
    """{(stem, count, suffix): the numbers there are} of the names numbered as name-00001-of-00002."""
    sets: dict = {}
    for name in names:
        if found := SHARD.match(name):
            sets.setdefault((found[1], int(found[3]), found[4]), set()).add(int(found[2]))
        elif ANY_SHARD.search(name):
            note = "shard numbers that are not of five digits are not checked"
            notes += [] if note in notes else [note]
    return sets


def shard_name(stem: str, at: int, count: int, suffix: str) -> str:
    return f"{stem}-{at:05d}-of-{count:05d}{suffix}"


def say_odd_ends(stem: str, count: int, numbers: set, notes: list[str]) -> None:
    """Numbers that do not go from 0 or 1 through the count the names state: exporters differ, so it is only said."""
    first, last = min(numbers), max(numbers)
    if first > 1 or last - first + 1 != count:
        notes.append(f"{stem}-*-of-{count:05d} is numbered from {first} to {last}")


def index_problems(path: Path, index: Path, notes: list[str]) -> list[str]:
    """What the shards an index names lack: a shard that is not whole, a tensor its shard does not hold, a tensor of a
    shard that the index does not put there. The index is taken at its word on which shards there are: the numbers in
    their names only show a hole between the ones it names. `notes` is told of ends that do not agree with the count
    in the names, and of a total_size that is not what the shards' tensors come to. Neither is a lack: exporters count
    from 0 or from 1, and write other things in total_size (the sizes of the files, headers and all, or the figure of
    another model) beside weights that are whole."""
    try:
        held = json.loads(index.read_text())
        named = {str(tensor): str(shard) for tensor, shard in held["weight_map"].items()}
        total = (held.get("metadata") or {}).get("total_size")
        total = None if total is None else int(total)
    except UNREADABLE:
        return [f"{index.name} cannot be read"]
    shards = sorted(set(named.values()))
    if not shards:
        return [f"{index.name} names no shard"]
    lacking, data, holds = [], 0, {}  # holds: shard -> the names in its header
    inside = [s for s in shards if not Path(s).is_absolute() and ".." not in Path(s).parts]
    lacking += [f"{shard} is outside the snapshot" for shard in shards if shard not in inside]
    for (stem, count, suffix), numbers in sorted(numbered_sets(inside, notes).items()):
        for at in sorted(set(range(min(numbers), max(numbers) + 1)) - numbers)[:1]:
            hole = shard_name(stem, at, count, suffix)
            said = f"{index.name} names nothing of {hole}, which lies between shards it names"
            lacking.append(said if (path / hole).is_file() else f"{hole} is not there")
        say_odd_ends(stem, count, numbers, notes)
    for shard in inside:
        problem, size, names = file_problem(path / shard, notes)
        lacking += [problem] if problem else []
        data += size
        if names is not None:
            holds[shard] = set(names)
    if lacking:
        return lacking
    absent = sorted(t for t, shard in named.items() if shard in holds and t not in holds[shard])
    if absent:
        which = f"such as {absent[0]} of {named[absent[0]]}"
        lacking.append(f"{index.name} names {len(absent)} tensor(s) that their shard does not hold, {which}")
    unnamed = sorted((t, shard) for shard, names in holds.items() for t in names if named.get(t) != shard)
    if unnamed:
        which = f"such as {unnamed[0][0]} of {unnamed[0][1]}"
        lacking.append(f"{index.name} does not put {len(unnamed)} tensor(s) where a shard has them, {which}")
    if not lacking and total is not None and len(holds) == len(shards) and total != data:
        notes.append(f"{index.name} says total_size {total} where the tensors come to {data} bytes")
    return lacking


def missing_files(path: Path, notes: list[str]) -> list[str]:
    """What a snapshot lacks to be loaded, as far as names, sizes and headers show; `notes` is told what is odd and
    no lack."""
    config = next((path / n for n in ("config.json", "params.json") if (path / n).is_file()), None)
    try:
        lacking = [] if config and isinstance(json.loads(config.read_text()), dict) else ["config.json"]
    except UNREADABLE:
        lacking = [f"{config.name} cannot be read"]
    lacking += [f"{f.name} is an unfinished download" for f in sorted(path.glob("*.incomplete"))]
    indexes = sorted(path.glob("*.index.json"))
    if indexes:
        gaps = [index_problems(path, index, notes) for index in indexes]
        return lacking + (gaps[0] if all(gaps) else [])  # one complete set of shards is enough
    files = sorted(f for suffix in WEIGHT_SUFFIXES for f in path.glob(f"*{suffix}"))
    if not files:
        return [*lacking, "there is no weight file"]
    lacking += [problem for f in files if (problem := file_problem(f, notes)[0])]
    # with no index, name-00001-of-00002 says how many there have to be; exporters count from 0 or from 1
    for (stem, count, suffix), numbers in sorted(numbered_sets([f.name for f in files], notes).items()):
        first = 0 if 0 in numbers else 1
        if gone := sorted(set(range(first, first + count)) - numbers):
            lacking.append(f"{shard_name(stem, gone[0], count, suffix)} is not there")
        else:
            say_odd_ends(stem, count, numbers, notes)
    return lacking


def comment_free(text: str) -> str:
    return re.sub(r"(^|[ \t])#.*$", "", text).strip()


def scalar(text: str) -> str | None:
    """The string a one-line YAML scalar is; None for any other form."""
    if quoted := re.fullmatch(r"""(["'])(.*?)\1([ \t]+#.*)?""", text):
        return None if quoted[1] in quoted[2] or "\\" in quoted[2] else quoted[2].strip()
    text = comment_free(text)
    return None if text.startswith(tuple("\"'[]{}&*!|>%@`")) else text


def strings_of(value: str, below: list[str]) -> list[str] | None:
    """The strings a key holds as a scalar, a flow list or a block list; None for any other form. `value` is what
    stands beside the key, `below` the lines up to the next key."""
    below = [line for line in below if comment_free(line)]
    if not comment_free(value):
        items = [re.fullmatch(r"([ \t]*)-(?:[ \t]+(.*))?", line) for line in below]
        if not all(items) or len({item[1] for item in items}) > 1:
            return None
        said = [scalar((item[2] or "").strip()) for item in items]
    elif below:  # the value goes on over more lines
        return None
    elif flow := re.fullmatch(r"\[(.*)\]([ \t]+#.*)?", value):
        said = [scalar(item.strip()) for item in flow[1].split(",")]
    else:
        said = [scalar(value)]
    return None if None in said else said


def model_card(path: Path) -> dict | None:
    """{"license", "stated", "gated": [keys]} from the front matter of a snapshot's README.md; None without one.
    "license" is None, and "stated" empty, unless the front matter is closed and `license` and `license_name` are written
    in a form read here and each once or alike. "stated" is every value the two give, lowercase; "license" the license
    identifiers among them, `license_name`'s before `license`'s, or None where there is none."""
    card = path / "README.md"
    if not card.is_file():
        return None
    with card.open(encoding="utf-8-sig", errors="replace") as file:
        lines = file.read(CARD_BYTES).split("\n")
    if lines[0].rstrip() != "---":
        return None
    end = next((at for at, line in enumerate(lines[1:], 1) if line.rstrip() == "---"), None)
    readable, entries = end is not None, []  # entries: (key, the value beside it, the lines below)
    for line in lines[1:end]:
        if found := KEY_LINE.match(line):
            value = (found[2] or "").strip()
            readable = readable and not (value.startswith(tuple("\"'[{")) and not ENDED.fullmatch(value))
            entries.append((found[1], value, []))
        elif entries and line.startswith((" ", "\t", "-")):
            entries[-1][2].append(line)
        elif comment_free(line):
            readable = False
    said: dict = {}
    for key, value, below in entries:
        if key in ("license", "license_name"):
            now = strings_of(value, below)
            readable = readable and now is not None and said.get(key, now) == now
            said[key] = now
    names: list = []
    if readable:
        for key in ("license_name", "license"):
            names = names or [
                name
                for name in said.get(key, [])
                if LICENSE_ID.fullmatch(name) and name.lower() not in NOT_A_LICENSE
            ]
    gated = sorted({key for key, _, _ in entries if key.startswith("extra_gated_")})
    stated = [name.lower() for values in said.values() for name in values] if readable else []
    return {"license": ", ".join(names) or None, "stated": list(dict.fromkeys(stated)), "gated": gated}


def look(weight: dict, hub: Path | None, accepted: list) -> dict:
    """One repository (or local directory) in the cache: present, missing, restricted or deferred."""
    repo, revision = weight["repo"], weight["revision"]
    entry = weight | {"resolved": None, "license": None}
    local = repo.startswith("/")
    if not local and (not NAME.fullmatch(repo) or (revision and not REVISION.fullmatch(str(revision)))):
        return entry | {"status": "missing", "why": "not a repository name and revision"}
    if local and not Path(repo).is_dir():
        return entry | {"status": "deferred", "why": "the directory is not visible here"}
    if not local and (hub is None or not hub.is_dir()):
        return entry | {"status": "deferred", "why": "the weight cache is not visible here"}
    if local:
        path = Path(repo)
    else:
        try:
            path = server_files().snapshot({"repo": repo, "revision": revision}, hub)
        except (RuntimeError, OSError) as error:
            return entry | {"status": "missing", "why": str(error)}
        entry["resolved"] = path.name
    notes: list[str] = []
    lacking = missing_files(path, notes)
    if not local:  # huggingface_hub leaves this beside a blob it has not finished
        blobs = sorted(path.parent.parent.glob("blobs/*.incomplete"))
        lacking += [f"blobs/{f.name} is an unfinished download" for f in blobs]
    if lacking:
        more = f"; and {len(lacking) - 3} more" if len(lacking) > 3 else ""
        return entry | {"status": "missing", "why": f"{path.name[:12]}: {'; '.join(lacking[:3])}{more}"}
    try:
        card = model_card(path) or {"license": None, "stated": [], "gated": []}
    except UNREADABLE as error:
        return entry | {"status": "missing", "why": f"the model card cannot be read ({error})"}
    entry["license"] = card["license"]
    basis, why, terms = licensing.admit(path, card, repo, entry["resolved"], accepted)
    entry |= {"admitted": basis, "license_sha256": terms}
    said = f"{'directory' if local else 'snapshot'} {path.name[:12]}"
    if not local and not revision:
        said += ", no pinned revision: this is what the server takes now"
    said += "".join(f", {note}" for note in notes)
    said += f", admitted: {basis}" if basis else ""
    # last among the facts: a reader of the printed line takes what follows ", license " for the names
    said += f", license {card['license']}" if card["license"] else ", the cache names no license"
    if not basis:
        return entry | {"status": "restricted", "why": f"{said}; {why}"}
    return entry | {"status": "present", "why": said}


def judge(wanted: list[dict], hub: Path | None, accepted=()) -> dict:
    """{"status", "repos", "checked"}. The status: "missing" or "restricted" (stop), "deferred" (look again where the cache
    is), "not_named" (the request names no model, whatever else was found) or "present"."""
    # only a list accepts anything: in a string, "in" would take a part of a name for the whole
    listed = list(accepted) if isinstance(accepted, (list, tuple, set, frozenset)) else []
    repos = [look(weight, hub, listed) for weight in wanted]
    status = next(
        (s for s in ("missing", "restricted", "deferred") if any(r["status"] == s for r in repos)), None
    )
    if status is None:
        status = "present" if any(r["role"] == "model" for r in repos) else "not_named"
    return {"status": status, "repos": repos, "checked": CHECKED}

"""What a person concluded by reading both sides' source: whether the floors and epsilons of one function of the
framework and of one contract agree where a sampled call goes. rank.py reads it from the file that whoever runs the
ranking names (--verified). The jobs that answer the questions do not get the file, and nothing in an answer is read as
one.

{"schema": "aklr-verified-constants/1", "records": [{
    "contract": "name@1.0",
    "native": {"package": "sglang", "file": "sglang/...py", "function": "name"},
    "sources": {"sglang": {"sglang/...py": "<sha256>"}, "aklr": {"aklr/...py": "<sha256>"}},
    "through": [{"package": "aiter", "file": "aiter/...py", "function": "name"}],
    "not_through": [],
    "params": {"x": "xq"},
    "constants": ["1e-30"],
    "verdict": "agree" or "differ",
    "difference": "what differs and by how much (with differ)",
    "basis": ["file:line what it shows"],
    "by": "who read it"
}]}

A record applies to a part of a question only while all of it still holds: its contract; the file and function of its
call_site; the digest of every source file the conclusion was read from, of both sides; every sampled stack through the
function, of each item the part covers, passes every function of "through" and none of "not_through"; the params; and
the program read no constant that the record does not name. Where one of these fails, the part is compared as before.

A file of "aiter" that did not come with the sample, such as the C++ of a kernel, is read from the commit that
--aiter-repo and --aiter-commit name. The commit counts only where it holds every Python file of AITER that did come
with the sample. Without the two, such a file cannot be read."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

SCHEMA = "aklr-verified-constants/1"
VERDICTS = ("agree", "differ")
REQUIRED = {"contract", "native", "sources", "constants", "verdict", "basis", "by"}
OPTIONAL = {"through", "not_through", "params", "difference"}
PLACE = {"package", "file", "function"}


def is_text(said):
    return isinstance(said, str) and bool(said.strip())


def is_place(said):
    return isinstance(said, dict) and set(said) == PLACE and all(is_text(v) for v in said.values())


def fault_of(record):
    """What is wrong with a record as it is written, or None."""
    if not isinstance(record, dict) or (missing := REQUIRED - set(record)):
        return f"it lacks {', '.join(sorted(missing))}" if isinstance(record, dict) else "it is not an object"
    if unknown := set(record) - REQUIRED - OPTIONAL:
        return f"it has {', '.join(sorted(unknown))}, which means nothing here"
    native, sources = record["native"], record["sources"]
    if not is_place(native):
        return "native does not name a package, a file and a function"
    if not (isinstance(sources, dict) and all(isinstance(v, dict) and v for v in sources.values())):
        return "sources is not {package: {file: sha256}}"
    if "aklr" not in sources or not set(sources) - {"aklr"}:
        return "sources does not name files of both sides"
    if native["file"] not in sources.get(native["package"], {}):
        return "the file of the native function is not among its sources"
    if not all(is_place(p) for key in ("through", "not_through") for p in record.get(key, [])):
        return "through and not_through list {package, file, function}"
    if record["verdict"] not in VERDICTS:
        return f"verdict is none of {', '.join(VERDICTS)}"
    if record["verdict"] == "differ" and not is_text(record.get("difference")):
        return "a record that says the two differ says in difference what and by how much"
    if not (isinstance(record["constants"], list) and all(is_text(v) for v in record["constants"])):
        return "constants is not a list of the values"
    if not (
        isinstance(record["basis"], list) and record["basis"] and all(is_text(v) for v in record["basis"])
    ):
        return "basis is empty"
    if not (is_text(record["contract"]) and is_text(record["by"])):
        return "contract or by is empty"
    return None


def git(repository, *arguments):
    """git's answer about a repository that is only read, in bytes, or None. Neither its settings nor this process's
    environment decide what is seen, and nothing is fetched for it."""
    command = ["git", "--no-replace-objects", "--no-optional-locks"]
    command += [
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.hooksPath=/dev/null",
        "-C",
        str(repository),
        *arguments,
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {"GIT_NO_LAZY_FETCH": "1"}
    done = subprocess.run(command, capture_output=True, timeout=120, check=False, env=env)
    return done.stdout if done.returncode == 0 else None


class Commit:
    """The files of the commit of AITER that the runner names, taken from git's objects for what did not come with the
    sample. ``held`` is the directory of the AITER that did."""

    def __init__(self, repository, commit, held):
        self.repository, self.blobs, self.why = repository, {}, None
        listing = git(repository, "ls-tree", "-r", "-z", "--full-tree", commit)
        if not listing:
            self.why = f"commit {commit} of the given AITER repository cannot be read"
            return
        for entry in filter(None, listing.split(b"\0")):
            described, _, path = entry.partition(b"\t")
            self.blobs[os.fsdecode(path)] = described.split()[2].decode()
        sampled = sorted(held.rglob("*.py")) if held else []
        sampled = [path for path in sampled if path.name != "_version.py"]
        if not sampled:
            self.why = "no AITER source came with the sample to compare the commit with"
        for path in sampled:
            name = path.relative_to(held).as_posix()
            if not (path.is_file() and path.resolve().is_relative_to(held.resolve())):
                self.why = f"{name} of the sampled AITER cannot be read"
                return
            data = path.read_bytes()
            if self.blobs.get(name) != hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest():
                self.why = f"the sampled AITER is not commit {commit}: {name} differs"
                return

    def read(self, file):
        blob = None if self.why else self.blobs.get(file)
        return None if blob is None else git(self.repository, "cat-file", "blob", blob)


def passes(stack, place):
    return any(
        f.get("package") == place["package"]
        and f.get("rel") == place["file"]
        and str(f.get("function")).split(".")[-1] == place["function"]
        for f in stack["frames"]
    )


class Records:
    def __init__(self, path, pack, tree, aiter=None):
        """``pack`` is the evidence pack's directory, ``tree`` the AKLR tree the runner trusts and ``aiter`` the
        (repository, commit) of the AITER that was sampled, where the runner has one. A file that cannot be read as
        records stops the ranking: a record that is silently left out would look like one that does not apply."""
        said = json.loads(Path(path).read_text())
        if (
            not isinstance(said, dict)
            or said.get("schema") != SCHEMA
            or not isinstance(said.get("records"), list)
        ):
            raise SystemExit(f"{path} is not {SCHEMA}")
        for at, record in enumerate(said["records"]):
            if fault := fault_of(record):
                raise SystemExit(f"record {at} of {path}: {fault}")
        self.records, self.pack, self.items = said["records"], Path(pack), {}
        index = json.loads((self.pack / "index.json").read_text())
        self.roots = {name: Path(source["root"]) for name, source in index["inputs"]["sources"].items()}
        self.roots["aklr"] = Path(tree)
        self.commit = Commit(*aiter, self.roots.get("aiter")) if aiter else None

    def source(self, package, file):
        """The bytes of a source file that a record names, or None."""
        root = self.roots.get(package)
        path = root and root / file
        if path and path.is_file():
            return path.read_bytes() if path.resolve().is_relative_to(root.resolve()) else None
        return self.commit.read(file) if package == "aiter" and self.commit else None

    def item(self, one):
        if one not in self.items:
            name = Path(str(one)).name
            self.items[one] = json.loads((self.pack / "items" / f"{name}.json").read_text())
        return self.items[one]

    def relative(self, package, file):
        path = Path(str(file))
        if path.is_absolute() and package in self.roots and path.is_relative_to(self.roots[package]):
            path = path.relative_to(self.roots[package])
        return path.as_posix()

    def is_about(self, record, part):
        native, site = record["native"], part.get("call_site") or {}
        return (
            (part.get("takeover") or {}).get("contract") == record["contract"]
            and self.relative(native["package"], site.get("file")) == native["file"]
            and str(site.get("function")).split(".")[-1] == native["function"]
        )

    def unfit(self, record, part):
        """Why a record about this function and contract does not apply to the part, or None."""
        for package, files in record["sources"].items():
            for file, digest in files.items():
                data = self.source(package, file)
                if data is None:
                    why = package == "aiter" and self.commit and self.commit.why
                    return f"{file} cannot be read in the sources of {package}" + (f" ({why})" if why else "")
                if hashlib.sha256(data).hexdigest() != digest:
                    return f"{file} is not the file that was read"
        covers = part.get("covers") or []
        for item in covers:
            through = [s for s in self.item(item).get("stacks", []) if passes(s, record["native"])]
            if not through:
                return f"no sampled stack of {item} passes {record['native']['function']}"
            for stack in through:
                if missed := [p["function"] for p in record.get("through", []) if not passes(stack, p)]:
                    return f"a sampled call of {item} does not pass {', '.join(missed)}"
                if taken := [p["function"] for p in record.get("not_through", []) if passes(stack, p)]:
                    return f"a sampled call of {item} passes {', '.join(taken)}"
        if not covers:
            return "the part covers nothing sampled"
        params = (part.get("takeover") or {}).get("params") or {}
        if apart := sorted(k for k, v in record.get("params", {}).items() if params.get(k) != v):
            return f"the params {', '.join(apart)} are not as they were read"
        held = part.get("constants") or {}
        read = {*(held.get("native") or {}), *(held.get("reference") or {})}
        if more := sorted(read - set(record["constants"])):
            return f"the program reads {', '.join(more)}, which the record does not name"
        return None

    def of(self, part):
        """{"record": the one that applies or None, "stale": why none of those about this call does, or None}. Of
        several that apply, one that says the two sides differ is taken."""
        about = [r for r in self.records if self.is_about(r, part)]
        fits, unfit = [], []
        for record in about:
            why = self.unfit(record, part)
            (unfit if why else fits).append(why or record)
        fits.sort(key=lambda r: r["verdict"] != "differ")
        return {"record": fits[0] if fits else None, "stale": None if fits else "; ".join(unfit) or None}

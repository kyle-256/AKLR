"""What one sampling built, kept for the next: AKLR's kernels and AITER's modules.

A store is a directory that both runs reach, trusted as the tree is: what it holds is loaded. Each entry is a directory
with cache.tar and manifest.json, written under another name and renamed when whole. An entry is used only where its
manifest names the image, the AITER and the toolchain this run has: with one difference, or one of them left out, none
of it is used. Where AITER came from, the image or stack.json, is part of which AITER it is: the image's checkout may
carry changes, so the same commit is not the same source. AITER's commit and the toolchain are compared by the tree's own benchmarks/workload/jit_cache.py, which
also labels and judges AITER's modules. A ROCm release is compared where both sides state one; the image's digest, which
has to be the same, fixes it.

The entry may be of another AKLR commit than this run's, so nothing of an edited kernel may be taken for the new one.
AKLR's HIP extensions are named by their sources. FlyDSL's and Triton's own caches are keyed by the compilers, and
FlyDSL's key leaves out a helper that is reached through its module by a function reading no module name: these two are
restored only where the entry holds the kernels they were built from, each in the tree as it was and taking nothing of
AKLR's from beyond its own sources, which a comparison of sources would not see change. For FlyDSL code of AKLR that is no kernel,
whose module names say nothing of its sources, the directories of its function names are left out.

Triton names the files of a compiled kernel by their whole paths, so a copy of its cache elsewhere is never read: the
restore points them at the cache directory of this run.

Nothing here fails a sampling: what cannot be restored is built anew, and what cannot be saved is said. A restore
that fails while it puts an entry's files in place takes them back, and says which of them it could not.
"""

import ast
import functools
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

SCHEMA = "aklr-warm-cache/1"
LABELLER = "benchmarks/workload/jit_cache.py"
# What is carried of the cache directory that scripts/install_aklr.sh is given. Not pip's, and not flydsl-autotune:
# that holds what was measured, not what was compiled.
AKLR = ("aklr-kernels/hip", "aklr-kernels/flydsl", "aklr-kernels/triton", "aklr-kernels/hsaco")
COMPILERS = ("flydsl-runtime", "triton")  # the compilers' own caches
CARRIED = (*AKLR, *COMPILERS)
MODULES = "aiter-jit"  # AITER's: the *.so files straight in the directory it builds into
# the file each compiler writes for one thing it builds, and writes again if it builds that again
COMPILED = {
    "aklr-kernels/hip": "aklr-kernels/hip/*/*/*.so",
    "flydsl-runtime": "flydsl-runtime/*/*.pkl",
    "triton": "triton/*/__grp__*",
}
REWRITTEN = (
    "restored compiled files that were written again, so built again although restored; one left alone was read from "
    "the entry or never asked for"
)
# what a manifest and the run it is offered to both have to say
REQUIRED = ("image", "aiter_commit", "aiter_source", "torch", "python", "hipcc", "flydsl", "triton")
ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError, tarfile.TarError)
# what loads a module by a name or a path that is a value; the first two can be judged where the name is written out
LOADERS = ("__import__", "import_module", "spec_from_file_location", "module_from_spec", "SourceFileLoader")
LOADERS += ("run_module", "run_path", "resolve_name")
# a file that runs code and also uses one of these may run what it read from anywhere
READERS = ("open", "read_text", "read_bytes", "getline", "getlines", "get_data")


def labeller(tree):
    """The tree's jit_cache.py as a module, or None where the tree has none that can be loaded."""
    path = Path(tree) / LABELLER
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("warm_cache_labeller", path)
    module = importlib.util.module_from_spec(spec)
    writes, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # the tree stays as it is committed
    try:
        spec.loader.exec_module(module)
    except (
        Exception
    ):  # whatever the tree's file raises: nothing is restored or saved, and the sampling goes on
        return None
    finally:
        sys.dont_write_bytecode = writes
    return module


def clang_of(said):
    """The compiler's own line of what jit_cache.py reads from hipcc: what manifests are compared by, as it is also what
    a library hipcc built carries."""
    return "; ".join(part for part in str(said or "").split("; ") if "clang version" in part) or None


def modules_directories(env, aiter_file):
    """``(where AITER builds its modules and imports them from, the package's own)``, as its aiter/jit/core.py chooses
    them: AITER fills a directory in the home from the package's when it first uses it."""
    packaged = Path(aiter_file).parent / "jit"
    if env.get("AITER_JIT_DIR"):
        return Path(env["AITER_JIT_DIR"]), packaged
    if os.access(packaged, os.W_OK):
        return packaged, packaged
    return Path(env.get("HOME") or Path.home()) / ".aiter/jit", packaged


def modules(directory):
    return {file.name for file in Path(directory).glob("*.so") if file.is_file()}


def held(cache):
    """``{category: ids}`` of what ``cache`` holds: one extension library, kernel or compiled specialization an id."""
    cache = Path(cache)
    found = {
        "aklr-kernels/hip": {
            str(p.parent.relative_to(cache)) for p in cache.glob("aklr-kernels/hip/*/*/built")
        }
    }
    for name in (*AKLR[1:], "triton"):
        found[name] = {str(p.relative_to(cache)) for p in cache.glob(f"{name}/*") if p.is_dir()}
    found["flydsl-runtime"] = {str(p.relative_to(cache)) for p in cache.glob("flydsl-runtime/*/*.pkl")}
    return found


def asked_for(cache):
    """``{category: ids}`` of what a server asked for, by the lock each leaves: no lock is restored. Triton leaves
    none, so nothing is said of its cache."""
    cache = Path(cache)
    found = {
        "aklr-kernels/hip": {
            str(p.relative_to(cache).with_suffix("")) for p in cache.glob("aklr-kernels/hip/*/*.lock")
        }
    }
    built = [p.stem[:16] for p in cache.glob("aklr-kernels/build_locks/*.lock")]
    for name in AKLR[1:]:
        language = name.rsplit("/", 1)[1]
        found[name] = {f"{name}/_aklr_{language}_{digest}" for digest in built}
    found["flydsl-runtime"] = {
        str(p.relative_to(cache).with_suffix(".pkl")) for p in cache.glob("flydsl-runtime/*/*.lock")
    }
    return found


def digest(file):
    total = hashlib.sha256()
    with open(file, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            total.update(block)
    return total.hexdigest()


def relocate(stage, cache):
    """Point the groups of Triton's cache in ``stage`` at ``cache``, where they are going: a group names its files by
    their whole paths, and Triton takes none of a group one of whose paths is not there. A group is moved only if every
    file it names was in a directory of the group's own name and is here beside it; any other is left as it is.
    ``(moved, left)``."""
    moved = left = 0
    for group in stage.glob(COMPILED["triton"]):
        try:
            said = json.loads(group.read_text())
            here = {}
            for name, path in said["child_paths"].items():
                path = PurePosixPath(path)
                if path.parent.name == group.parent.name and (group.parent / path.name).is_file():
                    here[name] = str(cache / "triton" / group.parent.name / path.name)
            if len(here) != len(said["child_paths"]):
                raise ValueError("a file of the group is not beside it")
            group.write_text(json.dumps(said | {"child_paths": here}))
            moved += 1
        except ERRORS:
            left += 1
    return moved, left


def stamps(cache, names):
    """``{name: what changes when the file is written again}`` of those of ``names`` that ``cache`` has."""
    found = {}
    for name in names:
        try:
            said = (cache / name).stat()
        except OSError:
            continue
        found[name] = (said.st_ino, said.st_mtime_ns, said.st_size)
    return found


def carried(name):
    """Whether a file of an archive, by its path below the archive's root, is one to put back."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "__pycache__" in path.parts or path.suffix == ".lock":
        return False
    return any(path.is_relative_to(category) for category in (*CARRIED, MODULES))


def make_directory(directory, done):
    """``directory`` and what is missing above it, each one made noted in ``done`` for ``take_back``."""
    for path in reversed([path for path in (directory, *directory.parents) if not path.exists()]):
        path.mkdir()
        done.append((path, path.rmdir))


def merge(source, target, done):
    """Move ``source`` to ``target``, a whole directory at once where the target has none, so that none is left half
    there; what ``target`` already holds stays as it is."""
    if not target.exists():
        make_directory(target.parent, done)
        source.rename(target)
        done.append((target, functools.partial(target.rename, source)))
    elif source.is_dir() and target.is_dir():
        for child in sorted(source.iterdir()):
            merge(child, target / child.name, done)


def put_file(source, target, done):
    """Copy ``source`` to ``target`` under another name first: ``target`` is the whole file or is not there."""
    part = target.with_name(f".{target.name}.part")
    try:
        shutil.copyfile(source, part)
        if digest(part) != digest(source):
            raise OSError(f"the copy of {target.name} does not read back")
        part.replace(target)
        done.append((target, target.unlink))
    finally:
        part.unlink(missing_ok=True)


def fill(directory, packaged, done):
    """AITER's build directory as AITER fills it, which it will not do once it is there: so all of it or nothing."""
    make_directory(directory.parent, done)
    part = directory.with_name(f".{directory.name}.part")
    try:
        shutil.copytree(packaged, part)
        part.rename(directory)
        done.append((directory, functools.partial(shutil.rmtree, directory)))
    finally:
        shutil.rmtree(part, ignore_errors=True)


def take_back(done):
    """Undo what ``done`` notes, the newest first; the paths that could not be undone."""
    left = []
    for path, undo in reversed(done):
        try:
            undo()
        except OSError:
            left.append(str(path))
    return left


def kernel_sources(tree):
    """``{language: {the sources of a kernel of the tree: its schema}}``, the sources as ``{(path, text)}``."""
    found = {"flydsl": {}, "triton": {}}
    for file in sorted(Path(tree, "aklr").rglob("*.json")):
        try:
            kernel = json.loads(file.read_text())["kernel"]
            of_language = found[kernel["language"]]
            sources = frozenset((source["path"], source["content"]) for source in kernel["sources"])
            of_language.setdefault(sources, str(file.relative_to(tree)))
        except ERRORS:
            continue  # no schema with a kernel of these languages
    return found


def own_names(tree):
    """The names AKLR's own modules are imported under: whatever stands at the top of the tree with Python in it."""
    top = [path for path in Path(tree).iterdir() if not path.name.startswith(".")]
    packages = {path.name for path in top if path.is_dir() and any(path.rglob("*.py"))}
    return {"aklr"} | packages | {path.stem for path in top if path.suffix == ".py"}


def reaches_beyond(sources, own):
    """What a kernel's ``sources``, ``{path: text}``, take from AKLR beyond themselves, or load in a way that cannot be
    told from the text; empty where there is none.

    ``exec`` and ``eval`` are not taken for ways of loading, on this premise: what they run is the source of a module that
    an import in these files names, so that it is judged as that import is (one of the kernel's own sources, compared with
    the tree; AITER's, fixed by its commit; another package's, fixed by the image), or is written in the file and read for
    its imports here. Code a file reads from elsewhere and runs cannot be told, and counts as reaching beyond."""
    found = []

    def named(module):
        if module.split(".")[0] in own:
            found.append(module)

    # whatever is looked for is spelled with one of these words or climbs with two dots: a file with neither is not parsed,
    # which is most of them, and parsing them all would hold the cards for half a minute
    words_of_interest = "|".join(map(re.escape, sorted({*own, *LOADERS, "exec", "eval", "modules"})))
    may_reach = re.compile(rf"\b(?:{words_of_interest})\b|\bfrom\s*\.\s*\.")
    for path, text in sources.items():
        if not path.endswith(".py") or not may_reach.search(text):
            continue
        nodes = list(ast.walk(ast.parse(text)))
        words = {getattr(node, "id", getattr(node, "attr", None)) for node in nodes}
        if {node.id for node in nodes if isinstance(node, ast.Name)} & {"exec", "eval"}:
            if words & set(READERS):
                found.append(f"{path} runs code and reads files")
            for node in list(nodes):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and "import" in node.value:
                    try:
                        nodes += ast.walk(ast.parse(textwrap.dedent(node.value)))
                    except (SyntaxError, ValueError):
                        continue  # words, not code
        judged = set()
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    named(alias.name)
            elif isinstance(node, ast.ImportFrom):
                # a relative import is looked up in the package's own directory, which holds the sources and no more;
                # only one that climbs above the package is another matter
                if not node.level:
                    named(node.module)
                elif node.level > len(PurePosixPath(path).parts):
                    found.append("." * node.level + (node.module or ""))
            elif isinstance(node, ast.Call):
                loader = getattr(node.func, "id", getattr(node.func, "attr", None))
                first = node.args[0] if node.args else None
                if loader in LOADERS[:2] and isinstance(first, ast.Constant) and str(first.value)[:1] != ".":
                    judged.add(id(node.func))
                    named(str(first.value))
        for node in nodes:
            word = getattr(node, "id", getattr(node, "attr", None))
            loads = word in LOADERS and id(node) not in judged
            table = word == "modules" and getattr(getattr(node, "value", None), "id", None) == "sys"
            if isinstance(node, (ast.Name, ast.Attribute)) and (loads or table):
                found.append(f"{path} loads through {word}")
    return list(dict.fromkeys(found))


def why_no_compiler_cache(tree, stage):
    """Why the compilers' caches in ``stage`` may hold something built from other code than the tree's, or None."""
    packages = []  # (name, language, {path: text})
    for language in ("flydsl", "triton"):
        for package in sorted(Path(stage, "aklr-kernels", language).glob("*")):
            files = (file for file in package.rglob("*") if file.is_file())
            sources = {str(file.relative_to(package)): file.read_text() for file in files}
            packages.append((package.name, language, sources))
    if not packages:
        if not any(Path(stage, name).is_dir() for name in COMPILERS):
            return None
        return "no kernel package of the entry says which kernels the compilers' caches were built from"
    of_tree = kernel_sources(tree)
    changed = [
        name for name, language, files in packages if frozenset(files.items()) not in of_tree[language]
    ]
    if changed:
        return f"{len(changed)} kernels the entry was built from are not in the tree as they were"
    own, beyond = own_names(tree), []
    for _, language, files in packages:
        if reached := reaches_beyond(files, own):
            beyond.append(f"{of_tree[language][frozenset(files.items())]} ({', '.join(reached[:3])})")
    if beyond:
        return f"{len(beyond)} kernels reach beyond their sources: {'; '.join(beyond[:5])}"
    return None


def jit_names(tree):
    """The names of the functions that AKLR's code outside its kernels compiles with ``jit``."""
    names = set()
    for file in Path(tree, "aklr").rglob("*.py"):
        text = file.read_text(errors="replace")
        if "jit" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            for said in getattr(node, "decorator_list", []):
                said = said.func if isinstance(said, ast.Call) else said
                if getattr(said, "attr", getattr(said, "id", None)) == "jit":
                    names.add(node.name)
    return names


class Warm:
    """The store of one run: restore before the servers start, count when they are done, then save."""

    def __init__(self, store, tree, cache, jit_directories, identity):
        """``cache``: the directory the install was given; ``jit_directories``: AITER's (``modules_directories``);
        ``identity``: what this run is, in the words of a manifest (``identify``)."""
        self.store, self.tree, self.cache = Path(store), Path(tree), Path(cache)
        self.jit, self.packaged = map(Path, jit_directories)
        self.labeller, self.identity = labeller(tree), dict(identity)
        self.shipped = modules(self.jit) | modules(self.packaged)  # before anything is restored or built
        self.record = {"schema": SCHEMA, "used": None, "why": None, "rejected": {}, "restored": {}}
        self.before = {}  # category -> ids restored
        # category -> {compiled file restored: its stamp}
        self.placed = {category: {} for category in COMPILED}
        self.restored_modules = set()

    def unlike(self, manifest):
        """Why an entry may not be used by this run; empty: it may."""
        said, mine = (one | {"hipcc": clang_of(one.get("hipcc"))} for one in (manifest, self.identity))
        wrong = [f"the manifest names no {name}" for name in REQUIRED if not said.get(name)]
        wrong += [f"this run gives no {name}" for name in REQUIRED if not mine.get(name)]
        wrong += self.labeller.other_build(said, mine)
        for name in ("aiter_source", "flydsl", "triton"):
            if said.get(name) and mine.get(name) and said[name] != mine[name]:
                wrong.append(f"{name} {said[name]}, not {mine[name]}")
        return list(dict.fromkeys(wrong))

    def entries(self):
        """``(directory, manifest)`` of the whole entries of the store, the newest first."""
        found = []
        for directory in self.store.iterdir():
            if directory.name.startswith(".") or not (directory / "cache.tar").is_file():
                continue
            try:
                manifest = json.loads((directory / "manifest.json").read_text())
                if manifest["schema"] != SCHEMA:
                    raise ValueError("another schema")
                found.append((str(manifest["written_at"]), directory.name, directory, manifest))
            except ERRORS as error:
                self.record["rejected"][directory.name] = [f"no manifest to go by ({type(error).__name__})"]
        return [(directory, manifest) for _, _, directory, manifest in sorted(found, reverse=True)]

    def restore(self):
        started = time.monotonic()
        try:
            if self.labeller is None:
                self.record["why"] = f"the tree has no {LABELLER} that can be loaded"
                return self.record
            for directory, manifest in self.entries() if self.store.is_dir() else []:
                if wrong := self.unlike(manifest):
                    self.record["rejected"][directory.name] = wrong
                    continue
                try:
                    self.take(directory, manifest)
                except ERRORS as error:
                    self.record["rejected"][directory.name] = [f"{type(error).__name__}: {error}"]
                    if "left_behind" not in self.record:
                        continue
                    self.record["why"] = (
                        "a restore failed half way, and what is in left_behind could not be taken back"
                    )
                    # not what the servers built
                    self.before, self.restored_modules = held(self.cache), modules(self.jit) - self.shipped
                    return self.record
                self.record["used"] = directory.name
                return self.record
            self.record["why"] = "the store has no entry this run may use"
        except ERRORS as error:
            self.record["why"] = f"{type(error).__name__}: {error}"
        finally:
            self.record["restore_seconds"] = round(time.monotonic() - started)
        return self.record

    def take(self, directory, manifest):
        """Put one entry's files in place, all of them or none."""
        archive, said = directory / "cache.tar", manifest["archive"]
        # what is in place stays said even where the scratch cannot be removed
        with tempfile.TemporaryDirectory(
            prefix="warm-", dir=self.cache, ignore_cleanup_errors=True
        ) as scratch:
            scratch = Path(scratch)
            size = archive.stat().st_size
            if shutil.disk_usage(scratch).free < 3 * size:
                raise OSError(f"no room for an archive of {size} bytes and what it holds")
            local, stage = scratch / "cache.tar", scratch / "stage"
            shutil.copyfile(archive, local)
            if digest(local) != said["sha256"]:
                raise ValueError("the archive is not the one its manifest was written for")
            root = PurePosixPath(said.get("root") or ".")
            with tarfile.open(local) as tar:
                for member in tar:
                    path = PurePosixPath(member.name)
                    if not member.isfile() or not path.is_relative_to(root):
                        continue  # a link is never followed or made
                    name = str(path.relative_to(root))
                    if carried(name):
                        tar.extract(member.replace(name=name, deep=False), stage, filter="data")
            left_out = {}
            names = jit_names(self.tree)
            alike = [path for path in stage.glob("flydsl-runtime/*") if path.name.rsplit("_", 1)[0] in names]
            for path in alike:
                shutil.rmtree(path)
            if alike:
                why = "functions of these names are compiled outside the kernels"
                left_out["flydsl-runtime, in part"] = f"{len(alike)} directories: {why}"
            if why := why_no_compiler_cache(self.tree, stage):
                for category in (*COMPILERS, "aklr-kernels/flydsl", "aklr-kernels/triton"):
                    shutil.rmtree(stage / category, ignore_errors=True)
                left_out["flydsl-runtime, triton"] = why
            moved, left_as_they_were = relocate(stage, self.cache.absolute())
            found = held(stage)
            compiled = {
                category: [str(file.relative_to(stage)) for file in stage.glob(pattern)]
                for category, pattern in COMPILED.items()
            }
            built = modules(stage / MODULES)
            if built:
                wrong, _ = self.labeller.judge(stage / MODULES, self.identity)
                if wrong:
                    raise ValueError(f"AITER's modules: {'; '.join(wrong)}")
            if not built and not any(found.values()):
                raise ValueError("; ".join(["the archive holds nothing to restore", *left_out.values()]))
            done = []  # inside the scratch: what is taken back returns to it
            try:
                self.put(stage, sorted(built - self.shipped), done)
            except BaseException:
                if left := take_back(done):
                    self.record["left_behind"] = left
                raise
        self.before = found
        self.placed = {category: stamps(self.cache, names) for category, names in compiled.items()}
        self.record["triton_groups"] = {"moved": moved, "left_as_they_were": left_as_they_were}
        self.record["left_out"] = left_out
        stated = (manifest.get("rocm"), self.identity.get("rocm"))
        self.record["not_stated"] = [] if all(stated) else ["rocm"]
        self.restored_modules = built - self.shipped
        self.record["restored"] = {name: len(ids) for name, ids in found.items()} | {
            MODULES: len(self.restored_modules)
        }

    def put(self, stage, new_modules, done):
        for category in CARRIED:
            if (stage / category).is_dir():
                merge(stage / category, self.cache / category, done)
        if new_modules:
            if not self.jit.exists() and self.packaged.is_dir():
                fill(self.jit, self.packaged, done)
            make_directory(self.jit, done)
            for name in new_modules:
                put_file(stage / MODULES / name, self.jit / name, done)

    def count(self):
        """What the servers built, what of the restored entry they hit (asked for, or for FlyDSL's runtime cache, read
        with the rest of its function), and what of it they built again (``REWRITTEN``). A server that finds a restored
        kernel of no use builds it either under another name, counted as built, or over the restored one."""
        try:
            now, asked = held(self.cache), asked_for(self.cache)
            self.record["built"] = {
                name: len(ids - self.before.get(name, set())) for name, ids in now.items()
            }
            self.record["built"][MODULES] = len(modules(self.jit) - self.shipped - self.restored_modules)
            self.record["hit"] = {
                name: len(self.before.get(name, set()) & ids) for name, ids in asked.items()
            }
            self.record["rewritten"] = {}
            for category, placed in self.placed.items():
                found = stamps(self.cache, placed)
                self.record["rewritten"][category] = sum(found.get(name) != placed[name] for name in placed)
            self.record["rewritten_means"] = REWRITTEN
        except ERRORS as error:
            self.record["why"] = self.record["why"] or f"not counted: {type(error).__name__}: {error}"
        return self.record

    def save(self, with_modules, made_by):
        """A new entry with all the cache holds and, ``with_modules``, what AITER built: a server that was stopped may
        have left a module half written. ``made_by``: of which run this is, for whoever reads the manifest."""
        self.count()
        self.record["saved"], part, started = None, None, time.monotonic()
        try:
            if self.labeller is None:
                self.record["not_saved"] = f"the tree has no {LABELLER} that can be loaded"
                return self.record
            own = modules(self.jit) - self.shipped if with_modules else set(self.restored_modules)
            found = held(self.cache)
            if not own - self.restored_modules and not any(
                ids - self.before.get(name, set()) for name, ids in found.items()
            ):
                self.record["not_saved"] = "nothing was built that was not restored"
                return self.record
            if missing := [name for name in REQUIRED if not self.identity.get(name)]:
                raise ValueError(f"an entry without {', '.join(missing)} would never be used")
            self.store.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime(
                "%Y%m%dT%H%M%S.%fZ"
            )  # the newest entry is taken first
            name = f"{self.identity['image'].rsplit(':', 1)[-1][:12]}-{stamp[:15]}-{os.urandom(3).hex()}"
            part = self.store / f".{name}.part"
            part.mkdir()
            with tempfile.TemporaryDirectory(prefix="warm-", dir=self.cache) as scratch:
                stage = Path(scratch) / MODULES
                if own:
                    stage.mkdir()
                    for module in own:
                        shutil.copyfile(self.jit / module, stage / module)
                    self.labeller.write_label(stage, self.identity)
                count = 0

                def plain(info):
                    nonlocal count
                    path = PurePosixPath(info.name)
                    if (
                        "__pycache__" in path.parts
                        or path.suffix == ".lock"
                        or not (info.isfile() or info.isdir())
                    ):
                        return None
                    count += info.isfile()
                    return info

                local = Path(scratch) / "cache.tar"
                with tarfile.open(local, "w") as tar:
                    for category in CARRIED:
                        if (self.cache / category).is_dir():
                            tar.add(self.cache / category, arcname=category, filter=plain)
                    if own:
                        tar.add(stage, arcname=MODULES, filter=plain)
                sha256 = digest(local)
                shutil.copyfile(local, part / "cache.tar")
            if digest(part / "cache.tar") != sha256:
                raise OSError("what was written to the store does not read back")
            counts = {category: len(ids) for category, ids in found.items()} | {MODULES: len(own)}
            archive = {"sha256": sha256, "bytes": (part / "cache.tar").stat().st_size, "files": count}
            manifest = {"schema": SCHEMA, **self.identity, "archive": archive | {"entries": counts}}
            manifest |= {"made_by": made_by, "written_at": stamp}
            (part / "manifest.json").write_text(json.dumps(manifest, indent=1))
            part.rename(self.store / name)
            self.record["saved"] = {"entry": name, **archive, "entries": counts}
        except (KeyboardInterrupt, *ERRORS) as error:
            self.record["not_saved"] = f"{type(error).__name__}: {error}"
        finally:
            self.record["save_seconds"] = round(time.monotonic() - started)
            if part and part.exists():
                shutil.rmtree(part, ignore_errors=True)
        return self.record


def identify(tree, image, aiter_commit, aiter_source, versions):
    """This run in a manifest's words. ``image``: the plan's, by digest; ``aiter_source``: "image" or "stack", where the
    AITER that serves came from; ``versions``: ``{distribution: version}`` as installed. ``{}`` where the tree's jit_cache.py cannot say: nothing is restored or saved then."""
    try:
        said = labeller(tree).here(aiter_commit, image.rsplit("@", 1)[-1])
    except Exception:  # none there, or whatever the tree's file raises: the sampling goes on
        return {}
    return said | {"aiter_source": aiter_source} | {name: versions.get(name) for name in ("flydsl", "triton")}

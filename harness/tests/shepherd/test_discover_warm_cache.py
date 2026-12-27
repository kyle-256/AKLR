"""discover.warm_cache: what one sampling built is put back for the next only where nothing of another build or of an
edited kernel can be taken for this one's. The caches are stand-in files; AITER's commit and the toolchain are compared
by the tree's benchmarks/workload/jit_cache.py where this repository has it, else by a stand-in. No GPU, no torch."""

import io
import json
import shutil
import sys
import tarfile
from collections import namedtuple
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "harness/automations/shepherd/scripts"))

from discover import warm_cache  # noqa: E402

STAND_IN = """
import json


def other_build(label, identity):
    keys = ("aiter_commit", "image", "hipcc", "rocm", "python", "torch")
    return [f"{k} {label[k]}, not {identity[k]}" for k in keys if label.get(k) and identity.get(k) != label[k]]


def judge(directory, identity):
    label = directory / "aiter_jit_label.json"
    if not label.is_file():
        return ["no label says which build made them"], []
    return other_build(json.loads(label.read_text()), identity), []


def write_label(directory, identity):
    modules = {file.name: "" for file in directory.glob("*.so")}
    (directory / "aiter_jit_label.json").write_text(json.dumps(identity | {"modules": modules}))
"""
IDENTITY = {
    "image": "sha256:" + "1" * 64,
    "aiter_commit": "b" * 40,
    "aiter_record_sha256": None,
    "aiter_source": "image",
    "hipcc": "HIP version: 7.0; AMD clang version 23.0.0git (https://example.invalid abc)",
    "rocm": "10.0.0",
    "python": "3.12",
    "torch": "2.11.0",
    "flydsl": "0.4.2",
    "triton": "3.8.0",
}
# what a manifest and a run that may use it differ in
OTHER = {
    "image": "sha256:" + "2" * 64,
    "aiter_commit": "c" * 40,
    "aiter_source": "stack",
    "hipcc": "HIP version: 7.0; AMD clang version 22.0.0git (https://example.invalid def)",
    "python": "3.11",
    "torch": "2.12.0",
    "flydsl": "0.5.3",
    "triton": "3.9.0",
}
KERNELS = {
    "flydsl": {"kernel.py": "def launch_gemm():\n    pass\n", "helper.py": "WIDTH = 1\n"},
    "triton": {"kernel.py": "def launch():\n    pass\n"},
}
RUNTIME = ("launch_gemm_" + "a" * 32, "launch_" + "b" * 32)
HIP = "aklr-kernels/hip/aklr_hip_0123/0f0f"
Run = namedtuple("Run", "warm cache jit")


def write(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def schema(tree, language, sources):
    """A kernel of the tree, as far as its schema says what it was built from."""
    said = [{"path": path, "content": content} for path, content in sorted(sources.items())]
    kernel = {"language": language, "entry_point": "kernel.py::run", "sources": said}
    write(tree / f"aklr/kernels/{language}.json", json.dumps({"kernel": kernel}))


@pytest.fixture
def tree(tmp_path):
    tree = tmp_path / "tree"
    real = REPOSITORY / warm_cache.LABELLER
    write(tree / warm_cache.LABELLER, real.read_text() if real.is_file() else STAND_IN)
    for language, sources in KERNELS.items():
        schema(tree, language, sources)
    return tree


def builds(cache, kernels=KERNELS):
    """What the servers of one run leave in the cache directory, and what a later run must not get."""
    write(cache / HIP / "aklr_hip_0123.so", "a library")
    write(cache / HIP / "built")
    write(cache / f"{HIP}.lock")
    for language, sources in kernels.items():
        for path, content in sources.items():
            write(cache / f"aklr-kernels/{language}/_aklr_{language}_0123456789abcdef/{path}", content)
        write(cache / f"aklr-kernels/{language}/_aklr_{language}_0123456789abcdef/__pycache__/x.pyc")
    write(cache / "aklr-kernels/build_locks/0123456789abcdef.lock")
    for name in RUNTIME:
        write(cache / f"flydsl-runtime/{name}/0001.pkl", name)
        write(cache / f"flydsl-runtime/{name}/0001.lock")
    write(cache / "triton/HASH/kernel.elf", "an elf")
    write(cache / "pip/http/x", "a wheel")
    write(cache / "flydsl-autotune/x", "a measurement")


def a_run(tmp_path, tree, name, identity=IDENTITY, packaged=()):
    root = tmp_path / name
    cache = root / "cache"
    cache.mkdir(parents=True)
    for module in packaged:
        write(root / "package/jit" / module, "shipped")
    jit = root / "home/jit"
    warm = warm_cache.Warm(tmp_path / "store", tree, cache, (jit, root / "package/jit"), identity)
    return Run(warm, cache, jit)


def saved(tmp_path, tree, identity=IDENTITY, modules=(), name="first", kernels=KERNELS):
    """A first run that found nothing, built, and saved. Returns its record."""
    run = a_run(tmp_path, tree, name, identity)
    assert run.warm.restore()["used"] is None
    builds(run.cache, kernels)
    for module in modules:
        write(run.jit / module, module)
    record = run.warm.save(with_modules=True, made_by={"aklr_commit": "d" * 40})
    assert "not_saved" not in record, record
    return record


def files(top):
    return sorted(str(path.relative_to(top)) for path in top.rglob("*") if path.is_file())


def entry(tmp_path):
    found = list((tmp_path / "store").iterdir())
    assert len(found) == 1
    return found[0]


def test_what_was_built_is_put_back_without_locks_and_counted(tmp_path, tree):
    first = saved(tmp_path, tree)
    assert first["why"] == "the store has no entry this run may use"
    assert first["built"]["aklr-kernels/hip"] == 1 and first["built"]["flydsl-runtime"] == 2
    second = a_run(tmp_path, tree, "second")
    record = second.warm.restore()
    assert record["used"] == entry(tmp_path).name and record["left_out"] == {} and record["not_stated"] == []
    assert record["restored"]["aklr-kernels/hip"] == 1 and record["restored"]["flydsl-runtime"] == 2
    found = files(second.cache)
    assert f"{HIP}/aklr_hip_0123.so" in found and f"{HIP}/built" in found
    assert f"flydsl-runtime/{RUNTIME[0]}/0001.pkl" in found and "triton/HASH/kernel.elf" in found
    kept_out = ("pip/", "flydsl-autotune/", "__pycache__")
    assert not [name for name in found if name.endswith(".lock") or any(part in name for part in kept_out)]
    # the server asks for one kernel of what was restored, and builds one of its own
    write(second.cache / f"flydsl-runtime/{RUNTIME[0]}/0001.lock")
    write(second.cache / "aklr-kernels/hip/aklr_hip_9999/0f0f/built")
    write(second.cache / "aklr-kernels/hip/aklr_hip_9999/0f0f.lock")
    record = second.warm.count()
    assert record["built"]["aklr-kernels/hip"] == 1 and record["built"]["flydsl-runtime"] == 0
    assert record["hit"]["flydsl-runtime"] == 1 and record["hit"]["aklr-kernels/hip"] == 0
    record = second.warm.save(with_modules=True, made_by={})
    assert record["saved"]["entries"]["aklr-kernels/hip"] == 2
    third = a_run(tmp_path, tree, "third")
    assert third.warm.restore()["restored"]["aklr-kernels/hip"] == 2


def test_a_run_that_built_nothing_new_saves_nothing(tmp_path, tree):
    saved(tmp_path, tree)
    second = a_run(tmp_path, tree, "second")
    second.warm.restore()
    record = second.warm.save(with_modules=True, made_by={})
    assert (record["saved"], record["not_saved"]) == (None, "nothing was built that was not restored")
    entry(tmp_path)


def manifest_says(tmp_path, change):
    path = entry(tmp_path) / "manifest.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_text(json.dumps(manifest))


def refused(tmp_path, tree, identity=IDENTITY, name="second"):
    """A run that may not use the entry: the reasons, and nothing restored."""
    run = a_run(tmp_path, tree, name, identity)
    record = run.warm.restore()
    assert record["used"] is None and record["restored"] == {} and files(run.cache) == []
    return "; ".join(record["rejected"][entry(tmp_path).name])


@pytest.mark.parametrize("name", OTHER)
def test_one_difference_rejects_the_whole_entry(tmp_path, tree, name):
    saved(tmp_path, tree)
    assert name.split("_")[0] in refused(tmp_path, tree, IDENTITY | {name: OTHER[name]}).lower()


@pytest.mark.parametrize(
    "name", ("image", "aiter_commit", "aiter_source", "torch", "python", "hipcc", "flydsl", "triton")
)
def test_an_item_left_out_on_either_side_rejects_the_whole_entry(tmp_path, tree, name):
    saved(tmp_path, tree)
    assert f"this run gives no {name}" in refused(tmp_path, tree, IDENTITY | {name: None})
    manifest_says(tmp_path, lambda manifest: manifest.pop(name))
    assert f"the manifest names no {name}" in refused(tmp_path, tree, name="third")


def test_the_same_commit_from_stack_json_is_not_the_images_aiter(tmp_path, tree):
    saved(tmp_path, tree)
    why = refused(tmp_path, tree, IDENTITY | {"aiter_source": "stack"})
    assert why == "aiter_source image, not stack"


def test_a_run_names_where_its_aiter_came_from(tmp_path, tree):
    write(
        tree / warm_cache.LABELLER,
        "def here(commit, image):\n    return {'aiter_commit': commit, 'image': image}\n",
    )
    said = warm_cache.identify(tree, "repo/name@sha256:1", "b" * 40, "stack", {"flydsl": "0.4.2"})
    assert said["aiter_source"] == "stack" and said["image"] == "sha256:1" and said["flydsl"] == "0.4.2"


def test_a_compiler_is_compared_by_its_clang_line(tmp_path, tree):
    saved(tmp_path, tree)
    of_a_library = IDENTITY["hipcc"].split("; ")[1]
    manifest_says(tmp_path, lambda manifest: manifest.update(hipcc=of_a_library))
    assert a_run(tmp_path, tree, "second").warm.restore()["used"]


def test_a_rocm_release_is_compared_only_where_both_state_one(tmp_path, tree):
    saved(tmp_path, tree)
    assert "rocm" in refused(tmp_path, tree, IDENTITY | {"rocm": "9.0.0"})
    manifest_says(tmp_path, lambda manifest: manifest.pop("rocm"))
    record = a_run(tmp_path, tree, "third").warm.restore()
    assert record["used"] and record["not_stated"] == ["rocm"]


@pytest.mark.parametrize("language", KERNELS)
def test_after_a_kernel_was_edited_the_compilers_caches_are_left_out(tmp_path, tree, language):
    saved(tmp_path, tree)
    edited = KERNELS[language] | {"kernel.py": KERNELS[language]["kernel.py"] + "# one edit\n"}
    schema(tree, language, edited)
    run = a_run(tmp_path, tree, "second")
    record = run.warm.restore()
    assert record["left_out"]["flydsl-runtime, triton"].startswith("1 kernels")
    found = files(run.cache)
    assert not [
        name for name in found if name.startswith(("flydsl-runtime/", "triton/", "aklr-kernels/triton/"))
    ]
    assert f"{HIP}/built" in found  # its name holds its sources
    # what this run then saves names only kernels it built itself, so the next one gets the compilers' caches again
    for path, content in edited.items():
        write(run.cache / f"aklr-kernels/{language}/_aklr_{language}_fedcba9876543210/{path}", content)
    write(run.cache / "flydsl-runtime/launch_gemm_cccc/0002.pkl")
    assert run.warm.save(with_modules=True, made_by={})["saved"]


def test_functions_named_like_ones_compiled_outside_the_kernels_are_left_out(tmp_path, tree):
    saved(tmp_path, tree)
    write(
        tree / "aklr/plugins/mono.py",
        "import flydsl.compiler as flyc\n\n\n@flyc.jit\ndef launch(n):\n    pass\n",
    )
    run = a_run(tmp_path, tree, "second")
    record = run.warm.restore()
    assert record["left_out"]["flydsl-runtime, in part"].startswith("1 directories")
    assert [name for name in files(run.cache) if name.startswith("flydsl-runtime/")] == [
        f"flydsl-runtime/{RUNTIME[0]}/0001.pkl"
    ]


def test_an_archive_that_is_not_the_manifests_is_not_opened(tmp_path, tree):
    saved(tmp_path, tree)
    with open(entry(tmp_path) / "cache.tar", "r+b") as archive:
        archive.seek(600)
        archive.write(b"changed")
    assert "not the one its manifest" in refused(tmp_path, tree)


def test_no_room_leaves_the_run_to_build_anew(tmp_path, tree, monkeypatch):
    saved(tmp_path, tree)
    monkeypatch.setattr(warm_cache.shutil, "disk_usage", lambda path: namedtuple("Disk", "free")(10))
    assert "no room" in refused(tmp_path, tree)


def test_of_an_archive_made_by_hand_only_plain_cache_files_are_taken(tmp_path, tree):
    saved(tmp_path, tree)
    archive = entry(tmp_path) / "cache.tar"
    extra = ["flydsl-runtime/f_00/0001.lock", f"{HIP}.lock", "pip/http/y", "flydsl-autotune/y", "aklr.env"]
    with tarfile.open(archive, "a") as tar:
        for name, link in [(name, None) for name in extra] + [
            ("triton/link", "/etc/hostname"),
            ("flydsl-runtime/../../escaped", None),
        ]:
            member = tarfile.TarInfo(name)
            if link:
                member.type, member.linkname = tarfile.SYMTYPE, link
                tar.addfile(member)
            else:
                member.size = 3
                tar.addfile(member, io.BytesIO(b"out"))
    manifest_says(tmp_path, lambda manifest: manifest["archive"].update(sha256=warm_cache.digest(archive)))
    run = a_run(tmp_path, tree, "second")
    assert run.warm.restore()["used"]
    assert not (run.cache / "triton/link").is_symlink() and not (run.cache / "triton/link").exists()
    assert not [name for name in extra if (run.cache / name).exists()]
    assert not list(tmp_path.rglob("escaped"))


def test_an_older_entry_is_used_where_the_newest_may_not(tmp_path, tree):
    saved(tmp_path, tree)
    newer = tmp_path / "store/newer"
    shutil.copytree(entry(tmp_path), newer)
    manifest = json.loads((newer / "manifest.json").read_text())
    (newer / "manifest.json").write_text(
        json.dumps(manifest | {"torch": "2.12.0", "written_at": "99990101T000000Z"})
    )
    half = tmp_path / "store/.half.part"  # an entry being written
    shutil.copytree(newer, half)
    (half / "manifest.json").write_text(json.dumps(manifest | {"written_at": "99990102T000000Z"}))
    record = a_run(tmp_path, tree, "second").warm.restore()
    assert record["used"] and record["used"] != "newer" and list(record["rejected"]) == ["newer"]


def interrupted(*args, **kwargs):
    raise KeyboardInterrupt


@pytest.mark.parametrize("break_it", ["a store that is a file", "a full disk", "an interrupt"])
def test_a_save_that_fails_is_said_and_leaves_no_part(tmp_path, tree, monkeypatch, break_it):
    run = a_run(tmp_path, tree, "first")
    run.warm.restore()
    builds(run.cache)
    if break_it == "a store that is a file":
        write(tmp_path / "store")
    elif break_it == "a full disk":

        def full(*args, **kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(warm_cache.shutil, "copyfile", full)
    else:
        monkeypatch.setattr(warm_cache.tarfile, "open", interrupted)
    record = run.warm.save(with_modules=True, made_by={})
    assert record["saved"] is None and record["not_saved"]
    assert not (tmp_path / "store").is_dir() or list((tmp_path / "store").iterdir()) == []


def test_a_tree_that_cannot_compare_restores_and_saves_nothing(tmp_path, tree):
    saved(tmp_path, tree)
    write(tree / warm_cache.LABELLER, "raise RuntimeError('broken')\n")
    run = a_run(tmp_path, tree, "second")
    assert "jit_cache.py" in run.warm.restore()["why"]
    builds(run.cache)
    assert "jit_cache.py" in run.warm.save(with_modules=True, made_by={})["not_saved"]
    assert warm_cache.identify(tree, "image@sha256:1", "b" * 40, "image", {}) == {}


def test_aiters_modules_are_saved_after_a_whole_run_and_put_back_beside_the_packages(tmp_path, tree):
    saved(tmp_path, tree, modules=["module_new.so"])
    run = a_run(tmp_path, tree, "second", packaged=["module_aiter_core.so"])
    record = run.warm.restore()
    assert record["restored"]["aiter-jit"] == 1
    # as AITER would have filled the directory, which it does only where there is none
    assert files(run.jit) == ["module_aiter_core.so", "module_new.so"]
    write(run.jit / "module_later.so", "later")
    assert run.warm.count()["built"]["aiter-jit"] == 1


def test_a_stopped_run_saves_no_module_it_may_have_left_half_written(tmp_path, tree):
    run = a_run(tmp_path, tree, "first")
    run.warm.restore()
    builds(run.cache)
    write(run.jit / "module_half.so", "half")
    assert run.warm.save(with_modules=False, made_by={})["saved"]["entries"]["aiter-jit"] == 0
    assert a_run(tmp_path, tree, "second").warm.restore()["restored"]["aiter-jit"] == 0


def test_modules_of_another_build_reject_the_whole_entry(tmp_path, tree):
    saved(tmp_path, tree, modules=["module_new.so"])
    archive = entry(tmp_path) / "cache.tar"
    unpacked = tmp_path / "unpacked"
    with tarfile.open(archive) as tar:
        tar.extractall(unpacked, filter="data")
    (unpacked / "aiter-jit/aiter_jit_label.json").unlink()
    with tarfile.open(archive, "w") as tar:
        for path in sorted(unpacked.iterdir()):
            tar.add(path, arcname=path.name)
    manifest_says(tmp_path, lambda manifest: manifest["archive"].update(sha256=warm_cache.digest(archive)))
    assert "AITER's modules" in refused(tmp_path, tree)


def test_aiters_build_directory_is_the_one_it_would_use(tmp_path):
    package = tmp_path / "aiter/__init__.py"
    (tmp_path / "aiter/jit").mkdir(parents=True)
    said = warm_cache.modules_directories({"AITER_JIT_DIR": "/somewhere"}, package)
    assert said == (Path("/somewhere"), tmp_path / "aiter/jit")
    assert warm_cache.modules_directories({}, package) == (tmp_path / "aiter/jit", tmp_path / "aiter/jit")


def rename_that_breaks(monkeypatch, broken):
    """Path.rename raising where ``broken(source, target)``."""
    rename = Path.rename

    def breaking(source, target):
        if broken(source, Path(target)):
            raise OSError("broken on purpose")
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", breaking)


def nothing_in_place(run, record):
    assert record["used"] is None and record["restored"] == {} and "left_behind" not in record
    assert "broken on purpose" in "; ".join(*record["rejected"].values())
    assert list(run.cache.iterdir()) == []  # not even an empty directory, or the scratch
    assert not any(run.warm.count()["built"].values())


def test_a_restore_that_fails_while_placing_takes_back_what_it_had_put_there(tmp_path, tree, monkeypatch):
    saved(tmp_path, tree, modules=["module_new.so"])
    run = a_run(tmp_path, tree, "second", packaged=["module_aiter_core.so"])
    placed = []

    def at_the_last(source, target):
        if target != run.cache / "triton":  # the last of what is carried
            return False
        placed.extend(files(run.cache / "aklr-kernels") + files(run.cache / "flydsl-runtime"))
        return True

    rename_that_breaks(monkeypatch, at_the_last)
    nothing_in_place(run, run.warm.restore())
    assert placed and not run.jit.exists()


def test_what_cannot_be_taken_back_is_said_and_is_not_counted_as_built(tmp_path, tree, monkeypatch):
    saved(tmp_path, tree)
    shutil.copytree(entry(tmp_path), tmp_path / "store/another")  # not to be tried on top of what is left
    run = a_run(tmp_path, tree, "second")
    stuck = run.cache / "flydsl-runtime"
    rename_that_breaks(monkeypatch, lambda source, target: target == run.cache / "triton" or source == stuck)
    record = run.warm.restore()
    assert record["used"] is None and len(record["rejected"]) == 1
    assert record["left_behind"] == [str(stuck)] and "left_behind" in record["why"]
    assert {name.split("/")[0] for name in files(run.cache)} == {"flydsl-runtime"}
    assert run.warm.count()["built"]["flydsl-runtime"] == 0


@pytest.mark.parametrize("filled", (False, True), ids=("no build directory", "one AITER had filled"))
@pytest.mark.parametrize("how", ("raises", "comes out short"))
def test_a_module_copy_that_breaks_leaves_no_file_under_the_modules_name(
    tmp_path, tree, monkeypatch, how, filled
):
    saved(tmp_path, tree, modules=["module_new.so", "module_two.so"])
    run = a_run(tmp_path, tree, "second", packaged=["module_aiter_core.so"])
    if filled:
        write(run.jit / "module_aiter_core.so", "shipped")
    copyfile, there = shutil.copyfile, []

    def breaking(source, target, **kwargs):
        # the second of the entry's modules, once the first is in place
        if Path(source).name != "module_two.so" or Path(target).parent != run.jit:
            return copyfile(source, target, **kwargs)
        there.extend(files(run.jit))
        Path(target).write_bytes(Path(source).read_bytes()[:3])
        if how == "raises":
            raise OSError("broken on purpose")
        return target

    monkeypatch.setattr(shutil, "copyfile", breaking)
    record = run.warm.restore()
    assert record["used"] is None and record["restored"] == {} and "left_behind" not in record
    said = "broken on purpose" if how == "raises" else "does not read back"
    assert said in "; ".join(*record["rejected"].values())
    assert "module_new.so" in there and list(run.cache.iterdir()) == []
    if filled:
        assert files(run.jit) == ["module_aiter_core.so"]
    else:
        assert not run.jit.parent.exists()  # nor what was made to hold it


def test_a_build_directory_that_could_not_be_filled_is_not_left_half_filled(tmp_path, tree, monkeypatch):
    saved(tmp_path, tree, modules=["module_new.so"])
    run = a_run(tmp_path, tree, "second", packaged=["module_aiter_core.so", "module_more.so"])

    def breaking(source, target, **kwargs):
        write(Path(target) / "module_aiter_core.so", "shipped")
        raise OSError("broken on purpose")

    monkeypatch.setattr(shutil, "copytree", breaking)
    nothing_in_place(run, run.warm.restore())
    assert not run.jit.parent.exists()


# what a kernel's source may hold that takes something of AKLR's from beyond the sources, and what is said of it
BEYOND = {
    "an import": ("from aklr.core.jit import compile_kernel\n", "aklr.core.jit"),
    "an import in a function": ("def later():\n    import aklr.core\n", "aklr.core"),
    "another package of the tree": ("import benchmarks.utils\n", "benchmarks.utils"),
    "a level above the package": ("from ..common import shared\n", "..common"),
    "a name written out": ('shared = __import__("aklr.core")\n', "aklr.core"),
    "a name that is a value": ("shared = importlib.import_module(NAME)\n", "loads through import_module"),
    "a loader handed on": ("load = importlib.import_module\n", "loads through import_module"),
    "a file by its path": (
        "spec = importlib.util.spec_from_file_location('m', PATH)\n",
        "loads through spec_from_file_location",
    ),
    "the module table": ("shared = sys.modules[NAME]\n", "loads through modules"),
    "code written in the file": ('CODE = "from aklr.core import jit"\nexec(CODE)\n', "aklr.core"),
    "code read from a file": ("exec(open(PATH).read())\n", "runs code and reads files"),
    "a line read and run": ("exec(linecache.getline(PATH, 1))\n", "runs code and reads files"),
    "the source of a module of AKLR's": (
        "from aklr.core import jit\nexec(inspect.getsource(jit))\n",
        "aklr.core",
    ),
}


def built_with(tmp_path, tree, added):
    """A run that restores what one of the same tree had saved, its FlyDSL kernel ending in ``added``."""
    flydsl = KERNELS["flydsl"] | {"kernel.py": KERNELS["flydsl"]["kernel.py"] + added}
    schema(tree, "flydsl", flydsl)
    saved(tmp_path, tree, kernels=KERNELS | {"flydsl": flydsl})
    run = a_run(tmp_path, tree, "second")
    return run, run.warm.restore()


@pytest.mark.parametrize("form", BEYOND)
def test_a_kernel_reaching_beyond_its_sources_leaves_the_compilers_caches_out(tmp_path, tree, form):
    added, said = BEYOND[form]
    run, record = built_with(tmp_path, tree, added)
    why = record["left_out"]["flydsl-runtime, triton"]
    assert why.startswith("1 kernels reach beyond their sources: aklr/kernels/flydsl.json (") and said in why
    found = files(run.cache)
    assert f"{HIP}/built" in found  # HIP extensions are named by all they are built from
    compilers = ("flydsl-runtime/", "triton/", "aklr-kernels/flydsl/", "aklr-kernels/triton/")
    assert not [name for name in found if name.startswith(compilers)]


@pytest.mark.parametrize("extension", (True, False), ids=("beside an extension", "with nothing else"))
def test_compilers_caches_that_no_kernel_package_accounts_for_are_left_out(tmp_path, tree, extension):
    first = a_run(tmp_path, tree, "first")
    first.warm.restore()
    builds(first.cache, kernels={})
    if not extension:
        shutil.rmtree(first.cache / "aklr-kernels/hip")
    assert first.warm.save(with_modules=True, made_by={})["saved"]
    run = a_run(tmp_path, tree, "second")
    record = run.warm.restore()
    if extension:
        why = record["left_out"]["flydsl-runtime, triton"]
    else:
        assert record["used"] is None
        why = "; ".join(*record["rejected"].values())
    assert "no kernel package of the entry says which kernels" in why
    assert files(run.cache) == ([f"{HIP}/aklr_hip_0123.so", f"{HIP}/built"] if extension else [])


def test_an_entry_of_extensions_alone_has_no_compilers_cache_to_speak_of(tmp_path, tree):
    first = a_run(tmp_path, tree, "first")
    first.warm.restore()
    write(first.cache / HIP / "built")
    assert first.warm.save(with_modules=True, made_by={})["saved"]
    record = a_run(tmp_path, tree, "second").warm.restore()
    assert record["used"] and record["left_out"] == {}


def test_what_cannot_reach_aklr_keeps_the_compilers_caches(tmp_path, tree):
    added = (
        '"""Words about aklr.core, and how to import it."""\n'
        "import torch\nimport flydsl.compiler as flyc\nfrom aiter.ops import flydsl\n"
        "from . import helper\nfrom .helper import WIDTH\n"
        "def later():\n    from .not_in_this_specialization import other\n"
        "shared = importlib.import_module('aiter.ops')\n"
        "exec(compile(inspect.getsource(helper), 'helper', 'exec'))\nmodel.eval()\n"
    )
    run, record = built_with(tmp_path, tree, added)
    assert record["used"] and record["left_out"] == {} and record["restored"]["flydsl-runtime"] == 2


def triton_kernel(cache, kernel="HASH", files=("k.json", "k.hsaco"), named=None):
    """A kernel of Triton's cache as Triton writes one: its files, and a group naming them by their whole paths.
    ``named``: the group's text in place of that."""
    directory = cache / "triton" / kernel
    for name in files:
        write(directory / name, name)
    group = json.dumps({"child_paths": {name: str(directory / name) for name in files}})
    return write(directory / "__grp__k.json", group if named is None else named)


def read(cache, kernel="HASH"):
    """The paths of a kernel's group, or None where one of them is not there, which is when Triton compiles it."""
    paths = json.loads((cache / "triton" / kernel / "__grp__k.json").read_text())["child_paths"]
    return paths if all(Path(path).is_file() for path in paths.values()) else None


def built_and_saved(run, **kernels):
    for kernel, how in kernels.items():
        triton_kernel(run.cache, kernel, **how)
    record = run.warm.save(with_modules=True, made_by={"aklr_commit": "d" * 40})
    assert "not_saved" not in record, record


def written_again(file):
    """As Triton and FlyDSL write: under another name, then into place."""
    other = write(file.with_name(f"{file.name}.new"), file.read_text())
    other.replace(file)


def test_a_restored_triton_kernel_names_its_files_where_they_were_put(tmp_path, tree):
    first = a_run(tmp_path, tree, "first")
    first.warm.restore()
    builds(first.cache)
    built_and_saved(first, HASH={})
    shutil.rmtree(first.cache)  # as of a run on another machine: nothing of it is there
    second = a_run(tmp_path, tree, "second")
    record = second.warm.restore()
    directory = second.cache / "triton/HASH"
    assert read(second.cache) == {name: str(directory / name) for name in ("k.json", "k.hsaco")}
    assert record["triton_groups"] == {"moved": 1, "left_as_they_were": 0}
    # and again from what this run saves, in which the group names this run's directory
    builds(second.cache)
    built_and_saved(second, OTHER={})
    shutil.rmtree(second.cache)
    third = a_run(tmp_path, tree, "third")
    assert third.warm.restore()["triton_groups"] == {"moved": 2, "left_as_they_were": 0}
    assert read(third.cache) and read(third.cache, "OTHER")
    assert all(path.startswith(str(third.cache)) for path in read(third.cache, "OTHER").values())


BESIDE = ("k.json", "k.hsaco")


@pytest.mark.parametrize(
    "group",
    [
        # one of them is not there, and one in a directory of another name
        {"k.json": "/old/triton/HASH/k.json", "k.hsaco": "/old/triton/HASH/gone.hsaco"},
        {"k.json": "/old/triton/HASH/k.json", "k.hsaco": "/old/triton/OTHER/k.hsaco"},
        {"k.hsaco": "/old/elsewhere/k.hsaco"},
        {"k.hsaco": "/old/triton/HASH/.."},
        {"k.hsaco": 3},
        ["/old/triton/HASH/k.hsaco"],
        None,
    ],
)
def test_a_group_whose_files_are_not_all_beside_it_is_left_as_it_is(tmp_path, tree, group):
    text = "not json" if group is None else json.dumps({"child_paths": group})
    first = a_run(tmp_path, tree, "first")
    first.warm.restore()
    builds(first.cache)
    built_and_saved(first, HASH={"named": text}, OTHER={})
    second = a_run(tmp_path, tree, "second")
    record = second.warm.restore()
    assert record["used"] == entry(tmp_path).name
    assert (second.cache / "triton/HASH/__grp__k.json").read_text() == text
    assert record["triton_groups"] == {"moved": 1, "left_as_they_were": 1}


def test_what_is_built_again_although_restored_is_counted(tmp_path, tree):
    first = a_run(tmp_path, tree, "first")
    first.warm.restore()
    builds(first.cache)
    built_and_saved(first, HASH={}, OTHER={})
    assert first.warm.count()["rewritten"] == {"aklr-kernels/hip": 0, "flydsl-runtime": 0, "triton": 0}
    second = a_run(tmp_path, tree, "second")
    second.warm.restore()
    untouched = second.warm.count()
    assert untouched["rewritten"] == {"aklr-kernels/hip": 0, "flydsl-runtime": 0, "triton": 0}
    assert untouched["rewritten_means"] == warm_cache.REWRITTEN
    read(second.cache)  # reading is no writing
    triton_kernel(second.cache, "NEW")
    assert second.warm.count()["rewritten"]["triton"] == 0 and second.warm.count()["built"]["triton"] == 1
    written_again(second.cache / "triton/HASH/__grp__k.json")  # the same words: still built again
    written_again(second.cache / f"flydsl-runtime/{RUNTIME[0]}/0001.pkl")
    written_again(second.cache / HIP / "aklr_hip_0123.so")
    assert second.warm.count()["rewritten"] == {"aklr-kernels/hip": 1, "flydsl-runtime": 1, "triton": 1}

"""Prepare a directory the checks without a card run in (flow/checkimage.py), from the name of the serving image.

    python3 -I prepare_image.py --image name@sha256:… --out NEW_DIR [--from UNPACKED]
        [--aiter-commit C --aiter-repo REPO --ck-repo REPO --flydsl-wheel FILE [--aiter-version V]] [--cores 0-63]

Without --from the image is unpacked with crane, which has to be on PATH. With --from, an unpacked directory of the
same image is shared by hard link and never written. Where --aiter-commit names another AITER than the image holds,
the sources of that commit are put in its place, with the composable_kernel its tree names and the FlyDSL it asks for,
and its modules are built inside the image as the image's own were, by AITER's setup.py. That runs as nobody in a
chroot with its own user, network, IPC and process namespaces: it is AITER's code, not an agent's. It needs root and
takes an hour or more on 64 cores; a module that does not build is named and left out, and a check that needs it says
so.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from discover import registry
from discover.flow import checkimage

NOBODY = 65534
CK = "3rdparty/composable_kernel"
NODES = {"null": (1, 3), "zero": (1, 5), "random": (1, 8), "urandom": (1, 9)}
COMPUTE_UNITS = 256
# AITER sizes its compile jobs from /proc/meminfo, which the build's chroot does not have
MEMINFO = "".join(
    f"{name}: {size} kB\n"
    for name, size in (
        ("MemTotal", 268435456),
        ("MemFree", 268435456),
        ("MemAvailable", 268435456),
        ("Buffers", 0),
        ("Cached", 0),
        ("SwapTotal", 0),
        ("SwapFree", 0),
    )
)
# hipcc asks /proc/self/exe where it is: answered, in the build alone, from the name the program was executed by
SHIM = r"""#define _GNU_SOURCE
#include <dlfcn.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <unistd.h>
ssize_t readlink(const char *path, char *buf, size_t n) {
  static ssize_t (*real)(const char *, char *, size_t);
  if (!real) real = (ssize_t(*)(const char *, char *, size_t))dlsym(RTLD_NEXT, "readlink");
  if (strcmp(path, "/proc/self/exe") == 0) {
    const char *run = (const char *)getauxval(AT_EXECFN);
    char full[PATH_MAX];
    if (run && realpath(run, full)) {
      size_t len = strlen(full);
      if (len > n) len = n;
      memcpy(buf, full, len);
      return (ssize_t)len;
    }
  }
  return real(path, buf, n);
}
"""
# AITER's setup.py, whose import builds the modules. A module that does not build is named and the others are still
# built: setup.py would drop the ones not yet started. A FlyDSL precompile that fails is said and does not stop them
BUILD = """import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "aiter"))
from jit import core

whole_module = core.build_module


def one_module(md_name, *args, **kwargs):
    try:
        whole_module(md_name, *args, **kwargs)
    except RuntimeError as error:
        print(f"[prepare] left out {md_name}: {error}", flush=True)


core.build_module = one_module

os.environ["AITER_AOT_IMPORT"] = "1"
try:
    import aiter.aot.flydsl.common as common
except ImportError:
    common = None
del os.environ["AITER_AOT_IMPORT"]
if common:
    whole = common.run_aot

    def guarded(cache_dir):
        try:
            whole(cache_dir)
        except AssertionError as error:
            print(f"[prepare] {error}")

    common.run_aot = guarded
sys.argv = ["setup.py", "--help-commands"]
runpy.run_path(os.path.join(os.getcwd(), "setup.py"), run_name="__main__")
"""


class Refused(Exception):
    pass


def output(command, **kwargs):
    done = subprocess.run(command, capture_output=True, **kwargs)
    if done.returncode:
        said = done.stderr.decode(errors="replace").strip()[-800:]
        raise Refused(f"{Path(command[0]).name} failed: {said}")
    return done.stdout


def git(repository, *words, **env):
    command = ["git", "-c", "safe.directory=*", "-C", str(repository), *words]
    return output(command, env=os.environ | {"GIT_NO_LAZY_FETCH": "1"} | env)


def replace(path, data):
    """Write ``path`` anew: a file shared by hard link with where the image came from is left as it is."""
    path = Path(path)
    path.unlink(missing_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    path.chmod(0o644)


def unpack(image, out):
    if not shutil.which("crane"):
        raise Refused("crane is not on PATH: install it, or give --from an unpacked directory of the image")
    manifest = output(["crane", "manifest", image])
    if f"sha256:{hashlib.sha256(manifest).hexdigest()}" != registry.image_digest(image):
        raise Refused("the manifest the registry gave is not the one the name's digest is of")
    replace(out / "manifest.json", manifest)
    replace(out / "config.json", output(["crane", "config", image]))
    (out / "rootfs").mkdir()
    with subprocess.Popen(["crane", "export", image, "-"], stdout=subprocess.PIPE) as export:
        output(["tar", "-x", "-C", str(out / "rootfs")], stdin=export.stdout)
    if export.returncode:
        raise Refused("crane export failed")
    (out / "rootfs/dev").mkdir(exist_ok=True)
    for name, numbers in NODES.items():
        node = out / "rootfs/dev" / name
        if not node.exists():
            os.mknod(node, 0o666 | stat.S_IFCHR, os.makedev(*numbers))
            node.chmod(0o666)  # mknod takes the umask off the mode, and the checks open them as nobody


def share(image, source, out):
    """``out`` as the unpacked directory ``source`` of ``image``, its files shared by hard link."""
    manifest = (source / "manifest.json").read_bytes()
    if f"sha256:{hashlib.sha256(manifest).hexdigest()}" != registry.image_digest(image):
        raise Refused("--from was not unpacked from that image: its manifest.json is another")
    output(["cp", "-al", str(source / "rootfs"), str(out / "rootfs")])
    replace(out / "manifest.json", manifest)
    replace(out / "config.json", (source / "config.json").read_bytes())


def blob_of(path):
    data = os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def put_sources(repository, commit, into):
    """The files of ``commit`` below ``into``, each held to the commit; {path: commit} of what its tree links to."""
    linked = {}
    with tempfile.TemporaryDirectory() as scratch:
        index = {"GIT_INDEX_FILE": f"{scratch}/index"}
        git(repository, "read-tree", commit, **index)
        into.mkdir(parents=True, exist_ok=True)
        git(repository, f"--work-tree={into}", "checkout-index", "-a", "-f", **index)
    for line in git(repository, "ls-tree", "-r", "-z", commit).split(b"\0"):
        if not line:
            continue
        said, name = line.decode().split("\t", 1)
        mode, kind, blob = said.split()
        if kind == "commit":
            linked[name] = blob
        elif mode != "160000" and blob_of(into / name) != blob:
            raise Refused(f"{name} as written is not the file of commit {commit[:12]}")
    return linked


def version_of(repository, commit):
    """As AITER's own build names a commit: the last release tag, and how many commits after it."""
    try:
        said = git(repository, "describe", "--tags", "--long", "--match", "v[0-9]*", commit).decode()
    except Refused:
        return f"0.0.0+g{commit[:9]}"
    tag, after, _ = said.strip().rsplit("-", 2)
    return tag.removeprefix("v") + (f".post{after}" if int(after) else "")


def site_of(rootfs):
    """The directory the image's AITER is recorded in, and the checkout it is installed from."""
    records = [p for site in checkimage.SITES for p in rootfs.glob(f"{site}/amd_aiter-*.dist-info")]
    if len(records) != 1:
        raise Refused(f"the image holds {len(records)} installed records of AITER, and one is wanted")
    said = json.loads((records[0] / "direct_url.json").read_text())
    if not said.get("dir_info", {}).get("editable") or not said.get("url", "").startswith("file:///"):
        raise Refused("the image's AITER is not installed from a checkout in place: it cannot be replaced")
    return records[0], said["url"].removeprefix("file://")


def put_record(old, checkout, commit, version):
    new = old.parent / f"amd_aiter-{version}.dist-info"
    keep = {
        name: (old / name).read_bytes()
        for name in ("INSTALLER", "WHEEL", "top_level.txt")
        if (old / name).is_file()
    }
    shutil.rmtree(old)
    new.mkdir()
    new.chmod(0o755)
    url = {"url": f"file://{checkout}", "dir_info": {"editable": True}}
    direct = json.dumps(url | {"vcs_info": {"vcs": "git", "commit_id": commit}})
    metadata = f"Metadata-Version: 2.1\nName: amd-aiter\nVersion: {version}\n"
    for name, data in (keep | {"METADATA": metadata, "direct_url.json": direct}).items():
        replace(new / name, data)


def put_flydsl(repository, commit, wheel, site):
    asked = git(repository, "show", f"{commit}:requirements.txt").decode()
    if not (wanted := re.search(r"^flydsl==([0-9.]+)", asked, re.M)):
        return
    if not wheel or not Path(wheel).name.startswith(f"flydsl-{wanted[1]}-"):
        raise Refused(f"that AITER asks for flydsl {wanted[1]}: give its wheel as --flydsl-wheel")
    for old in [*site.glob("flydsl"), *site.glob("flydsl-*.dist-info"), *site.glob("flydsl.libs")]:
        shutil.rmtree(old)
    with zipfile.ZipFile(wheel) as held:
        for one in held.infolist():
            # a file that is there may be shared with where the image came from: never written through
            if not one.is_dir() and (site / one.filename).is_file():
                (site / one.filename).unlink()
            held.extract(one, site)  # zipfile takes no name out of its directory
    output(["chmod", "-R", "a+rX", *map(str, site.glob("flydsl*"))])


def put_environment(out, commit):
    config = json.loads((out / "config.json").read_text())
    env = [one for one in config["config"]["Env"] if not one.startswith("AITER_COMMIT=")]
    config["config"]["Env"] = [*env, f"AITER_COMMIT={commit}"]
    replace(out / "config.json", json.dumps(config, indent=1))


def build(rootfs, checkout, version, arch, cores):
    """Build AITER's modules in place below ``rootfs``, as nobody in the image, for what the image's own were built
    for. What setup.py said is in a log; the names of the modules that do not build are returned."""
    sources, work = Path(f"{rootfs}{checkout}"), rootfs / "tmp/aitbuild"
    for made in (work / "bin", work / "home/tmp"):
        made.mkdir(parents=True)
    for made in (work / "home", work / "home/tmp"):
        os.chown(made, NOBODY, NOBODY)
    card = f"Agent 1\n  Name: {arch}\n  Device Type: GPU\n  Compute Unit: {COMPUTE_UNITS}\n"
    replace(work / "bin/rocminfo", f"#!/bin/sh\ncat <<'EOF'\n{card}EOF\n")
    (work / "bin/rocminfo").chmod(0o755)
    replace(work / "shim.c", SHIM)
    replace(work / "build.py", BUILD)
    given = dict(
        e.split("=", 1) for e in json.loads((rootfs.parent / "config.json").read_text())["config"]["Env"]
    )
    for sdk in rootfs.glob("opt/*/lib/python3*/site-packages/_rocm_sdk_devel"):
        below = f"/{sdk.relative_to(rootfs)}"
        given["LD_LIBRARY_PATH"] = f"{below}/lib/llvm/lib:{below}/lib:{given.get('LD_LIBRARY_PATH', '')}"
    given |= {
        "PATH": f"/tmp/aitbuild/bin:{given.get('PATH', '/usr/bin:/bin')}",
        "HOME": "/tmp/aitbuild/home",
        "TMPDIR": "/tmp/aitbuild/home/tmp",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2",
        "HIP_VISIBLE_DEVICES": "",
        "CUDA_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "",
        "GPU_ARCHS": given.get("GPU_ARCH_LIST") or arch,
        "PREBUILD_KERNELS": "1",
        "ENABLE_CK": "1",
        "SETUPTOOLS_SCM_PRETEND_VERSION": version,
        "AITER_MAX_JOBS": str(cores.count),
        "LD_PRELOAD": "/tmp/aitbuild/home/shim.so",
    }
    replace(work / "env.sh", "".join(f"export {k}={shlex.quote(v)}\n" for k, v in given.items()))
    meminfo = rootfs / "proc/meminfo"
    meminfo.parent.mkdir(exist_ok=True)
    held = meminfo.read_bytes() if meminfo.is_file() else None
    meminfo.unlink(missing_ok=True)
    meminfo.write_text(MEMINFO)
    meminfo.chmod(0o644)
    log = rootfs.parent / "build.log"
    try:
        output(["chown", "-R", f"{NOBODY}:{NOBODY}", str(sources)])
        enter = ["nice", "taskset", "-c", cores.list, "setpriv", "--pdeathsig", "KILL", f"--reuid={NOBODY}"]
        enter += [f"--regid={NOBODY}", "--clear-groups", "unshare", "--user", "--map-root-user", "--net"]
        enter += ["--ipc", "--pid", "--fork", "--kill-child", "chroot", str(rootfs), "/bin/sh", "-c"]
        shim = "cd /tmp/aitbuild/home && PATH=/usr/bin:/bin gcc -O2 -shared -fPIC -o shim.so ../shim.c -ldl"
        output([*enter, f"export TMPDIR=/tmp/aitbuild/home/tmp; {shim}"])
        script = f". /tmp/aitbuild/env.sh; cd {shlex.quote(checkout)} && python3 -B /tmp/aitbuild/build.py"
        with log.open("wb") as said:
            code = subprocess.run(
                [*enter, script], stdout=said, stderr=said, env={"PATH": os.environ["PATH"]}
            )
        if code.returncode:
            raise Refused(f"the build ended with {code.returncode}: see build.log beside rootfs")
        return sorted(set(re.findall(r"\[prepare\] left out (\w+):", log.read_text(errors="replace"))))
    finally:
        output(["chown", "-R", "0:0", str(sources)])
        output(["chmod", "-R", "go-w,a+rX", str(sources)])
        for left in (rootfs / "dev/shm").glob("__KMP_REGISTERED_LIB_*"):
            left.unlink()
        meminfo.unlink()
        if held is not None:
            meminfo.write_bytes(held)
            meminfo.chmod(0o444)
        shutil.rmtree(work)


class Cores:
    def __init__(self, said):
        if said:
            found = set()
            for part in said.split(","):
                low, _, high = part.partition("-")
                found |= set(range(int(low), int(high or low) + 1))
        else:
            found = set(sorted(os.sched_getaffinity(0))[-64:])
        self.count, self.list = len(found), ",".join(map(str, sorted(found)))


def prepare(args):
    os.umask(0o022)  # the build runs as nobody: it has to read what is written here
    out = Path(args.out).resolve()
    out.mkdir(parents=True)  # a directory that is there is not written into
    out.chmod(0o755)
    if closed := checkimage.closed_to_the_sandbox(out):
        raise Refused(
            f"the build and the checks run as nobody, which cannot pass through {closed}: chmod o+x it"
        )
    if args.source:
        share(args.image, Path(args.source).resolve(), out)
    else:
        unpack(args.image, out)
    rootfs = out / "rootfs"
    if found := checkimage.aklr_copy(out):
        raise Refused(
            f"the image holds a copy of AKLR at {found}: unpack it anew, or give --from one that does not"
        )
    held = checkimage.installed_aiter(out)
    if args.aiter_commit and not (held and registry.same_commit(held, args.aiter_commit)):
        if not (args.aiter_repo and args.ck_repo):
            raise Refused("another AITER than the image's needs --aiter-repo and --ck-repo")
        commit = (
            git(args.aiter_repo, "rev-parse", "--verify", f"{args.aiter_commit}^{{commit}}").decode().strip()
        )
        record, checkout = site_of(rootfs)
        # the build ends by reading every installed record, as nobody: found out now and not an hour from now
        if shut := [p.name for p in record.parent.glob("*.dist-info") if p.stat().st_mode & 0o005 != 0o005]:
            raise Refused(
                f"the build runs as nobody and cannot read {', '.join(sorted(shut))}: was something installed into "
                "the directory after the image was unpacked?"
            )
        sources = checkimage.inside(rootfs, checkout)
        shutil.rmtree(sources)
        linked = put_sources(args.aiter_repo, commit, sources)
        if set(linked) - {CK}:
            raise Refused(f"that AITER links to more than composable_kernel: {', '.join(sorted(linked))}")
        for name, linked_commit in linked.items():
            put_sources(args.ck_repo, linked_commit, sources / name)
        version = args.aiter_version or version_of(args.aiter_repo, commit)
        replace(sources / "aiter/_version.py", f'__version__ = version = "{version}"\n')
        put_record(record, checkout, commit, version)
        put_flydsl(args.aiter_repo, commit, args.flydsl_wheel, record.parent)
        put_environment(out, commit)
        left = build(rootfs, checkout, version, args.arch, Cores(args.cores))
        if not (built := len(list((sources / "aiter/jit").glob("*.so")))):
            raise Refused("no AITER module was built: see build.log beside rootfs")
        print(f"{built} AITER modules built")
        if left:
            print(f"{len(left)} do not build and are left out: {', '.join(left)}")
    if why := checkimage.unfit(out, registry.image_digest(args.image), args.aiter_commit)[0]:
        raise Refused(f"what was prepared does not serve: {why}")
    print(f"prepared: AITER {checkimage.installed_aiter(out)[:12]} of {args.image}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--image", required=True, help="name@sha256:…, the image the workload is served on")
    parser.add_argument("--out", required=True, help="a directory that is not there yet")
    parser.add_argument("--from", dest="source", help="an unpacked directory of the same image")
    parser.add_argument(
        "--aiter-commit", help="the AITER the workload is served on, where not the image's own"
    )
    parser.add_argument("--aiter-repo", help="a git repository of AITER that holds it")
    parser.add_argument(
        "--aiter-version", help="of that commit, where the repository has no tags to tell it by"
    )
    parser.add_argument("--ck-repo", help="a git repository of composable_kernel that holds what AITER names")
    parser.add_argument("--flydsl-wheel", help="the wheel of the FlyDSL that AITER asks for")
    parser.add_argument("--arch", default="gfx950", help="of the card the workload is served on")
    parser.add_argument("--cores", help="what the build may run on, e.g. 0-63 (default: the last 64)")
    args = parser.parse_args(argv)
    if "@sha256:" not in args.image:
        parser.error("--image names the image by its digest: name@sha256:…")
    try:
        prepare(args)
    except (Refused, OSError, ValueError) as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()

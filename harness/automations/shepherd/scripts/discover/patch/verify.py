"""Apply a patch to a copy of the AKLR tree and check one case in the serving image, with no card and no network.

    python3 -I verify.py --repo REPO --base REV --case case.json [--patch p.diff] --image DIR --out result.json

``--image`` holds rootfs/ and config.json of the serving image. The patch and the tree run as nobody in a chroot
with its own user, network, IPC and process namespaces, held as the job's programs are (confine.py): a new session
keyring and no system call on kernel keys, no unix socket, Landlock to the image and the check's own directory. So it
has to be started as root. What the check writes there is
taken back only as sandbox.publish takes anything a confined program made. The check prints facts, and verdict.py
judges them outside the sandbox. The facts still come from the interpreter that imports the patched tree, which code
written to deceive could forge: a "taken" says that a patch that means well is wired, not that a patch is safe to
merge.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from discover import sandbox
from discover.patch import verdict

HERE = Path(__file__).resolve().parent
NOBODY = "65534"


# the files of the check that run inside the image
IN_IMAGE = ("verify_in_image.py", "built_call.py", "value_check.py", "baseline_check.py")


# the sandbox's launcher and the two modules it uses, copied where the sandbox's user can read them
TOOLS = (HERE / "confine.py", HERE.parent / "netns.py", sandbox.LANDLOCK)
# of the image, not granted as a whole: what other checks put below /tmp, /proc and /sys, the devices, and /etc, of
# which only the files the job's programs read are
LEFT_OUT = ("tmp", "proc", "sys", "dev", "etc")


def image_reads(rootfs, scratch):
    """What the check reads. A link is left out: granted, it would be what it names on this machine."""
    tops = [path for path in Path(rootfs).iterdir() if path.name not in LEFT_OUT and path.is_dir()]
    named = [Path(rootfs, path.lstrip("/")) for path in sandbox.SYSTEM if path.startswith("/etc/")]
    reads = [str(path) for path in (*sorted(tops), *named) if path.exists() and not path.is_symlink()]
    reads.append(str(scratch))
    if unnamed := [path for path in reads if ":" in path]:
        raise ValueError(f"a path with a colon cannot be given to the sandbox: {unnamed[0]}")
    return reads


def confined(scratch, rootfs, command):
    """The command line that runs ``command`` as nobody with ``rootfs`` as its root, writing below ``scratch/home``."""
    tools = Path(scratch) / "tools"
    tools.mkdir()
    tools.chmod(0o755)
    for source in TOOLS:
        shutil.copyfile(source, tools / source.name)
        (tools / source.name).chmod(0o644)
    reads = ":".join(image_reads(rootfs, scratch))
    inside = [
        "setpriv",
        "--pdeathsig",
        "KILL",
        f"--reuid={NOBODY}",
        f"--regid={NOBODY}",
        "--clear-groups",
        "unshare",
        "--user",
        "--map-root-user",
        "--net",
        "--ipc",
        "--pid",
        "--fork",
        "--kill-child",
        sys.executable,
        "-I",
        str(tools / "confine.py"),
    ]
    # netns.py joins the keyring as root and puts its number after the words it is told to count
    return [
        sys.executable,
        "-I",
        str(tools / "netns.py"),
        "--new-keyring",
        str(len(inside)),
        *inside,
        str(rootfs),
        str(Path(scratch) / "home"),
        reads,
        *command,
    ]


def run(command, **kwargs):
    return subprocess.run(command, capture_output=True, text=True, **kwargs)


def held(command, limit):
    """Run a sandbox's ``command`` below a reaper, as the job's own are (sandbox.reaped), with nothing of the job's
    environment but PATH. What ``subprocess.run`` returns, or None past ``limit`` seconds, all of it ended."""
    process = subprocess.Popen(
        [str(word) for word in sandbox.reaped(command)],
        cwd="/",
        env={"PATH": os.environ["PATH"]},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        said, complained = process.communicate(timeout=limit)
    except BaseException as error:
        sandbox.end(process)
        process.communicate()
        if isinstance(error, subprocess.TimeoutExpired):
            return None
        raise
    return subprocess.CompletedProcess(command, process.returncode, said, complained)


def tree_at(repo, base, patch, into):
    """``base`` of ``repo`` below ``into``, with ``patch`` applied; the reason when it does not apply."""
    into.mkdir()
    archive = subprocess.run(
        ["git", "-c", f"safe.directory={repo}", "-C", repo, "archive", "--format=tar", base],
        check=True,
        capture_output=True,
    )
    subprocess.run(["tar", "-xf", "-", "-C", into], input=archive.stdout, check=True)
    if patch:
        done = run(
            ["git", "apply", "--whitespace=nowarn", str(Path(patch).resolve())],
            cwd=into,
            env={"PATH": os.environ["PATH"], "GIT_CEILING_DIRECTORIES": str(into.parent)},
        )
        if done.returncode:
            return done.stderr.strip()[-400:]
    return None


def unlinked(root, relative):
    """Whether ``relative`` below ``root`` is reached through directories alone, none of them a link."""
    at = Path(root)
    for part in Path(relative).parts:
        at = at / part
        try:
            if not stat.S_ISDIR(os.lstat(at).st_mode):
                return False
        except OSError:
            return False
    return True


def collected(scratch, relative, target):
    """Copy the directory ``relative`` that a confined program may have left below ``scratch`` to ``target``. None
    where that was done or there is nothing to take, else why none of it was taken."""
    made = Path(scratch) / relative
    if not os.path.lexists(made) and unlinked(scratch, Path(relative).parent):
        return None
    if not unlinked(scratch, relative):
        return f"{relative} is not reached through directories alone"
    try:
        sandbox.publish(made, Path(target))
    except (OSError, ValueError) as error:
        shutil.rmtree(target, ignore_errors=True)
        return str(error)
    return None


def vacant(target):
    """Whether what a check makes can be written at ``target``: it is absent or an empty directory, and no link."""
    if not os.path.lexists(target):
        return True
    return not os.path.islink(target) and os.path.isdir(target) and not os.listdir(target)


def touched_by(patch):
    """The files a patch changes, as git reads it."""
    done = run(["git", "apply", "--numstat", "-z", str(Path(patch).resolve())], cwd="/")
    if done.returncode:
        return []
    return [entry.split("\t", 2)[2] for entry in done.stdout.split("\0") if entry.count("\t") >= 2]


def rocminfo(case):
    """What the sample's card says of itself, laid out as rocminfo does: AITER reads a card's compute units only from
    a block of an agent that says it is a GPU."""
    lines = ("*******", "Agent 1", "*******", f"  Name:                    {case['device']['arch']}")
    lines += (
        "  Device Type:             GPU",
        f"  Compute Unit:            {case.get('compute_units') or 256}",
    )
    return "".join(f"{line}\n" for line in lines)


# what of the sample's AITER commit the check imports or may compile from. hsa/ holds code built for a card and is not
SAMPLED = ("aiter", "csrc", "gradlib")
# hex digits below which a commit's name does not say which commit it is
ABBREVIATED = 9


def same_commit(one, other):
    """Whether two names of a commit, either of which may be abbreviated, name the same one."""
    short, long = sorted((str(one or "").lower(), str(other or "").lower()), key=len)
    return len(short) >= ABBREVIATED and long.startswith(short)


def from_git(repository, *arguments, given=None):
    """git's answer about a repository that is only read, in bytes, or None. Neither its settings nor this process's
    environment decide what is seen, and nothing is fetched for it."""
    command = ["git", "--no-replace-objects", "--no-optional-locks", "-c", f"safe.directory={repository}"]
    command += [
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.hooksPath=/dev/null",
        "-C",
        str(repository),
        *arguments,
    ]
    env = {"PATH": os.environ["PATH"], "GIT_NO_LAZY_FETCH": "1"}
    done = subprocess.run(command, input=given, capture_output=True, env=env, timeout=600, check=False)
    return done.stdout if done.returncode == 0 else None


def files_of(repository, commit):
    """{path: blob} of the files of ``commit`` that SAMPLED names, with the modules that stand beside the package."""
    found = {}
    for entry in filter(
        None, (from_git(repository, "ls-tree", "-r", "-z", "--full-tree", commit) or b"").split(b"\0")
    ):
        described, _, path = entry.partition(b"\t")
        mode, _, blob = described.split()
        parts = os.fsdecode(path).split("/")
        if mode.startswith(b"100") and (parts[0] in SAMPLED or len(parts) == 1 and parts[0].endswith(".py")):
            found["/".join(parts)] = blob
    return found


def put_sampled(said, repository, into, inside):
    """Put the AITER that the sample was served on below ``into``, which the image reaches at ``inside``: the commit's
    own files, each compared with the commit's name for it, and the record of the distribution that AKLR reads the
    version and the commit from. None where it is put, else why not."""
    if repository is None:
        return "no repository of AITER was given to take it from (--aiter-repo)"
    version = str(said.get("version") or "")
    if not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z.+_-]*", version):
        return "the sample records no version of it, and AKLR chooses by the version"
    if not (
        found := from_git(repository, "rev-parse", "--verify", "--quiet", f"{said['commit']}^{{commit}}")
    ):
        return f"the repository does not hold commit {said['commit']}"
    commit = found.decode().strip()
    # git also resolves a branch or HEAD, which names no one commit
    if not commit.startswith(str(said["commit"]).lower()):
        return f"{said['commit']} is not the name of a commit that the repository holds"
    if (named := re.search(r"\+g([0-9a-f]+)", version)) and not commit.startswith(named[1]):
        return f"the recorded version {version} is not of commit {commit[:12]}"
    wanted = files_of(repository, commit)
    if "aiter/__init__.py" not in wanted:
        return f"commit {commit[:12]} holds no aiter package"
    # a commit can be made to hold "..", and these files are written outside the sandbox
    if any({"", ".", ".."} & set(name.split("/")) for name in wanted):
        return f"commit {commit[:12]} holds a name that leaves its directory"
    read = from_git(
        repository, "cat-file", "--batch", given=b"".join(blob + b"\n" for blob in wanted.values())
    )
    if read is None:
        return f"the files of commit {commit[:12]} cannot be read"
    at = 0
    for name, blob in wanted.items():
        head = read.index(b"\n", at)
        size = int(read[at:head].split()[2])
        data, at = read[head + 1 : head + 1 + size], head + 2 + size
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode() != blob:
            return f"{name} as read is not the file of commit {commit[:12]}"
        (into / name).parent.mkdir(parents=True, exist_ok=True)
        (into / name).write_bytes(data)
    # what a build writes and git does not hold
    (into / "aiter" / "_version.py").write_text(f'__version__ = version = "{version}"\n')
    record = into / f"amd_aiter-{version}.dist-info"
    record.mkdir()
    (record / "METADATA").write_text(f"Metadata-Version: 2.1\nName: amd-aiter\nVersion: {version}\n")
    direct = {"url": f"file://{inside}", "dir_info": {"editable": True}}
    (record / "direct_url.json").write_text(
        json.dumps(direct | {"vcs_info": {"vcs": "git", "commit_id": commit}})
    )
    return None


def check(repo, base, case, patch, image, limit=600, calls=None, aiter_repo=None):
    """``calls``: a new directory to take the calls that AKLR's dispatch records during the check (AKLR_EXPORT)."""
    if calls and not vacant(calls):
        raise SystemExit(f"{calls} is there already: what a check makes is written once")
    started = time.time()
    image = Path(image).resolve()
    rootfs = image / "rootfs"
    scratch = Path(tempfile.mkdtemp(prefix="verify-", dir=rootfs / "tmp"))
    try:
        scratch.chmod(0o755)
        if why := tree_at(repo, base, patch, scratch / "tree"):
            return {"verdict": "not_taken", "why": f"the patch does not apply: {why}", "applied": False}
        config = json.loads((image / "config.json").read_text())
        given = dict(e.split("=", 1) for e in config["config"]["Env"])
        inside = f"/tmp/{scratch.name}"
        # the AITER that the sample was served on, not another that the image happens to hold
        said, held_by_image = case.get("aiter") or {}, given.get("AITER_COMMIT")
        aiter = {k: said.get(k) for k in ("commit", "version")} | {
            "image_commit": held_by_image,
            "from": "image",
        }
        if not same_commit(held_by_image, said.get("commit")):
            if not said.get("commit"):
                why = "the sample does not say which AITER it was served on"
            elif why := put_sampled(said, aiter_repo, scratch / "aiter_sampled", f"{inside}/aiter_sampled"):
                both = f"the image holds {str(held_by_image)[:12]} and the sample was served on {said['commit'][:12]}"
                why = f"{both}: {why}"
            if why:
                why = f"the AITER of the check is not the sample's: {why}"
                return {"verdict": "undecided", "why": why, "applied": True, "aiter": aiter | {"from": None}}
            aiter["from"] = "sample_sources"
        for name in IN_IMAGE:
            shutil.copyfile(HERE / name, scratch / name)
        (scratch / "case.json").write_text(json.dumps(case))
        for found in [scratch, *scratch.rglob("*")]:
            if not found.is_symlink() and "home" not in found.relative_to(scratch).parts[:1]:
                found.chmod(0o755 if found.is_dir() else 0o644)
        (scratch / "home").mkdir()
        (scratch / "home" / "tmp").mkdir()
        for made in (scratch / "home", scratch / "home" / "tmp"):
            os.chown(made, int(NOBODY), int(NOBODY))
        # AITER asks rocminfo which card it is on; the only thing told is what the sample's card was
        (scratch / "bin").mkdir()
        (scratch / "bin" / "rocminfo").write_text("#!/bin/sh\ncat <<'EOF'\n" + rocminfo(case) + "EOF\n")
        (scratch / "bin" / "rocminfo").chmod(0o755)
        (scratch / "bin").chmod(0o755)
        given["PATH"] = f"{inside}/bin:{given.get('PATH', '/usr/bin:/bin')}"
        served = (case.get("server") or {}).get("env") or {}
        env = [
            *(f"{k}={v}" for k, v in given.items()),
            # what the sample's server was started with; a value left for the launcher to fill in is not one
            *(f"{k}={v}" for k, v in served.items() if "${" not in str(v)),
            f"HOME={inside}/home",
            f"AITER_JIT_DIR={inside}/home/jit",
            f"TMPDIR={inside}/home/tmp",
            "PYTHONDONTWRITEBYTECODE=1",
            "OMP_NUM_THREADS=2",
            *(f"{k}={v}" for k, v in sandbox.NO_CARD.items()),
            "ROCR_VISIBLE_DEVICES=",
            f"PYTHONPATH={inside}/tree"
            + (f":{inside}/aiter_sampled" if aiter["from"] == "sample_sources" else ""),
            "AKLR_SGLANG_PLUGIN=1",
            "AKLR_TRACE=all",
        ]
        if calls:
            env += ["AKLR_EXPORT=1", f"AKLR_EXPORT_DIR={inside}/home/calls"]
        inner = ["/usr/bin/env", "-i", *env, "python3", "-B", f"{inside}/verify_in_image.py"]
        command = confined(scratch, rootfs, [*inner, f"{inside}/case.json", f"{inside}/tree"])
        if (done := held(command, limit)) is None:
            return {"verdict": "undecided", "why": f"the check did not end in {limit} s", "applied": True}
        lines = [x for x in done.stdout.splitlines() if x.startswith("FACTS ")]
        if len(lines) > 1:
            result = verdict.undecided("the check's output holds its facts more than once")
        elif done.returncode or not lines:
            tail = (done.stderr or done.stdout).strip().splitlines()[-30:]
            # the last line a failed Python says is the error: a reader has to see it without opening the record
            said = f": {tail[-1].strip()[:300]}" if tail else ""
            result = verdict.undecided(f"the check ended with exit {done.returncode}{said}", {"log": tail})
        else:
            try:
                facts = json.loads(lines[0][len("FACTS ") :])
            except ValueError:
                facts = None
            result = verdict.judge(case, facts, touched_by(patch) if patch else None)
            result["trace"] = [x for x in done.stdout.splitlines() if x.startswith("[aklr")][:20]
        imported = result.pop("aiter_file", None)
        aiter |= {"file": imported, "installed": result.pop("aiter_version", None)}
        if (
            aiter["from"] == "sample_sources"
            and imported
            and not imported.startswith(f"{inside}/aiter_sampled/")
        ):
            result = verdict.undecided(f"the check imported {imported}, not the sample's AITER") | {
                "trace": []
            }
        result["aiter"] = aiter
        if calls:
            Path(calls).parent.mkdir(parents=True, exist_ok=True)
            if why := collected(scratch, "home/calls", calls):
                result |= {"verdict": "undecided", "why": f"what the check left was not taken: {why}"}
            result["call_files"] = sorted(path.name for path in Path(calls).glob("calls.*.jsonl"))
        return result | {"applied": True, "seconds": round(time.time() - started, 1)}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("repo", "base", "case", "image", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--patch")
    parser.add_argument(
        "--aiter-repo",
        help="a git repository of AITER, to take the sample's from where the image holds another; nothing is checked "
        "out or fetched",
    )
    parser.add_argument(
        "--calls", help="a new directory for the calls AKLR's dispatch records during the check"
    )
    parser.add_argument("--builder", help="a build.py that makes the outer arguments of the sampled call")
    parser.add_argument("--build-only", action="store_true", help="only say whether the built call stands")
    args = parser.parse_args()
    # told to end, this program ends as any other error does: the check in the image is ended and its directory removed
    signal.signal(signal.SIGTERM, lambda number, frame: sys.exit(128 + number))
    case = json.loads(Path(args.case).read_text())
    if args.builder:
        case |= {"builder": Path(args.builder).read_text(), "build_only": args.build_only}
    result = check(
        args.repo, args.base, case, args.patch, args.image, calls=args.calls, aiter_repo=args.aiter_repo
    )
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(result["verdict"], "-", result["why"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

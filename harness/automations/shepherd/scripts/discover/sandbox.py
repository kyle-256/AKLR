"""Runs an analysis agent where it reads its inputs, writes its own directory and reaches nothing but the model; and
runs apart the job's own programs, which read what others wrote: a sample's traces, the agents' answers.

kernel/sandbox.py confines a coding agent and the kernels it wrote; this differs where a discovery run needs it:

- the command is another user (nobody) when the job is root, so it has none of root's rights to the machine's files,
  and /dev/null can be opened where it belongs to nobody and a user namespace would not reach it;
- it has a network namespace of its own with loopback only, and can make no unix socket (netns.py): the model, a
  unix socket (endpoint.py), is reached through a relay on that loopback;
- it cannot use the kernel's keyrings; where the job is root, the one it is given is counted against root, not against
  its user (netns.py);
- of /dev it has only the null and random devices, and it has an IPC namespace of its own: it shares no memory or
  message queue with the machine's processes;
- of /etc it reads a few named files (SYSTEM), and of /sys nothing;
- the only /proc it can list is one of its own, which shows its own processes (own_proc). Where the machine does not
  let one be mounted it has no /proc but the list of processors, and a command that needs more does not run;
- it starts from an environment built here, not from the job's with names taken out;
- it does not outlive the run: it takes the run's death as its own, and watch.py stands by for what that misses;
- what is left of one that is ended from outside stays with its reaper (reaper.py), not with the machine;
- the inputs are given read-only and no clone of the code is made.

One of the job's own programs (apart) differs in this: it stays the job's user, to read what the job was given (where
that is root, root of a user namespace with nobody mapped beside it: userns.py); it reaches nothing, not even a model; it writes a directory of its own, from which the job takes files and directories
and nothing else (publish), after the program has ended.

Landlock (kernel/landlock.py) and the PID namespace are the same. Landlock does not restrict stat(): a path that is
already known can be asked whether it exists, but no file outside can be read and no directory listed.
"""

import contextlib
import functools
import glob
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

NOBODY = 65534
PORT = 8080  # of the sandbox's own loopback
# Not /opt: an interpreter kept there is added by its own prefix. Not the machine's /proc: see own_proc(). Not /sys, and of
# /etc only what is asked for below: it holds the machine's own secrets, and a program that stays the job's user reads
# what that user can. What a machine does not have is passed over.
SYSTEM = (
    *("/usr", "/bin", "/sbin", "/lib", "/lib64"),
    "/etc/ld.so.cache",  # where the loader finds libraries
    *("/etc/passwd", "/etc/group", "/etc/nsswitch.conf"),  # who the user is
    "/etc/hosts",  # what localhost resolves to
    "/etc/localtime",
    "/etc/gitconfig",  # which checkouts git takes to be safe
    *(
        "/etc/profile",
        "/etc/profile.d",
        "/etc/bash.bashrc",
    ),  # the agent's shell, which complains if it cannot
    "/etc/claude-code",  # what an organisation sets for the agent's client
    *sorted(glob.glob("/etc/python3*")),  # an interpreter's sitecustomize, where it is kept there
)
NAMESPACES = ("unshare", "--user", "--map-root-user", "--net", "--ipc", "--pid", "--fork", "--kill-child")
OWN_PROC = ("--mount", "--mount-proc")
MAPPING = ("--user", "--map-root-user")
HERE = Path(__file__).resolve().parent
LANDLOCK = HERE.parent / "kernel" / "landlock.py"
# how long a sandbox has to end once its reaper is told to, before the reaper is killed too
GRACE = 30
# more than any program of the job's hands back: a sample's pack is some hundreds of files and some 100 MB
MADE_FILES, MADE_BYTES = 100_000, 4 << 30
# No card is asked for in a sandbox, and /sys is not given: a ROCm build of torch there has to answer that there is none.
# With the profiler's registration on, its first question reads the cards' topology in /sys and aborts the process.
NO_CARD = {"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "", "ROCPROFILER_REGISTER_ENABLED": "0"}


class Stage:
    """A directory that both the job and the sandbox's user can reach.

    ``tools`` holds what the sandbox runs from, ``inputs`` what it reads, ``work`` one directory per agent.
    """

    PREFIX = "aklr-discover-"

    def __init__(self, parent=None, root=None):
        """``root``: the directory of an earlier stage to make again, for a run that resumes it: what was concluded
        there names its files."""
        # The system's temporary directory, unless the runner says where its job may write.
        parent = parent or os.environ.get("DISCOVER_STAGE_PARENT") or tempfile.gettempdir()
        if root is None:
            self.root = Path(tempfile.mkdtemp(prefix=self.PREFIX, dir=parent))
        else:
            self.root = Path(root)
            if self.root.parent != Path(parent) or not self.root.name.startswith(self.PREFIX):
                raise ValueError(f"{root} is no stage below {parent}")
            self.root.mkdir()  # not one that is still there
        self.tools, self.inputs, self.work = self.root / "tools", self.root / "in", self.root / "work"
        self.stack_aiter = []  # what the checker is told of another AITER; it stays outside the stage
        for directory in (self.root, self.tools, self.inputs, self.work):
            directory.mkdir(exist_ok=True)
            directory.chmod(0o755)
        for script in (HERE / "netns.py", LANDLOCK):
            shutil.copyfile(script, self.tools / script.name)
            (self.tools / script.name).chmod(0o644)
        self._telling = threading.Lock()
        # In a session of its own and holding none of this process's pipes: what ends the run does not end it.
        self.watch = subprocess.Popen(
            [sys.executable, "-I", str(HERE / "watch.py"), str(self.root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )

    def tell(self, sign, group):
        """Tell the watcher that the process group ``group`` started ("+") or ended ("-")."""
        with self._telling:
            self.watch.stdin.write(f"{sign}{group}\n")
            self.watch.stdin.flush()

    def add_tool(self, path, name):
        """A program the sandbox runs that is not below a system directory."""
        target = self.tools / name
        source = Path(path).resolve()
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        target.chmod(0o755)
        return target

    def add_input(self, source, name):
        """Copy a file or a tree into the inputs, readable by every user and writable by none but the job."""
        target = self.inputs / name
        if Path(source).is_dir():
            ignore = shutil.ignore_patterns("__pycache__", ".git", ".ruff_cache", ".pytest_cache")
            shutil.copytree(source, target, ignore=ignore, symlinks=True)
        else:
            shutil.copyfile(source, target)
        for found in (target, *(target.rglob("*") if target.is_dir() else ())):
            if not found.is_symlink():
                found.chmod(0o755 if found.is_dir() or os.access(found, os.X_OK) else 0o644)
        return target

    def add_agent(self, name):
        """The directory one agent may write, with its HOME."""
        directory = self.work / name
        for made in (directory, directory / "home", directory / "home/tmp"):
            made.mkdir()
            if os.getuid() == 0:
                os.chown(made, NOBODY, NOBODY)
        return directory

    def remove(self):
        shutil.rmtree(self.root, ignore_errors=True)
        self.watch.communicate()


def environment(stage, directory, extra=()):
    """The whole environment of an agent's process: nothing of the job's."""
    home = directory / "home"
    return {
        "PATH": f"{stage.tools}:{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home),
        "TMPDIR": str(home / "tmp"),
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        **NO_CARD,
        "OMP_NUM_THREADS": "2",
        **dict(extra),
    }


def as_user():
    """What starts the sandbox's command as its user."""
    other_user = [f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups"]
    # The run's death is the agent's: unshare takes the signal, and --kill-child ends the namespace with it. setpriv sets
    # it after the change of user, which would clear it.
    return ["setpriv", "--pdeathsig", "KILL", *(other_user if os.getuid() == 0 else [])]


@functools.cache
def own_proc():
    """Whether this machine lets a sandbox mount a /proc of its own. A container that masks parts of its /proc does not,
    nor does a security profile that forbids mounting."""
    tried = [*as_user(), *NAMESPACES, *OWN_PROC, "--", "true"]
    return subprocess.run(tried, capture_output=True, timeout=60).returncode == 0


def reaped(command):
    """``command`` below a reaper (reaper.py), which collects what is left of it."""
    return [sys.executable, "-I", HERE / "reaper.py", os.getpid(), *command]


def end(process):
    """End the sandbox of the reaper ``process``. The reaper kills it and collects what it leaves; one that does not end
    is killed, and the sandbox takes its death as its own."""
    process.terminate()
    try:
        process.wait(timeout=GRACE)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def prefixes():
    """Where the interpreter is, where the system directories do not hold it."""
    return [p for p in (sys.prefix, sys.base_prefix) if not p.startswith(SYSTEM)]


def argv(stage, directory, socket_path, command):
    """The command line that runs ``command`` confined to ``directory`` and the stage's inputs."""
    readable = [*SYSTEM, str(stage.tools), str(stage.inputs)]
    readable += prefixes()
    mounted = own_proc()
    readable += ["/proc"] if mounted else []
    namespaces = [*NAMESPACES, *(OWN_PROC if mounted else ())]
    # -I: nothing the agent wrote is on the launcher's path while it is not confined yet.
    started = [*as_user(), *namespaces, "--", sys.executable, "-I", stage.tools / "netns.py"]
    if os.getuid() == 0:
        # the session keyring is joined as root, before the change of user (netns.py)
        started = [sys.executable, "-I", HERE / "netns.py", "--new-keyring", len(started), *started]
    confined = [stage.tools / "landlock.py", socket_path, PORT, ":".join(readable), directory, *command]
    return [str(a) for a in reaped([*started, *confined])]


def run(stage, directory, socket_path, command, env, stdin_text, stdout_path, seconds):
    """Run ``command`` in the sandbox to its end; its output goes to ``stdout_path``, outside what it may write.

    Returns its exit code, 124 when the time ran out.
    """
    with open(stdout_path, "w") as out:
        process = subprocess.Popen(
            argv(stage, directory, socket_path, command),
            cwd=directory,
            env=env,
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        stage.tell("+", process.pid)
        try:
            process.communicate(stdin_text, timeout=seconds)
        except subprocess.TimeoutExpired:
            end(process)
            return 124
        finally:
            if process.poll() is not None:  # one still running is the watcher's to end
                stage.tell("-", process.pid)
    return process.returncode


def git_places(checkout):
    """The directories git reads for ``checkout`` wherever they lie: its own, the one it shares and those it borrows
    objects from; none where it is no checkout. For a checkout the runner gives, not for anything a sample holds."""
    command = ["git", "-C", str(checkout), "rev-parse", "--absolute-git-dir", "--git-common-dir"]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if done.returncode or len(said := done.stdout.splitlines()) != 2:
        return []
    own, common = said
    places = [Path(own), (Path(checkout) / common).resolve()]
    stores = [places[-1] / "objects"]  # one that borrows may borrow of one that does
    while stores:
        store = stores.pop(0)
        if (listed := store / "info/alternates").is_file():
            for line in listed.read_text().splitlines():
                if line and line[0] != "#" and (borrowed := (store / line).resolve()) not in places:
                    places.append(borrowed)
                    stores.append(borrowed)
    return [str(place) for place in places]


@contextlib.contextmanager
def scratch():
    """A directory for one program of the job's: home/ for its HOME and temporary files, made/ for what it writes. Its
    git reads the checkouts that the job's own git would, though another user owns them."""
    parent = os.environ.get("DISCOVER_STAGE_PARENT") or tempfile.gettempdir()
    root = Path(tempfile.mkdtemp(prefix="aklr-job-", dir=parent))
    try:
        for made in ("home", "home/tmp", "made"):
            (root / made).mkdir()
        listed = ["git", "config", "--get-all", "safe.directory"]
        for held in subprocess.run(
            listed, capture_output=True, text=True, timeout=60, cwd="/"
        ).stdout.splitlines():
            keep = ["git", "config", "--file", str(root / "home/.gitconfig"), "--add", "safe.directory", held]
            subprocess.run(keep, check=True, timeout=60)
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def job_environment(place, extra=()):
    """The whole environment of one of the job's programs: nothing of the job's but how many threads it may take."""
    home = place / "home"
    return {
        "PATH": f"{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home),
        "TMPDIR": str(home / "tmp"),
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        **NO_CARD,
        "GIT_NO_LAZY_FETCH": "1",
        **{name: os.environ[name] for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS") if name in os.environ},
        **dict(extra),
    }


def job_argv(place, reads, command):
    """The command line of one of the job's programs: it reads ``reads`` and writes below ``place``."""
    mounted = own_proc()
    readable = [*SYSTEM, *prefixes(), *(str(path) for path in reads), *(["/proc"] if mounted else [])]
    if unnamed := [path for path in readable if ":" in path]:
        raise ValueError(f"a path with a colon cannot be given to the sandbox: {unnamed[0]}")
    namespaces = [*NAMESPACES, *(OWN_PROC if mounted else ())]
    if os.getuid() == 0:  # the same namespaces, with nobody mapped beside root (userns.py)
        namespaces = [sys.executable, "-I", HERE / "userns.py", *(n for n in namespaces if n not in MAPPING)]
    launcher = [sys.executable, "-I", HERE / "netns.py", LANDLOCK, "", PORT]
    confined = [":".join(readable), place, *command]
    return [
        str(a) for a in reaped(["setpriv", "--pdeathsig", "KILL", *namespaces, "--", *launcher, *confined])
    ]


def publish(made, target):
    """Copy what a program made at ``made`` to ``target``: files and directories alone, no link followed at either end,
    and no more of them than a program of the job's hands back. ValueError for anything else."""
    files, size = 0, 0

    def copy(source, destination):
        nonlocal files, size
        held = os.lstat(source)
        if os.path.islink(destination):
            raise ValueError(f"{destination.name} is a link where the copy would go")
        if stat.S_ISDIR(held.st_mode):
            destination.mkdir(exist_ok=True)
            for name in sorted(os.listdir(source)):
                copy(source / name, destination / name)
        elif stat.S_ISREG(held.st_mode):
            files, size = files + 1, size + held.st_size
            if files > MADE_FILES or size > MADE_BYTES:
                raise ValueError(f"more than {MADE_FILES} files or {MADE_BYTES} bytes were made")
            shutil.copyfile(source, destination)
        else:
            raise ValueError(f"{source.name} is no file and no directory")

    copy(Path(made), Path(target))


def bring(made, target, names):
    """publish, for the files ``names`` directly below ``made``. ValueError where ``made`` is no directory any more, or
    what has one of the names is no file."""
    if not stat.S_ISDIR(os.lstat(made).st_mode):
        raise ValueError("the program replaced the directory it was to write in")
    for name in names:
        if os.path.lexists(made / name):
            if not stat.S_ISREG(os.lstat(made / name).st_mode):
                raise ValueError(f"the program left something else than a file as {name}")
            publish(made / name, target / name)


def apart(command, reads, target, seconds, env=(), only=()):
    """Run one of the job's programs apart, to its end. ``command(made)`` is its command line with its output at
    ``made``; what it left there is copied to ``target``, whatever its exit code. ``target`` is absent or an empty
    directory, or ValueError before anything runs: what a program makes is written once, and ``made`` is new each time,
    so the program's own check of that sees nothing. ``reads``: the directories and files it may read. Returns as
    ``subprocess.run`` does with its text captured; where the program names ``made``, which is gone by then, the text
    names ``target``. Past ``seconds``, the TimeoutExpired raised carries what had been said.

    ``seconds`` may be a function, which is then asked once ``command`` has put there what it puts.

    ``only``: the names of the files to bring back out of ``made``, where ``command`` put other things into it for the
    program to read; ``target`` may then hold other things too, and a file the program did not leave is not brought."""
    target = Path(target)
    there = os.path.lexists(target)
    if not only and there and (target.is_symlink() or not target.is_dir() or any(target.iterdir())):
        raise ValueError(f"{target.name} is there already: what a program makes is written once")
    with scratch() as place:
        made = place / "made" / target.name
        arguments = command(made)
        process = subprocess.Popen(
            job_argv(place, reads, arguments),
            cwd=place / "made",
            env=job_environment(place, env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        try:
            said, complained = process.communicate(timeout=seconds() if callable(seconds) else seconds)
        except BaseException as error:
            end(process)
            rest = process.communicate()
            if isinstance(error, subprocess.TimeoutExpired):
                error.output, error.stderr = rest
            raise
        # The program may write anywhere below ``place``: with a link where made/ was, publish would copy what it leads
        # to, which the program itself could not read. All its processes have ended: nothing changes it from here on.
        try:
            held = os.lstat(place / "made").st_mode
        except OSError:
            held = 0
        if not stat.S_ISDIR(held):
            raise ValueError("the program replaced the directory it was to write in")
        if only:
            bring(made, target, only)
        elif os.path.lexists(made):
            publish(made, target)
    said, complained = (text.replace(str(made), str(target)) for text in (said, complained))
    return subprocess.CompletedProcess(arguments, process.returncode, said, complained)

"""What one of the job's own programs can reach when it runs apart (sandbox.apart), with the real namespaces and
Landlock of the machine that runs the tests, and what the job takes of what it made."""

import ctypes
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover import job, netns, repository, run, sandbox

# says what it could do; argv: the output directory, then what it is asked to try
PROBE = """
import json, os, socket, subprocess, sys
from pathlib import Path

out, asked = Path(sys.argv[1]), json.loads(sys.argv[2])


def tried(what):
    try:
        return what()
    except OSError as error:
        return f"refused: {type(error).__name__}"


out.mkdir(exist_ok=True)
said = {"read": {path: tried(lambda: Path(path).read_text()) for path in asked.get("read", [])}}
said["wrote"] = {path: tried(lambda: Path(path).write_text("written")) for path in asked.get("write", [])}
if port := asked.get("port"):
    said["connected"] = tried(lambda: socket.create_connection(("127.0.0.1", port), 5).close() or "yes")
    said["unix"] = tried(lambda: socket.socket(socket.AF_UNIX).close() or "yes")
said["environment"] = {name: os.environ.get(name) for name in asked.get("environment", [])}
said["processes"] = sum(name.isdigit() for name in tried(lambda: os.listdir("/proc")) if name.isdigit())
if checkout := asked.get("git"):
    done = subprocess.run(["git", "-C", checkout, "show", "HEAD:held"], capture_output=True, text=True)
    said["git"] = done.stdout or done.stderr
(out / "deeper").mkdir(exist_ok=True)
(out / "deeper/said.json").write_text(json.dumps(said))
print("to stdout")
print("to stderr", file=sys.stderr)
sys.exit(asked.get("exit", 0))
"""


@pytest.fixture(scope="module", autouse=True)
def needs_a_sandbox():
    with tempfile.TemporaryDirectory() as directory:
        done = sandbox.apart(lambda made: ["true"], [], Path(directory) / "none", 60)
    if done.returncode:
        pytest.skip(f"no sandbox on this machine: {done.stderr[-300:]}")


@pytest.fixture
def places():
    """``given`` holds what a program is given and ``kept`` what it is not; both may be written by the job."""
    with tempfile.TemporaryDirectory(dir="/var/tmp") as directory:
        root = Path(directory)
        given, kept, programs = root / "given", root / "kept", root / "programs"
        for made in (given, kept, programs):
            made.mkdir()
        (given / "sample").write_text("a sample")
        (root / "one-file").write_text("one file")
        (kept / "answer").write_text("sealed")
        (programs / "probe.py").write_text(PROBE)
        yield SimpleNamespace(root=root, given=given, kept=kept, programs=programs, out=root / "out")


def probe(places, asked, reads=(), **more):
    command = [sys.executable, "-B", str(places.programs / "probe.py")]
    reads = [places.programs, places.given, *reads]
    done = sandbox.apart(lambda made: [*command, str(made), json.dumps(asked)], reads, places.out, 60, **more)
    return done, json.loads((places.out / "deeper/said.json").read_text())


def test_what_it_prints_names_the_place_its_output_ends_up_in(places):
    code = "import sys; print('made', sys.argv[1]); print('see', sys.argv[1] + '/a.json', file=sys.stderr)"
    done = sandbox.apart(lambda made: [sys.executable, "-B", "-c", code, str(made)], [], places.out, 60)
    assert done.returncode == 0, done.stderr
    assert (done.stdout, done.stderr) == (f"made {places.out}\n", f"see {places.out}/a.json\n")


def test_it_reads_what_it_is_given_and_nothing_else_and_writes_nothing_outside_its_own(places):
    one, sealed = str(places.root / "one-file"), str(places.kept / "answer")
    asked = {"read": [str(places.given / "sample"), one, sealed]}
    asked["write"] = [str(places.given / "sample"), sealed, str(places.kept / "new")]
    done, said = probe(places, asked, reads=[one])
    assert done.returncode == 0, done.stderr
    assert said["read"][str(places.given / "sample")] == "a sample" and said["read"][one] == "one file"
    assert said["read"][sealed].startswith("refused")
    assert all(str(made).startswith("refused") for made in said["wrote"].values()), said["wrote"]
    assert (places.kept / "answer").read_text() == "sealed" and not (places.kept / "new").exists()
    assert (places.given / "sample").read_text() == "a sample"
    assert done.stdout == "to stdout\n" and done.stderr == "to stderr\n"


def test_it_reaches_no_network_and_nothing_of_the_job_environment(places, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "GITHUB_TOKEN", "MODEL_BASE_URL", "PYTHONPATH"):
        monkeypatch.setenv(name, "the-job's")
    with socket.create_server(("127.0.0.1", 0)) as server:
        asked = {"port": server.getsockname()[1], "environment": ["ANTHROPIC_API_KEY", "GITHUB_TOKEN"]}
        asked["environment"] += ["MODEL_BASE_URL", "PYTHONPATH", "PYTHONHASHSEED"]
        _, said = probe(places, asked, env={"PYTHONHASHSEED": "0"})
    assert said["connected"].startswith("refused") and said["unix"].startswith("refused"), said
    assert said["environment"].pop("PYTHONHASHSEED") == "0"
    assert set(said["environment"].values()) == {None}, said["environment"]
    assert said["processes"] < 10


# says of each path whether it can be read or listed, and who the user is
ASKS = """
import os, pwd, sys
for path in sys.argv[1:]:
    try:
        os.listdir(path) if os.path.isdir(path) else open(path, "rb").close()
        print(path, "read")
    except OSError as error:
        print(path, type(error).__name__)
print("user", pwd.getpwuid(os.getuid()).pw_name)
"""


def test_of_the_machines_settings_it_reads_what_it_needs_and_nothing_else(places):
    kept = [p for p in ("/etc", "/etc/shadow", "/etc/ssh", "/etc/hostname", "/sys") if os.path.exists(p)]
    needed = [
        p for p in ("/etc/passwd", "/etc/group", "/etc/ld.so.cache", "/etc/localtime") if os.path.exists(p)
    ]
    command = [sys.executable, "-B", "-c", ASKS, *kept, *needed]
    done = sandbox.apart(lambda made: command, [], places.out, 60)
    assert done.returncode == 0, done.stderr
    said = dict(line.split(" ", 1) for line in done.stdout.splitlines())
    assert {said[path] for path in kept} == {"PermissionError"}, said
    assert {said[path] for path in needed} == {"read"} and said["user"], said


def test_it_resolves_localhost_and_reads_no_secret_of_the_machines(places):
    kept = [p for p in ("/etc", "/etc/shadow", "/etc/ssh") if os.path.exists(p)]
    resolves = 'import socket\nprint("localhost", socket.gethostbyname("localhost"))\n'
    command = [sys.executable, "-B", "-c", ASKS + resolves, *kept]
    done = sandbox.apart(lambda made: command, [], places.out, 60)
    assert done.returncode == 0, done.stderr
    said = dict(line.split(" ", 1) for line in done.stdout.splitlines())
    assert said["localhost"] == "127.0.0.1", said
    assert {said[path] for path in kept} == {"PermissionError"}, said


def test_its_exit_code_comes_back_with_what_it_had_made(places):
    done, said = probe(places, {"exit": 3})
    assert done.returncode == 3 and said["read"] == {}


def test_git_reads_a_checkout_whose_objects_lie_elsewhere(places):
    main, other = places.root / "main", places.given / "checkout"
    quiet = {"capture_output": True, "check": True}
    subprocess.run(["git", "init", "-q", str(main)], **quiet)
    (main / "held").write_text("held by git\n")
    subprocess.run(["git", "-C", str(main), "add", "held"], **quiet)
    name = ["-c", "user.name=a", "-c", "user.email=a@example.com"]
    subprocess.run(["git", "-C", str(main), *name, "commit", "-qm", "one"], **quiet)
    subprocess.run(["git", "-C", str(main), "worktree", "add", "-q", "--detach", str(other)], **quiet)
    _, said = probe(places, {"git": str(other)})
    assert said["git"] != "held by git\n"  # its git directory is not among what it was given
    shutil.rmtree(places.out)
    _, said = probe(places, {"git": str(other)}, reads=sandbox.git_places(other))
    assert said["git"] == "held by git\n"


def test_git_reads_a_checkout_that_borrows_of_one_that_borrows(places):
    first, second, third = places.root / "first", places.root / "second", places.given / "checkout"
    quiet = {"capture_output": True, "check": True}
    subprocess.run(["git", "init", "-q", str(first)], **quiet)
    (first / "held").write_text("held by git\n")
    subprocess.run(["git", "-C", str(first), "add", "held"], **quiet)
    name = ["-c", "user.name=a", "-c", "user.email=a@example.com"]
    subprocess.run(["git", "-C", str(first), *name, "commit", "-qm", "one"], **quiet)
    for source, clone in ((first, second), (second, third)):
        subprocess.run(["git", "clone", "-q", "--shared", str(source), str(clone)], **quiet)
    _, said = probe(places, {"git": str(third)}, reads=sandbox.git_places(third))
    assert said["git"] == "held by git\n"


def test_the_evidence_program_is_given_the_step_parser_it_loads():
    loader = job.PACK.parent / "trace_count.py"
    if not loader.is_file():
        pytest.skip("the evidence program is not in this checkout")
    spec = importlib.util.spec_from_file_location("held_trace_count", loader)
    held = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(held)
    loaded = held.step_parser()
    assert loaded.is_file() and loaded.is_relative_to(repository.op_census()), loaded


def test_what_is_there_already_is_not_written_over(places):
    places.out.mkdir()
    held = places.out / "held"
    held.write_text("of an earlier program")
    for target in (places.out, held):
        with pytest.raises(ValueError, match="written once"):
            sandbox.apart(lambda made: ["true"], [], target, 60)
    assert [p.name for p in places.out.iterdir()] == ["held"] and held.read_text() == "of an earlier program"
    held.unlink()  # an empty directory is one to write
    body = 'mkdir "$0" && echo new > "$0/said"'
    done = sandbox.apart(lambda made: ["sh", "-c", body, str(made)], [], places.out, 60)
    assert done.returncode == 0 and (places.out / "said").read_text() == "new\n", done.stderr


def left_by(places, body):
    """What ``apart`` takes of an output directory that a program filled as ``body`` says."""
    head = "import os, sys\nfrom pathlib import Path\nout = Path(sys.argv[1])\nout.mkdir()\n"
    (places.programs / "leave.py").write_text(head + body)
    command = [sys.executable, "-B", str(places.programs / "leave.py")]
    reads = [places.programs]
    return sandbox.apart(lambda made: [*command, str(made)], reads, places.out, 60)


@pytest.mark.parametrize(
    "body",
    [
        "os.symlink({sealed!r}, out / 'found')\n",
        "os.symlink({kept!r}, out / 'found')\n",
        "os.mkfifo(out / 'found')\n",
    ],
    ids=["a link to a file", "a link to a directory", "a pipe"],
)
def test_nothing_but_files_and_directories_is_taken(places, body):
    with pytest.raises(ValueError, match="found is no file and no directory"):
        left_by(places, body.format(sealed=str(places.kept / "answer"), kept=str(places.kept)))
    assert not (places.out / "found").exists()


def test_no_more_than_a_program_hands_back_is_taken(places, monkeypatch):
    monkeypatch.setattr(sandbox, "MADE_FILES", 2)
    with pytest.raises(ValueError, match="more than 2 files"):
        left_by(places, "for n in range(3):\n    (out / str(n)).write_text('x')\n")


def test_a_program_that_takes_too_long_is_stopped(places):
    (places.programs / "sleep.py").write_text("import time\ntime.sleep(60)\n")
    command = [sys.executable, "-B", str(places.programs / "sleep.py")]
    threads = threading.active_count()
    with pytest.raises(subprocess.TimeoutExpired):
        sandbox.apart(lambda made: command, [places.programs], places.out, 2)
    assert threading.active_count() == threads and not places.out.exists()


def commands_holding(marker):
    """{process id: its command line} of the processes, in whatever namespace, whose command line holds ``marker``."""
    found = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            words = (entry / "cmdline").read_bytes().split(b"\0")
            state = (entry / "stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            continue
        if state != "Z" and any(marker.encode() in word for word in words):
            found[int(entry.name)] = [word.decode(errors="replace") for word in words if word]
    return found


def until(holds, what):
    end = time.monotonic() + 30
    while not (held := holds()):
        assert time.monotonic() < end, what
        time.sleep(0.02)
    return held


def a_packer_with_a_side_program(places):
    """A program that starts another, which starts a third in a session of its own; all of them stay. Returns the
    command of the first and a call that gives its process id once all three run."""
    packer, side, third = (places.programs / name for name in ("packer.py", "side.py", "third.py"))
    third.write_text("import time\ntime.sleep(120)\n")
    for path, then, more in ((side, third, ", start_new_session=True"), (packer, side, "")):
        start = f"subprocess.Popen([sys.executable, '-B', {str(then)!r}]{more})"
        path.write_text(f"import subprocess, sys, time\n{start}\ntime.sleep(120)\n")
    command = [sys.executable, "-B", str(packer)]

    def first():
        running = commands_holding(str(places.programs))
        alone = {
            words[2]: at
            for at, words in running.items()
            if len(words) == 3 and words[:2] == [sys.executable, "-B"]
        }
        return alone.get(str(packer)) if len(alone) == 3 else None

    return command, first


@pytest.mark.parametrize("killed", ["the packer alone", "the packer's whole group"])
def test_no_process_of_a_killed_packer_stays(places, killed):
    command, first = a_packer_with_a_side_program(places)
    ran = {}

    def run_it():
        ran["done"] = sandbox.apart(lambda made: command, [places.programs], places.out, 60)

    job = threading.Thread(target=run_it)
    job.start()
    packer = until(first, "the three programs did not all start")
    if killed == "the packer alone":
        os.kill(packer, signal.SIGKILL)
    else:
        group = os.getpgid(packer)
        assert group != os.getpgrp()  # never the group of the tests
        os.killpg(group, signal.SIGKILL)
    job.join(30)
    assert not job.is_alive() and ran["done"].returncode != 0
    until(lambda: not commands_holding(str(places.programs)), commands_holding(str(places.programs)))


def test_no_process_of_a_killed_job_stays(places):
    command, first = a_packer_with_a_side_program(places)
    code = (
        f"import sys; sys.path.insert(0, {str(SCRIPTS)!r}); from discover import sandbox; "
        f"sandbox.apart(lambda made: {command!r}, [{str(places.programs)!r}], {str(places.out)!r}, 60)"
    )
    env = os.environ | {
        "DISCOVER_STAGE_PARENT": str(places.root)
    }  # what the job cannot clear goes with the test's
    job = subprocess.Popen([sys.executable, "-B", "-c", code], env=env, start_new_session=True)
    try:
        until(first, "the three programs did not all start")
    finally:
        job.kill()
        job.wait()
    until(lambda: not commands_holding(str(places.programs)), commands_holding(str(places.programs)))


def test_a_new_session_keyring_leaves_the_starters_behind():
    libc = ctypes.CDLL(None, use_errno=True)

    def call(*given):
        return libc.syscall(*(ctypes.c_long(a) if isinstance(a, int) else a for a in given))

    add, control, unlink, search, session = 248, 250, 9, 10, -3
    theirs = call(add, b"user", b"aklr-test-starters", b"canary", 6, session)
    if theirs < 0:
        pytest.skip(f"this process can put no key in a keyring: {os.strerror(ctypes.get_errno())}")
    try:
        asked = (
            "import ctypes, sys\n"
            f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
            "from discover import netns\n"
            "libc = ctypes.CDLL(None, use_errno=True)\n"
            "def held():\n"
            "    args = (ctypes.c_long(10), ctypes.c_long(-3), b'user', b'aklr-test-starters', ctypes.c_long(0))\n"
            "    return libc.syscall(ctypes.c_long(250), *args) > 0\n"
            "before = held()\n"
            "netns.leave_keyrings(libc)\n"
            "print(before, held())\n"
        )
        done = subprocess.run([sys.executable, "-I", "-c", asked], capture_output=True, text=True, timeout=60)
        assert done.stdout == "True False\n", done.stderr
        assert call(control, search, session, b"user", b"aklr-test-starters", 0) == theirs
    finally:
        call(control, unlink, theirs, session)


def test_a_proc_of_its_own_lists_no_key(places):
    if not sandbox.own_proc():
        pytest.skip("this machine does not let a sandbox mount a /proc of its own")
    _, said = probe(places, {"read": ["/proc/keys", "/proc/key-users"]})
    assert said["read"] == {"/proc/keys": "", "/proc/key-users": ""}, said
    assert netns.KEY_LISTS == ("/proc/keys", "/proc/key-users")


# stands in for evidence/pack.py: capture, three checkouts, the output directory, then options
PACKER = """
import json, os, sys
from pathlib import Path

capture, out = Path(sys.argv[1]), Path(sys.argv[5])
out.mkdir()
try:
    seen = Path({sealed!r}).read_text()
except OSError:
    seen = "refused"
said = {{"seen": seen, "seed": os.environ.get("PYTHONHASHSEED"), "sample": (capture / "sample").read_text()}}
said["options"] = sys.argv[6:]
(out / "check.json").write_text(json.dumps(said))
sys.exit({code})
"""


@pytest.mark.parametrize("code", [0, 3])
def test_the_packer_runs_apart(places, monkeypatch, code):
    packer = places.programs / "pack.py"
    packer.write_text(PACKER.format(sealed=str(places.kept / "answer"), code=code))
    monkeypatch.setattr(job, "PACK", packer)
    monkeypatch.setattr(job, "CAMPAIGN", places.programs)
    entry = {"capture": str(places.given), "tree": {"path": str(places.given)}, "kind": "regression"}
    entry |= {"sglang": {"path": str(places.given)}, "aiter": {"path": str(places.given)}}
    if code:
        with pytest.raises(job.Failed, match="completeness gate"):
            job.pack_sample(entry, places.out)
    else:
        job.pack_sample(entry, places.out)
    said = json.loads((places.out / "check.json").read_text())
    assert said["seen"] == "refused" and said["seed"] == "0" and said["sample"] == "a sample"
    assert said["options"] == ["--campaign", str(places.programs), "--regression"]


@pytest.mark.parametrize("kind", ["a file", "a link"])
def test_the_packer_is_given_the_step_times_beside_the_capture_and_no_link(places, monkeypatch, kind):
    packer = places.programs / "pack.py"
    packer.write_text(
        "import sys\nfrom pathlib import Path\nout = Path(sys.argv[5])\nout.mkdir()\n"
        "try:\n    said = (Path(sys.argv[1]).parent / 'step_time.json').read_text()\n"
        "except OSError:\n    said = 'refused'\n(out / 'check.json').write_text(said)\n"
    )
    monkeypatch.setattr(job, "PACK", packer)
    monkeypatch.setattr(job, "CAMPAIGN", places.programs)
    (places.given / "capture").mkdir()
    if kind == "a file":
        (places.given / "step_time.json").write_text("the step times")
    else:
        (places.given / "step_time.json").symlink_to(places.kept / "answer")
    where = {"path": str(places.programs)}
    entry = {"capture": str(places.given / "capture"), "tree": where, "sglang": where, "aiter": where}
    job.pack_sample(entry, places.out)
    assert (places.out / "check.json").read_text() == ("the step times" if kind == "a file" else "refused")


@pytest.mark.parametrize("left", ["a link to what it cannot read", "nothing"])
def test_a_program_that_replaces_the_directory_it_writes_in_hands_nothing_back(places, left):
    """It may write anywhere below that directory's parent: with a link there, the job would copy out what the program
    itself could not read."""
    (places.kept / places.out.name).write_text("sealed")
    code = "import os, sys\nfolder = os.path.dirname(sys.argv[1])\nos.chdir('/')\nos.rmdir(folder)\n"
    code += "os.symlink(sys.argv[2], folder)\n" if left != "nothing" else ""
    program = [sys.executable, "-B", "-c", code]
    with pytest.raises(ValueError, match="directory it was to write in"):
        sandbox.apart(lambda made: [*program, str(made), str(places.kept)], [], places.out, 60)
    assert not places.out.exists()
    assert (places.kept / places.out.name).read_text() == "sealed"


def test_a_sample_that_says_it_borrows_git_objects_gets_no_other_file_read(places, monkeypatch):
    """A directory in a sample made to look like a checkout that borrows another directory's objects: git is not asked
    about what a sample holds, so what it names is not added to what the packer reads."""
    capture = places.given / "capture"
    sources = capture / "sources/aiter"
    for made in (sources / ".git/refs", sources / ".git/objects/info"):
        made.mkdir(parents=True)
    (sources / ".git/HEAD").write_text("ref: refs/heads/main\n")
    (sources / ".git/objects/info/alternates").write_text(f"{places.kept}\n")
    assert str(places.kept) in sandbox.git_places(sources)  # what asking git about it would hand out
    packer = places.programs / "pack.py"
    packer.write_text(
        "import sys\nfrom pathlib import Path\nout = Path(sys.argv[5])\nout.mkdir()\n"
        f"try:\n    said = Path({str(places.kept / 'answer')!r}).read_text()\n"
        "except OSError:\n    said = 'refused'\n(out / 'check.json').write_text(said)\n"
    )
    monkeypatch.setattr(job, "PACK", packer)
    monkeypatch.setattr(job, "CAMPAIGN", places.programs)
    asked, git_places = [], sandbox.git_places
    monkeypatch.setattr(sandbox, "git_places", lambda path: asked.append(str(path)) or git_places(path))
    where = {"path": str(places.programs)}
    entry = {"capture": str(capture), "tree": where, "sglang": where, "aiter": {"path": str(sources)}}
    job.pack_sample(entry, places.out)
    assert (places.out / "check.json").read_text() == "refused"
    assert asked == [str(places.programs), str(places.programs)]


def test_a_checker_of_a_run_is_given_no_other_file(places):
    """``run.merge`` as a run calls it, with a checker that goes looking: it finds the answers and not the rest."""
    stage = SimpleNamespace(inputs=places.given / "in", stack_aiter=[], sampled_aiter=[])
    (stage.inputs / "check").mkdir(parents=True)
    (stage.inputs / "check/merge.py").write_text(
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "out.mkdir()\n"
        "def seen(path):\n"
        "    try:\n"
        "        return pathlib.Path(path).read_text()\n"
        "    except OSError:\n"
        "        return 'refused'\n"
        f"print(seen(sys.argv[-1]), seen({str(places.kept / 'answer')!r}))\n"
    )
    answers = places.root / "run/answers/g1"
    answers.mkdir(parents=True)
    (answers / run.ANSWERS).write_text("an answer")
    code, said = run.merge(stage, places.root / "run", ["g1"])
    assert code == 0 and said == "an answer refused\n", said

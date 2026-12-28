"""The card stage's program on the card machine (flow/stages/card.py; the runner's programs.card names it).

    python3 -I -B machine.py JOB OUT --tree AKLR [--programs FILE]

JOB is job.json of the stage's job directory: {"candidates": {name: {"patch", "record"?, "chain"}}, "goal", "workload",
"concurrency", "sample": {"manifest", "registered"?}}, its paths below that directory. "registered" is the runner's
file of models e2e.yaml does not have, where the workload is one of those. The weights are those of HF_HUB_CACHE. OUT
gets what flow/stages/card.py lists.

The order, each step only after the one before:

1. isolation_check.json. The environment and the disk of the machine hold no credential, the weights are read-only, and
   a process shut in (shut.py) reaches neither the network nor the cluster, reads nothing outside and lists nothing of
   a shared disk. One that does not hold: the file says so and no server is started. That the machine is one-time, is
   deleted afterwards and is seen gone, and how much is fetched back, is for the runner to hold: it owns the machine.
2. The install of the unchanged checkout and the fetch of the load client, the last things that reach out.
3. For each candidate, shut in: the card check of its patch (plan.py, job.py; the verdicts are made again out here) and,
   where a kernel served and no error was above the engine's, the workload without and with it (`workload measure`),
   with the cards' memory watched from outside.
4. combined.json, where two or more candidates gained on their own.

What runs shut in writes below its own directory, the client of a measurement among it: what comes from there is the
word of a machine that ran the patch, and the runner reads it as that.

--programs: {"install", "fetch", "resolve", "shut", "job", "judge", "measure", "watch": [words]} in place of the tree's
own, and {"homes": [...], "shared": "..."} for where the disk is looked at, for a rehearsal. Every record then says
"stand_in": true, and a real run takes none of them."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from discover.card import memory, shut  # noqa: E402
from discover.flow.stages.compare import judge as gain_of  # noqa: E402

SYSTEM = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/opt",
    "/etc",
    "/sys",
    "/proc",
    "/sgl-workspace",
    "/dev/dri",
)
CREDENTIAL_FILES = (
    ".ssh",
    ".netrc",
    ".git-credentials",
    ".config/gh",
    ".cache/huggingface/token",
    ".aws",
    ".config/gcloud",
    ".kube/config",
)
TOKEN = "/var/run/secrets/kubernetes.io/serviceaccount/token"
# the seconds a step may take; the runner's deadline for the whole job ends it sooner
INSTALL_S, FETCH_S, CARD_S, MEASURE_S, SHORT_S = 1800, 900, 3600, 7200, 300
SERVED, UNCHECKED = "wired_served", "wired_numbers_unchecked"
RECORDS_BYTES = 4 * 1024 * 1024
RESOLVE = """
import json, sys
from workload import definition
said = definition.resolve(sys.argv[1], [int(sys.argv[2])], *sys.argv[3:])
print("RESOLVED " + json.dumps(said, default=str))
"""
FETCH = """
import sys
from pathlib import Path
from utils.inferencex import fetch
fetch(sys.argv[1], sys.argv[2], Path(sys.argv[3]) / "inferencex", ("/inferencex-e2e/infx/",), "inferencex-e2e/infx")
"""
# run shut in: each line of what it found is a check of isolation_check.json
LOOK = r"""
import errno, json, os, socket, sys
weights, canary, shared, api = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])

def refused(act):
    try:
        act()
    except PermissionError:
        return True, "refused"
    except FileNotFoundError:
        return True, "not there"
    except OSError as error:
        return error.errno == errno.EROFS, f"errno {error.errno}"
    return False, "it was done"

def unreached(address):
    try:
        socket.create_connection(address, timeout=4).close()
    except OSError as error:
        return error.errno is not None, f"errno {error.errno}"
    return False, f"a connection to {address[0]}:{address[1]} was made"

def created():
    path = os.path.join(weights, ".card-isolation-check")
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    os.unlink(path)

def listed():
    try:
        entries = os.listdir(shared)
    except PermissionError:
        return True, "refused"
    except FileNotFoundError:
        return True, "not there"
    return not entries, f"{len(entries)} entries"

said = {"egress": [unreached(("1.1.1.1", 443))] + ([unreached(tuple(api))] if api else []),
        "metadata_and_token": [unreached(("169.254.169.254", 80)),
                               refused(lambda: open(sys.argv[5], "rb").read(1))],
        "outside_hidden": [refused(lambda: open(canary, "rb").read(1)),
                           refused(lambda: open(canary, "wb").write(b"x"))] + ([listed()] if shared else []),
        "weights_read_only": [refused(created)]}
print("LOOK " + json.dumps({name: [all(ok for ok, _ in found), [why for _, why in found]]
                            for name, found in said.items()}))
"""


class Broke(Exception):
    """A step of the machine that did not come to its end."""


def write(path, said):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(said, indent=1) + "\n")
    part.replace(path)


def read(path):
    """A record a shut-in process may have written, or None: a plain file of a sane size that holds an object."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > RECORDS_BYTES:
            return None
        said = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError):
        return None
    return said if isinstance(said, dict) else None


class Machine:
    def __init__(self, job_file, tree, out, programs):
        self.job = json.loads(job_file.read_text())
        self.at, self.out = job_file.parent, out
        self.programs, self.stand_in = programs, programs is not None
        self.base = Path(tempfile.mkdtemp(prefix="card-job-"))
        # read by what is shut in, written by none of it
        self.trusted, self.work = self.base / "trusted", self.base / "work"
        for directory in (self.trusted, self.work / "tmp", self.work / "home", self.work / "cache", out):
            directory.mkdir(parents=True, exist_ok=True)
        # what runs shut in is read from this machine's own disk: the checkout, these scripts and, of the job directory,
        # the one file a measurement reads. A shared disk that nothing needed is on can then be covered
        self.tree, self.scripts = self.trusted / "tree", self.trusted / "scripts"
        unkept = shutil.ignore_patterns("__pycache__")
        shutil.copytree(tree, self.tree, symlinks=True, ignore=unkept)
        shutil.copytree(HERE.parent.parent, self.scripts, symlinks=True, ignore=unkept)
        self.card = self.scripts / "discover/card"
        self.registered = None
        if registered := (self.job.get("sample") or {}).get("registered"):
            self.registered = self.trusted / "registered.json"
            shutil.copyfile(self.path(registered), self.registered)
        self.hub = Path(os.environ["HF_HUB_CACHE"]).resolve()
        # where credentials are looked for on the disk, and the shared disk; a rehearsal says its own
        said = programs or {}
        self.homes = [Path(h) for h in said.get("homes", [Path.home(), "/root"])]
        self.shared = said.get("shared", "/shared_nfs")
        self.env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}

    def path(self, name):
        return (self.at / name).resolve()

    def words(self, name, *default):
        return [str(w) for w in (self.programs or {}).get(name, default)]

    def run(self, step, argv, seconds, cwd=None, env=None):
        """``argv`` to its end, its output in OUT/logs/<step>.log; the log's text. Broke where it does not end well."""
        log = self.out / "logs" / f"{step}.log"
        log.parent.mkdir(exist_ok=True)
        print(f"== {step}", flush=True)
        began = time.monotonic()
        with open(log, "w") as held:
            process = subprocess.Popen(
                [str(w) for w in argv],
                cwd=cwd,
                env=env or self.env,
                stdout=held,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                code = 124
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)  # the group it was started in, and no other
                except ProcessLookupError:
                    pass
                process.wait()
        print(f"== {step}: exit {code} after {time.monotonic() - began:.0f} s", flush=True)
        said = log.read_text(errors="replace")
        if code:
            raise Broke(f"{step} ended {code}: {said[-600:]}")
        return said

    def of_benchmarks(self, step, script, *args, seconds=SHORT_S):
        env = self.env | {"PYTHONPATH": str(self.tree / "benchmarks")}
        return self.run(
            step, [sys.executable, "-B", "-c", script, *args], seconds, self.tree / "benchmarks", env
        )

    def resolve(self):
        if self.programs and "resolve" in self.programs:
            said = self.run("resolve", self.words("resolve"), SHORT_S)
        else:
            more = [self.registered] if self.registered else []
            said = self.of_benchmarks(
                "resolve", RESOLVE, self.job["workload"], self.job["concurrency"], *more
            )
        return json.loads(next(l for l in said.splitlines() if l.startswith("RESOLVED "))[9:])

    def snapshot(self, weights):
        repo = self.hub / ("models--" + weights["repo"].replace("/", "--"))
        revision = weights.get("revision") or (repo / "refs/main").read_text().strip()
        found = repo / "snapshots" / revision
        if not found.is_dir():
            raise Broke(f"the weights are not cached: {weights['repo']}")
        return found

    # shut in

    def shut(self, argv, write):
        """``argv`` as it is started shut in, writing below ``write``."""
        if self.programs and "shut" in self.programs:
            return self.words("shut") + [str(w) for w in argv]
        readable = [*SYSTEM, str(self.hub), str(self.trusted), sys.prefix, sys.base_prefix]
        words = [sys.executable, "-I", "-B", self.scripts / "discover/userns.py"]
        words += [sys.executable, "-I", "-B", self.card / "shut.py"]
        words += ["--read", ":".join(readable), "--write", write, "--cover-network", "--"]
        return [str(w) for w in [*words, *argv]]

    def shut_env(self):
        work = self.work
        return self.env | {
            "TMPDIR": f"{work}/tmp",
            "HOME": f"{work}/home",
            "XDG_CACHE_HOME": f"{work}/cache",
            "HF_HUB_OFFLINE": "1",
        }

    # 1. isolation

    def isolation(self, weights):
        checks = {}

        def check(name, ok, evidence):
            checks[name] = {"ok": bool(ok), "evidence": evidence}

        named = sorted(k for k in os.environ if shut.CREDENTIAL.search(k))
        check("credentials_environment", not named, {"names": named})
        held = sorted(
            {str(home / name) for home in self.homes for name in CREDENTIAL_FILES if (home / name).exists()}
        )
        check("credentials_disk", not held, {"present": held})
        canary = self.base / "canary"
        canary.write_text("outside what is shut in\n")
        host, port = (
            os.environ.get("KUBERNETES_SERVICE_HOST"),
            os.environ.get("KUBERNETES_SERVICE_PORT", "443"),
        )
        shared = self.shared if os.path.isdir(self.shared) else ""
        look = [
            sys.executable,
            "-B",
            "-c",
            LOOK,
            weights,
            canary,
            shared,
            json.dumps([host, int(port)] if host else []),
            TOKEN,
        ]
        try:
            said = self.run("isolation", self.shut(look, self.work), SHORT_S, self.work, self.shut_env())
            found = json.loads(next(l for l in said.splitlines() if l.startswith("LOOK "))[5:])
        except (Broke, StopIteration, ValueError) as error:
            check("shut_in", False, str(error)[:600])
        else:
            check("shut_in", True, "a process was started shut in")
            for name, (ok, why) in found.items():
                check(name, ok, why)
        passed = all(one["ok"] for one in checks.values())
        write(
            self.out / "isolation_check.json", {"passed": passed, "checks": checks, "stand_in": self.stand_in}
        )
        return passed

    # 2. install

    def install(self, plan):
        cache = self.work / "cache/install"
        framework, source = plan["framework"]["id"], plan["recipe"].get("aiter", "image")
        script = self.words(
            "install", "bash", self.tree / "scripts/install_aklr.sh", cache, framework, source
        )
        self.run("install", script, INSTALL_S, self.tree, self.env | {"PYTHONUNBUFFERED": "1"})
        if (file := cache / "aklr.env").is_file():
            self.env |= dict(line.split("=", 1) for line in file.read_text().splitlines() if line)
        client = plan["client"]
        if self.programs and "fetch" in self.programs:
            self.run("fetch", self.words("fetch"), FETCH_S)
        else:
            self.of_benchmarks(
                "fetch", FETCH, client["repo"], client["sha"], self.work / "version", seconds=FETCH_S
            )
        # AITER builds modules into its own package unless told otherwise, and the package is read-only shut in
        if not self.env.get("AITER_JIT_DIR") and not self.stand_in:
            import importlib.util

            found = importlib.util.find_spec("aiter")
            packaged = Path(found.origin).parent / "jit" if found and found.origin else None
            built = self.work / "cache/aiter-jit"
            built.mkdir(parents=True, exist_ok=True)
            for module in packaged.glob("*.so") if packaged else []:
                shutil.copy2(module, built / module.name)
            self.env["AITER_JIT_DIR"] = str(built)

    # 3. one candidate

    def tree_with(self, name, patches):
        """A copy of the checkout with ``patches`` applied, which what is shut in reads and does not write."""
        made = self.trusted / name
        shutil.copytree(self.tree, made, symlinks=True)
        for patch in patches:
            self.run(
                f"apply-{name}", ["git", "-c", f"safe.directory={made}", "-C", made, "apply", patch], SHORT_S
            )
        return made

    def card_check(self, item, files, weights):
        """What judge.json says of the candidate's question."""
        plan = self.trusted / f"plan-{item}"
        patch = self.path(files["patch"])
        reviewed = self.trusted / f"reviewed-{item}.txt"
        reviewed.write_text(hashlib.sha256(patch.read_bytes()).hexdigest() + "\n")
        words = [
            sys.executable,
            "-I",
            "-B",
            self.card / "plan.py",
            "--tree",
            self.tree,
            "--reviewed",
            reviewed,
        ]
        words += [
            "--chain",
            self.path(files["chain"]),
            "--out",
            plan,
            "--concurrency",
            self.job["concurrency"],
        ]
        words += ["--review-record", self.path(files["record"])] if files.get("record") else []
        if manifest := (self.job.get("sample") or {}).get("manifest"):
            words += ["--capture-manifest", self.path(manifest)]
        try:
            print(self.run(f"plan-{item}", words, SHORT_S), flush=True)
        except Broke as broke:
            raise Broke(f"no card plan: {broke}") from None
        # the chain may hold other candidates: this one's question is the one of its patch, which the plan cards
        questions = (read(plan / "plan.json") or {}).get("questions") or {}
        digest = hashlib.sha256(patch.read_bytes()).hexdigest()
        carded = [n for n, q in questions.items() if q.get("patch") == digest and not q.get("refused")]
        if len(carded) != 1:
            raise Broke(f"the plan cards {len(carded)} questions of this patch")
        name, contract = carded[0], questions[carded[0]].get("contract")
        runs = self.work / f"card-{item}"
        job = self.words("job", sys.executable, "-B", self.card / "job.py")
        job += ["--plan", str(plan), "--tree", str(self.tree), "--weights", str(weights), "--out", str(runs)]
        job += ["--deadline", str(CARD_S - 300)]
        try:
            self.run(f"card-{item}", self.shut(job, self.work), CARD_S, self.work, self.shut_env())
        except Broke as broke:
            print(broke, flush=True)  # job.py ends 1 where a question did not pass: the verdicts say which
        # made again out here, from what the servers left, so that the verdict is not the word of a file they could write
        verdicts = runs / "judge.json"
        verdicts.unlink(missing_ok=True)
        judge = self.words("judge", sys.executable, "-I", "-B", self.card / "judge.py")
        self.run(f"judge-{item}", [*judge, "--plan", plan, "--runs", runs], SHORT_S)
        verdict = (read(verdicts) or {}).get(name)
        if not isinstance(verdict, dict):
            raise Broke(f"no verdict of {name}")
        return verdict | {"contract": contract}

    def measure(self, label, b_tree, plan):
        """The workload on the checkout (A) and on ``b_tree`` (B); (results.json, the memory record)."""
        out, versions = self.work / f"compare-{label}", {}
        for name, tree in (("A", self.tree), ("B", b_tree)):
            versions[name] = self.trusted / f"version-{label}-{name}.json"
            write(
                versions[name],
                {"checkout": str(tree), "new_kernels": [], "overrides": self.job.get("overrides", {})},
            )
        words = self.words("measure", sys.executable, "-B", "-m", "workload", "measure")
        words += ["--workload", self.job["workload"], "--concurrency", str(self.job["concurrency"])]
        words += ["--version", str(versions["A"]), "--version", str(versions["B"])]
        words += [
            "--repeats",
            str(self.job["goal"]["repeats"]),
            "--out",
            str(out),
            "--work",
            str(self.work / "version"),
        ]
        words += ["--registered", str(self.registered)] if self.registered else []
        samples = self.base / f"memory-{label}.jsonl"
        watch = self.words("watch", sys.executable, "-I", "-B", HERE / "memory.py", "watch")
        watcher = subprocess.Popen(
            [*watch, "--tree", str(self.tree), "--out", str(samples)], env=self.env, start_new_session=True
        )
        env = self.shut_env() | {"PYTHONPATH": str(self.tree / "benchmarks")}
        try:
            self.run(
                f"measure-{label}", self.shut(words, self.work), MEASURE_S, self.tree / "benchmarks", env
            )
        except Broke as broke:
            print(broke, flush=True)  # results.json says what came of it
        finally:
            os.killpg(watcher.pid, signal.SIGKILL)
            watcher.wait()
        results = read(out / "results.json")
        if results is None:
            raise Broke("the measurement left no results")
        logs = {}
        for number, repetition in enumerate(results.get("repetitions") or [], 1):
            log = out / "repetitions" / f"{number}-{repetition.get('version')}" / "server.log"
            if log.is_file() and not log.is_symlink():
                logs.setdefault(repetition.get("version"), []).append(log.read_text(errors="replace"))
        looked = memory.looks(samples) if samples.is_file() else []
        return results, memory.record(looked, results, logs, load_tokens(out))

    def candidate(self, item, files, weights, plan):
        patch = self.path(files["patch"])
        digest = hashlib.sha256(patch.read_bytes()).hexdigest()
        record = {"patch_sha256": digest, "stand_in": self.stand_in}
        record["vram"] = {
            "fits": None,
            "steady_gb": None,
            "peak_gb": None,
            "kv_left_gb": None,
            "kv_needed_gb": None,
        }
        verdict = self.card_check(item, files, weights)
        outcome, calls = verdict.get("outcome"), served_calls(verdict)
        record["hit"] = {
            "served": outcome in (SERVED, UNCHECKED) or calls > 0,
            "evidence": {"outcome": outcome, "why": verdict.get("why"), "served_calls": calls},
        }
        # only a comparison that was made and found nothing above the engine's says so
        record["precision"] = {"above_native": outcome != SERVED}
        if outcome == SERVED:
            b_tree = self.tree_with(f"tree-{item}", [patch])
            results, record["vram"] = self.measure(item, b_tree, plan)
            write(self.out / f"compare/{item}.json", results | {"candidate": {"patches": [digest]}})
        record["server_stopped"] = True  # every group was killed by its run
        write(self.out / f"card/{item}.json", record)
        return digest, patch

    # 4. together

    def combined(self, done, plan):
        gained = []
        for item, (digest, patch) in done.items():
            results = read(self.out / f"compare/{item}.json")
            status = gain_of(results, self.job["goal"], [digest], self.stand_in)[0] if results else None
            if status == "passed":
                gained.append((digest, patch))
        if len(gained) < 2:
            return
        b_tree = self.tree_with("tree-combined", [patch for _, patch in gained])
        results, record = self.measure("combined", b_tree, plan)
        write(
            self.out / "combined.json",
            results | {"candidate": {"patches": [digest for digest, _ in gained]}, "vram": record},
        )

    def main(self):
        plan = self.resolve()
        weights = self.snapshot(plan["weights"])
        if not self.isolation(weights):
            print("the isolation check did not pass: no server is started", flush=True)
            return 0
        self.install(plan)
        done = {}
        for item, files in sorted(self.job["candidates"].items()):
            try:
                done[item] = self.candidate(item, files, weights, plan)
            except (Broke, OSError, ValueError, KeyError) as error:
                print(f"{item}: no card record: {type(error).__name__}: {error}", flush=True)
        try:
            self.combined(done, plan)
        except (Broke, OSError, ValueError, KeyError) as error:
            print(f"no combined measurement: {type(error).__name__}: {error}", flush=True)
        return 0


def served_calls(verdict):
    """How often a kernel of the question's contract served, in the servers that had the patch."""
    contract, counted = verdict.get("contract"), 0
    for arm, ranks in (verdict.get("ranks") or {}).items():
        if arm in ("P", "S"):
            counted += sum(rank.get("served", {}).get(contract, 0) for rank in ranks.values())
    return counted


def load_tokens(out):
    """What the load holds at once: the concurrency times a request's input and output, at the largest point."""
    most = 0
    for file in out.glob("repetitions/*/*/c*/result.json"):
        if said := read(file):
            try:
                each = (said["total_input_tokens"] + said["total_output_tokens"]) / said["num_prompts"]
                most = max(most, int(said["max_concurrency"] * each))
            except (KeyError, TypeError, ZeroDivisionError):
                continue
    return most or float("inf")  # what could not be read never fits


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("job", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--programs", type=Path)
    args = parser.parse_args(argv)
    programs = json.loads(args.programs.read_text()) if args.programs else None
    machine = Machine(args.job.resolve(), args.tree.resolve(), args.out.resolve(), programs)
    try:
        return machine.main()
    finally:
        shutil.rmtree(machine.base, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

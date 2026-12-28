"""discover.capture: what a run writes, what stops it and with which code. The servers, the client, the GPUs and the
image are the stand-ins of tests/benchmarks; the preflight and the install are stubs in a small checkout. No GPU, no
model, no torch."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

yaml = pytest.importorskip("yaml")  # the recipes are read for the workload

REPOSITORY = Path(__file__).resolve().parents[3]
SCRIPTS = REPOSITORY / "harness/automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover import capture, registry, verdicts  # noqa: E402
from discover.standins import admission as admitted  # noqa: E402

from tests.benchmarks import fake_serving  # noqa: E402

WORKLOAD = "dsv41flash-fp4-tp4/mi355x/sglang/8k1k"
CONCURRENCY = 48
ENGINE_COMMIT = "a" * 40
AITER_COMMIT = "b" * 40
STACK_COMMIT = json.loads((REPOSITORY / "stack.json").read_text())["aiter"]
PREFLIGHT = """import argparse, json, os, sys
parser = argparse.ArgumentParser()
parser.add_argument("command")
parser.add_argument("--request")
parser.add_argument("--out")
args = parser.parse_args()
code = int(os.environ.get("FAKE_PREFLIGHT_EXIT", "0"))
aiter = json.loads(os.environ["FAKE_CHECKED"])
expected = json.loads(os.environ["FAKE_EXPECTED"])
verdict = "blocked" if code else "pass"
json.dump({"verdict": verdict, "stack": {"aiter": aiter}, "expected": expected}, open(args.out, "w"))
sys.exit(code)
"""
# what a reinstall changes: the files' times, and the commit the distribution says
INSTALL = """set -e
mkdir -p "$1"
if [[ -n ${FAKE_REINSTALLS:-} ]]; then
  sed -i "s/$FAKE_AITER_COMMIT/$FAKE_REINSTALLS/" "$FAKE_AITER_INFO/direct_url.json"
  touch -d '2001-01-01' "$FAKE_AITER_INFO/../aiter/__init__.py"
fi
for file in ${FAKE_INSTALL_WRITES:-}; do
  mkdir -p "$(dirname "$file")"
  echo 'WRITTEN = True' >> "$file"
done
printf 'TRITON_CACHE_DIR=%s/triton\\nAKLR_COMPAT_PATCHES_STRICT=1\\n' "$1" > "$1/aklr.env"
[[ -z ${FAKE_INSTALL_SAYS:-} ]] || printf '%s\\n' "$FAKE_INSTALL_SAYS" "unbuffered=${PYTHONUNBUFFERED:-}"
exit ${FAKE_INSTALL_EXIT:-0}
"""


def git(tree, *argv):
    said = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@t", *argv]
    return subprocess.run(said, check=True, capture_output=True, text=True).stdout.strip()


# #187 as a whole: a run that gets as far as the install reads what is installed with its process record, and the
# profile takes its options; neither is part of the sampling program
PROCESS_RECORD = REPOSITORY / "benchmarks/workload/process_record"
OF_187 = ("--keep-sources", "--route-record", "--waves-before-window")


def has_187():
    said = "".join(file.read_text() for file in (REPOSITORY / "benchmarks/workload").glob("*.py"))
    return (PROCESS_RECORD / "ps_process_record.py").is_file() and all(f'"{flag}"' in said for flag in OF_187)


needs_187 = pytest.mark.skipif(
    not has_187(),
    reason=f"needs all of #187: benchmarks/workload/process_record and the profile's {', '.join(OF_187)}",
)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def checkout(root):
    """An AKLR checkout as far as the sampling uses one, committed."""
    for package in (
        "aklr",
        "aklr/plugins",
        "aklr/plugins/sglang",
        "aklr/plugins/aiter",
        "aklr/plugins/aiter/provider",
    ):
        write(root / package / "__init__.py", "def register(): pass\ndef provider(): pass\n")
    write(
        root / "pyproject.toml",
        '[project]\nname = "aklr"\ndependencies = ["pytest>=1"]\n'
        '[project.entry-points."sglang.srt.plugins"]\naklr = "aklr.plugins.sglang:register"\n'
        '[project.entry-points."aiter.plugins"]\naklr = "aklr.plugins.aiter.provider:provider"\n',
    )
    write(root / "stack.json", (REPOSITORY / "stack.json").read_text())
    write(root / "benchmarks/workload/preflight.py", PREFLIGHT)
    cli = Path(
        "benchmarks/workload/__main__.py"
    )  # read for the switches it takes; the commands are this repository's
    write(root / cli, (REPOSITORY / cli).read_text())
    record = PROCESS_RECORD / "ps_process_record.py"
    if record.is_file():
        write(root / record.relative_to(REPOSITORY), record.read_text())
    write(root / "scripts/install_aklr.sh", INSTALL)
    write(root / ".gitignore", "__pycache__/\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "tree")
    return root


# the options of an SGLang server that are not spelled as the field it states, as SGLang 1.0.0's definitions give them
# (srt/arg_groups/fields: cli_name and aliases)
SPELLED = {
    "attn_cp_size": ["--attn-cp-size", "--attention-context-parallel-size"],
    "attn_dp_size": ["--attn-dp-size", "--attention-data-parallel-size"],
    "cuda_graph_prefill_max_context": ["--cuda-graph-prefill-max-context", "--context-bucket"],
    "dcp_size": ["--dcp-size", "--decode-context-parallel-size"],
    "dist_init_addr": ["--dist-init-addr", "--nccl-init-addr"],
    "dp_size": ["--dp-size", "--data-parallel-size"],
    "enable_hierarchical_cache": ["--enable-hierarchical-cache", "--enable-hicache"],
    "ep_join_mode": ["--elastic-ep-join-mode"],
    "ep_join_rank_offset": ["--elastic-ep-join-rank-offset"],
    "ep_size": ["--ep-size", "--expert-parallel-size", "--ep"],
    "fp4_gemm_runner_backend": ["--fp4-gemm-backend"],
    "fp8_gemm_runner_backend": ["--fp8-gemm-backend"],
    "hisparse_config": ["--hisparse-config", "--hierarchical-sparse-attention-extra-config"],
    "model_path": ["--model-path", "--model"],
    "moe_dp_size": ["--moe-dp-size", "--moe-data-parallel-size"],
    "pp_size": ["--pp-size", "--pipeline-parallel-size"],
    "speculative_draft_model_path": ["--speculative-draft-model-path", "--speculative-draft-model"],
    "tp_size": ["--tp-size", "--tensor-parallel-size"],
    "dcp_comm_backend": ["--dcp-comm-backend"],
}
SPELLED |= {
    name: ["--" + name.replace("_", "-")] for name in ("chunked_prefill_size", "speculative_algorithm")
}
SPELLED |= {
    name: ["--" + name.replace("_", "-")]
    for name in ("speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")
}
ON_OR_OFF = "enable_profile_thing"  # stands for the fields that take --x and --no-x
# what stands for SGLang's srt/server_args.py: a parser of the definitions beside it
SERVER_ARGS = """import argparse, json
from pathlib import Path


class ServerArgs:
    @staticmethod
    def add_cli_args(parser):
        for field, options in json.loads(Path(__file__).with_name("options.json").read_text()).items():
            if options[0].startswith("--enable-profile-thing"):
                parser.add_argument(options[0], dest=field, action=argparse.BooleanOptionalAction)
            else:
                parser.add_argument(*options, dest=field, nargs="*")
"""


def spelled(command):
    """``{field: options}`` of a stand-in parser that knows every option of ``command`` beside ``SPELLED``."""
    out = dict(SPELLED) | {ON_OR_OFF: ["--enable-profile-thing", "--no-enable-profile-thing"]}
    known = {option for options in out.values() for option in options}
    for word in command:
        written = word.partition("=")[0]
        if written.startswith("--") and not any(option.startswith(written) for option in known):
            out.setdefault(written[2:].replace("-", "_"), [written])
    return out


def options_of_the_parser(command):
    """What ``capture.engine_options`` reads of a parser built as the stand-in's."""
    options = {}
    for field, names in spelled(command).items():
        if field == ON_OR_OFF:
            options |= {names[0]: [field, True], "--no-" + names[0][2:]: [field, False]}
        else:
            options |= {name: [field, True] for name in names}
    return options


PIDS = (11, 12, 13, 14)  # the model processes of the four cards, by rank


def of_rank(file, rank, pid=None, world=None):
    """The trace at ``file`` as the process of ``rank`` would have written it: before the stand-in's events, what a
    trace says of its rank and a CPU operator with the process's pid. What an earlier call put there goes."""
    pid = PIDS[rank] if pid is None else pid
    world = len(PIDS) if world is None else world
    said = {"ph": "X", "cat": "cpu_op", "name": "stand_in::who", "pid": pid, "tid": pid}
    head = [f'"distributedInfo": {json.dumps({"backend": "nccl", "rank": rank, "world_size": world})}']
    head.append(json.dumps(said))
    held = gzip.decompress(file.read_bytes()).decode().split("\n")
    held = [line for line in held if "distributedInfo" not in line and "stand_in::who" not in line]
    file.write_bytes(gzip.compress("\n".join(head + held).encode()))


def of_each_rank(out):
    """Give the stand-in's profile what one of four cards shows of itself: each window's traces and each graph capture
    one of each rank, and a route record of each."""
    manifest = json.loads((out / "manifest.json").read_text())
    windows = [manifest.get("traces") or []]
    windows += [window.get("traces") or [] for window in manifest.get("windows") or []]
    for traces in windows:
        for number, trace in enumerate(traces):
            of_rank(out / trace["file"], trace.get("rank", number % len(PIDS)))
    graphs = {
        capture.GRAPH_OF_RANK.sub("", Path(one["file"]).name): one
        for one in manifest.get("graph_captures") or []
    }
    captured = []
    for one in graphs.values():
        first = out / one["file"]
        held = first.read_bytes()
        for rank in range(len(PIDS)):
            file = first.with_name(capture.GRAPH_OF_RANK.sub("", first.name).replace(".", f"_rank{rank}.", 1))
            file.write_bytes(held)
            of_rank(file, rank)
            captured.append({"file": str(file.relative_to(out)), "bytes": file.stat().st_size})
        if first.name not in {Path(made["file"]).name for made in captured}:
            first.unlink()
    if graphs:
        manifest["graph_captures"] = captured
        (out / "manifest.json").write_text(json.dumps(manifest))
    routes = sorted(out.glob("route_attrs/route_attrs.*.json"))
    held = json.loads(routes[0].read_text()) if routes else {"schema": "route-attrs/1", "routes": []}
    for file in routes:
        file.unlink()
    for rank, pid in enumerate(PIDS):
        write(out / f"route_attrs/route_attrs.{pid}.json", json.dumps(held | {"pid": pid, "rank": rank}))


def stated(command):
    """The arguments an SGLang server started with ``command`` states: every one it was given, and its own defaults.
    Which field a word sets is argparse's own reading."""

    def value(word):
        if word.startswith(("{", "[")):
            return json.loads(word)
        if "${" in word:
            return "/m"
        for kind in (int, float):
            try:
                return kind(word)
            except ValueError:
                pass
        return word

    parser = argparse.ArgumentParser()
    for field, names in spelled(command).items():
        if field != ON_OR_OFF:
            parser.add_argument(*names, dest=field, nargs="*")
    words = command[next(at for at, word in enumerate(command) if word.startswith("--")) :]
    given = {
        name: [value(word) for word in words]
        for name, words in vars(parser.parse_args(words)).items()
        if words is not None
    }
    said = {
        "tp_size": 1,
        "chunked_prefill_size": 8192,
        "cuda_graph_config": {"decode": {"backend": "full", "bs": [1, 2]}},
    }
    said |= {
        name: True if not words else words[0] if len(words) == 1 else words for name, words in given.items()
    }
    return said | {"mem_fraction_static": 0.68}  # which the engine lowers


def installed(site, module, distribution, commit):
    """A package in ``site`` that says its version and commit as an installed one does."""
    write(site / module / "__init__.py", "")
    info = site / f"{distribution.replace('-', '_')}-1.0.0.dist-info"
    write(info / "METADATA", f"Metadata-Version: 2.1\nName: {distribution}\nVersion: 1.0.0\n")
    write(info / "RECORD", f"{module}/__init__.py,,\n{info.name}/RECORD,,\n")
    write(info / "direct_url.json", json.dumps({"url": "x", "vcs_info": {"vcs": "git", "commit_id": commit}}))
    return info


class Sampling:
    """One run of the sampling: its files, and what the stand-ins do."""

    def __init__(self, root, monkeypatch):
        self.root, self.monkeypatch = root, monkeypatch
        self.tree = checkout(root / "tree")
        self.site = root / "site-packages"
        installed(self.site, "sglang", "sglang", ENGINE_COMMIT)
        self.aiter_info = installed(self.site, "aiter", "amd-aiter", AITER_COMMIT)
        self.tracelens = root / "TraceLens"
        write(self.tracelens / capture.SHAPE_TOOL, "")
        subprocess.run(["git", "init", "-q", str(self.tracelens)], check=True)
        git(self.tracelens, "add", "-A")
        git(self.tracelens, "commit", "-qm", "tool")
        monkeypatch.setattr(capture, "TRACELENS_COMMIT", git(self.tracelens, "rev-parse", "HEAD"))
        flydsl = self.site / "flydsl-0.5.3.dist-info/METADATA"
        write(flydsl, "Metadata-Version: 2.1\nName: flydsl\nVersion: 0.5.3\n")
        # what the test's own interpreter has installed is not the image's: the probe sees the stand-ins alone
        said_by = capture.said_by

        def of_the_image(argv, *rest, **more):
            alone = capture.IDENTITY in argv or capture.OPTIONS in argv
            return said_by([argv[0], "-S", *argv[1:]] if alone else argv, *rest, **more)

        monkeypatch.setattr(capture, "said_by", of_the_image)
        self.expected = {"packages": {"amd-aiter": "1.0.0", "sglang": "1.0.0", "flydsl": "0.5.3"}}
        self.out = root / "out"
        self.records = {}  # what the server's model process says differently
        self.arguments = {
            "profile": {},
            "measure": {},
        }  # what a server says of its arguments beside the common ones
        self.ran = []
        self.fetched = []  # what the load client was fetched with: (repo, sha, into)
        self.caches = []  # what each command found left in the load client's checkout
        self.asked = []  # what the sampling is asked for beside its files
        self.fail = None
        # what the server of a failing command leaves in its log
        self.last_words = "the server's last words\n"
        self.tamper = {}  # what is done to a command's output after it ended
        self.warm = None  # where what was built is kept between runs
        self._stand_ins()
        self.plan = self._plan()

    def _stand_ins(self):
        patch = self.monkeypatch
        self.host = fake_serving.install(self.root / "host", patch)
        from e2e_perf import model_config, runtime

        load = model_config.load_recipe

        def quick(group):
            recipe = load(group)
            recipe["runtime"].update(ready_timeout_s=30, poll_s=0.05)
            recipe["launch"]["env"]["FAKE_SERVER"] = json.dumps({"trace": []})
            return recipe

        patch.setattr("e2e_perf.plan.load_recipe", quick)
        image = ({"image_id": "sha256:1"}, {"PYTHONPATH": str(self.site)})
        patch.setattr(runtime, "execution_identity", lambda plan: image)
        patch.setenv("PYTHONPATH", os.pathsep.join([str(self.site), str(SCRIPTS)]))
        patch.delenv("AKLR_EXECUTION_FILE", raising=False)
        patch.delenv("FAKE_REINSTALLS", raising=False)
        patch.setenv("FAKE_AITER_INFO", str(self.aiter_info))
        patch.setenv("FAKE_AITER_COMMIT", AITER_COMMIT)
        self.checked("image", AITER_COMMIT)
        resolve, real_call = capture.resolve, capture.call
        # the recipe is this repository's: the small checkout holds no benchmarks of its own
        patch.setattr(capture, "resolve", lambda tree, plan, env: resolve(REPOSITORY, plan, env))
        patch.setattr(capture, "gpu_count", lambda env, cwd: 4)
        patch.setattr(
            capture, "execution_file", lambda tree, image, work, env: write(work / "execution.json", "{}")
        )
        patch.setattr(capture, "call", lambda argv, log, *rest: self._call(real_call, argv, log, *rest))

    def checked(self, source, commit, version="1.0.0"):
        """What the dependency check says of AITER."""
        said = {"from": source, "commit": commit, "version": version}
        self.monkeypatch.setenv("FAKE_CHECKED", json.dumps(said))

    def stack_source(self):
        """A recipe that serves on stack.json's AITER, and an install that puts it there."""
        resolve = capture.resolve

        def stacked(tree, plan, env):
            said = resolve(tree, plan, env)
            said["recipe"]["aiter"] = "stack"
            return said

        self.monkeypatch.setattr(capture, "resolve", stacked)
        self.monkeypatch.setenv("FAKE_REINSTALLS", STACK_COMMIT)
        self.plan["aiter_stack"] = "stack"
        self.checked("stack", STACK_COMMIT)

    def _fetches(self, argv):
        """Whether ``argv`` fetches the load client, which is noted here and not run."""
        if argv[1:3] != ["-B", "-c"] or argv[3] != capture.FETCH:
            return False
        self.fetched.append((argv[4], argv[5], Path(argv[6]), [name for name, *_ in self.ran]))
        return True

    def _call(self, real, argv, log, env, cwd, seconds):
        """The workload commands run here, against the stand-ins, and the load client is not fetched; everything else
        runs as it is."""
        if self._fetches(argv):
            return 0
        if argv[1:4] != ["-B", "-m", "workload"]:
            return real(argv, log, env, cwd, seconds)
        client_dir = Path(argv[argv.index("--work") + 1]) / "inferencex"
        self.caches.append(list(client_dir.rglob("__pycache__")))
        (client_dir / "inferencex-e2e/__pycache__").mkdir(parents=True, exist_ok=True)
        from workload import __main__ as cli

        command = argv[4]
        self.ran.append((command, argv[5:], env))
        if self.fail == command:
            out = Path(argv[argv.index("--out") + 1])
            write(out / "server/server.log", self.last_words)
            return 1
        client = {"total_token_throughput": 4000.0}
        self.host.set_client(client, point_s=30 if command == "profile" else 0)
        held = dict(
            os.environ
        )  # a command of its own would not change this process's: it points HF_HUB_CACHE away
        try:
            code = cli.main(argv[4:])
        finally:
            os.environ.clear()
            os.environ.update(held)
        out = Path(argv[argv.index("--out") + 1])
        if command == "profile":
            self._records(out, Path(argv[argv.index("--work") + 1]))
            self._says_its_graphs(out)
        for found in out.glob(
            "repetitions/*/*/c*/result.json"
        ):  # as the real client, which also says what it asked
            result = json.loads(found.read_text())
            found.write_text(json.dumps(result | {"num_prompts": result["completed"]}))
        self._says_its_arguments(command, out)
        if command in self.tamper:
            self.tamper[command](out)
        return code

    def _says_its_graphs(self, out):
        """What an SGLang server writes of the graphs it captured: those the stand-in wrote traces of."""
        names = [file.name for file in out.glob("traces/graph_capture_profile/*.json*")]
        if sizes := sorted({int(found[1]) for name in names if (found := re.search(r"_bs_(\d+)_", name))}):
            with open(out / "server/server.log", "a") as lines:
                lines.write(
                    "[t] Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1\n"
                )
                lines.write(f"[t] Capture target decode CUDA graph end. bs={sizes}, elapsed=1.00 s\n")

    def _says_its_arguments(self, command, out):
        """The line an SGLang server writes at its start, in the log of each server of the command."""
        probes = {"enable_profile_cuda_graph": command == "profile"}
        probes |= {"admin_api_key": "<redacted>"} if command == "profile" else {}
        logs = (
            [out / "server/server.log"]
            if command == "profile"
            else sorted(out.glob("repetitions/*/server.log"))
        )
        launch = json.loads((out / "results.json").read_text())["versions"]["A"]["launch"]["command"]
        for number, log in enumerate(logs):
            start = {"port": len(command) * 100 + number, "random_seed": len(command) * 7 + number}
            said = stated(launch) | start | probes
            with open(log, "a") as lines:
                lines.write(f"[t] server_args={said | self.arguments[command]!r}\n")

    def _records(self, out, work):
        """What a real server on the recipe's four cards would have left beside the stand-in's traces: a process record
        of each model process (benchmarks/workload/process_record/), its rank and pid in its traces, its route record."""
        identity = capture.image_identity(self.tree, "sglang", dict(os.environ), self.root)
        aklr = {
            "version": "0",
            "commit": self.plan["commit"],
            "file": str(work / "versions/A/aklr/__init__.py"),
        }
        for rank, pid in enumerate(PIDS):
            record = {
                "schema": "aklr-server-process/1",
                "pid": pid,
                "model_process": True,
                "env": {"AKLR_DISABLE": "0"},
                "imports": {**identity, "aklr": aklr},
                "plugin": {"registered": True},
                "aiter": {"interface": True, "enabled": ["aklr"]},
                "rank": rank,
                "world_size": len(PIDS),
                "cards": [f"uuid-{rank}"],
                "unread": {},
            }
            for name, said in self.records.items():
                record[name] = said(record[name]) if callable(said) else said
            write(out / f"processes/process.{pid}.json", json.dumps(record))
        of_each_rank(out)

    def parser_of(self, command):
        """SGLang's parser in the stand-in image: one that knows the options of ``command``."""
        write(self.site / "sglang/srt/__init__.py", "")
        write(self.site / "sglang/srt/server_args.py", SERVER_ARGS)
        write(self.site / "sglang/srt/options.json", json.dumps(spelled(command)))

    def _plan(self):
        said = capture.resolve(
            self.tree, {"workload": WORKLOAD, "concurrency": CONCURRENCY}, dict(os.environ)
        )
        self.parser_of(said["recipe"]["launch"]["command"])
        return {
            "schema": capture.PLAN_SCHEMA,
            "request": "local",
            "workload": WORKLOAD,
            "concurrency": CONCURRENCY,
            "commit": git(self.tree, "rev-parse", "HEAD"),
            "image": said["image"]["run"],
            "framework": {"name": "sglang", "version": "1.0.0"},
            "recipe_file": str(Path(said["recipe_file"]).relative_to(REPOSITORY)),
            "recipe_sha256": said["recipe_sha256"],
            "aiter_stack": "image",
            "switches": said["switches"],
            "gpus": said["recipe"]["gpus"],
            "weights": said["weights"],
            "limits_s": {"capture": 10800},
            "provider": "fake",
            "stand_in": True,
        }

    def run(self, stated=None, **request):
        self.out.mkdir(exist_ok=True)
        if self.plan["workload"] != WORKLOAD:  # a run of another recipe: its image's parser knows its options
            said = capture.resolve(self.tree, self.plan, dict(os.environ))
            self.parser_of(said["recipe"]["launch"]["command"])
        self.monkeypatch.setenv("FAKE_EXPECTED", json.dumps(self.expected))
        plan = write(self.out / "plan.json", json.dumps(self.plan))
        asked = {
            "purpose": "capture",
            "image": self.plan["image"],
            "aklr": str(self.tree),
            "aiter_stack": stated,
        }
        asked = write(self.out / "preflight_request.json", json.dumps(asked | request))
        argv = [plan, self.out, "--tree", self.tree, "--request", asked, "--tracelens", self.tracelens]
        argv += ["--warm-cache", self.warm] if self.warm else []
        argv += self.asked
        return capture.main([str(word) for word in argv])

    def said(self):
        return json.loads((self.out / "capture_run.json").read_text())


@pytest.fixture
def sampling(tmp_path, monkeypatch):
    return Sampling(tmp_path, monkeypatch)


@needs_187
def test_the_load_client_is_fetched_at_the_install_and_stays_as_fetched(sampling):
    assert sampling.run() == 0
    [(repo, sha, into, before)] = sampling.fetched
    pin = (REPOSITORY / "benchmarks/inferencex.yaml").read_text()
    assert repo in pin and sha in pin and into.name == "version" and before == [], sampling.fetched
    # each command ran the client, which left its caches; none of them found any
    assert len(sampling.caches) == 2 and sampling.caches == [[], []], sampling.caches


@needs_187
def test_a_run_writes_a_sample_that_is_kept_and_two_measurements(sampling, tmp_path):
    assert sampling.run() == 0
    out = sampling.out
    said = sampling.said()
    assert said["failed"] is None and said["warnings"] == []
    steps = [
        "setup",
        "preflight",
        "tracelens",
        "install",
        "profile",
        "versions",
        "baseline",
        "launch",
        "assemble",
    ]
    assert [(s["step"], s["ok"]) for s in said["steps"]] == [(step, True) for step in steps]

    manifest = json.loads((out / "capture/manifest.json").read_text())
    assert (manifest["workload"], manifest["requests_in_flight"]) == (WORKLOAD, CONCURRENCY)
    assert manifest["aiter"] == {
        "source": "image",
        "version": "1.0.0",
        "commit": AITER_COMMIT,
        "path": str(sampling.site / "aiter/__init__.py"),
        "dependency_check": {"from": "image", "version": "1.0.0", "commit": AITER_COMMIT},
        "replaced_by_install": False,
        "checkout": {"before_install": None, "after_install": None},  # a wheel is in no checkout
        "interface": True,
        "model_processes": 4,
        "stack_commit": None,
        "stated": False,
    }
    launch = manifest["launch"]
    assert launch["same_but_probes"] is True
    assert launch["profile"]["command"] == launch["baseline"]["command"]
    assert launch["profile"]["env"] == launch["baseline"]["env"]
    assert launch["profile"]["overrides"] == launch["baseline"]["overrides"] == {}
    assert "PS_ROUTE_ATTRS_DIR" in launch["profile"]["probe_env"]
    assert launch["profile"]["probe_arguments"] == ["--enable-profile-cuda-graph"]
    assert launch["reported_arguments"] == {
        "verdict": "same",
        "differing": [],
        "differing_allowed": ["admin_api_key", "enable_profile_cuda_graph", "port", "random_seed"],
        "unverifiable": [],
        "unproven": [],
    }
    assert json.loads((out / "capture/sources.json").read_text()) == {
        "sglang": "sources/sglang",
        "aiter": "sources/aiter",
        "aiter_stack": "image",
        "tree": {"commit": sampling.plan["commit"]},
    }
    assert (out / "capture/results.json").is_file() and (out / "capture/server/server.log").is_file()
    baseline = json.loads((out / "baseline/results.json").read_text())
    assert baseline["outcome"] == "measured"
    assert sorted(p.name for p in (out / "baseline/repetitions").iterdir()) == ["1-A", "2-A"]
    assert sorted(p.name for p in (out / "baseline").iterdir()) == ["repetitions", "results.json"]
    assert not list(out.glob("*.partial"))

    # both servers from one version file and one work directory, probes on the first alone
    (first, argv_a, env_a), (second, argv_b, env_b) = sampling.ran
    assert (first, second) == ("profile", "measure")
    for name in ("--version", "--work"):
        assert argv_a[argv_a.index(name) + 1] == argv_b[argv_b.index(name) + 1]
    assert env_a == env_b and str(SCRIPTS) not in env_a["PYTHONPATH"]
    assert "--route-record" in argv_a and not {"--route-record", "--keep-sources", "--tracelens"} & set(
        argv_b
    )
    starts = sampling.host.servers
    assert "PS_ROUTE_ATTRS_DIR" in starts[0]["env"]
    assert all("PS_ROUTE_ATTRS_DIR" not in start["env"] for start in starts[1:])
    assert all(str(SCRIPTS) not in start["env"]["PYTHONPATH"] for start in starts)

    # the registry keeps it, once admission has passed it
    (out / "baseline/step_time.json").write_text(json.dumps({"usable": True, "share_denominator_ms": 10.0}))
    assert admitted.main([str(out / "plan.json"), str(out), str(out / "admission.json")]) == 0
    listed = tmp_path / "samples.json"
    entry = registry.add(listed, tmp_path / "keep", out, sampling.plan, sampling.tree)
    assert entry["phases"] == ["decode", "prefill"]


@needs_187
def test_the_stacks_aiter_is_recorded_as_the_stacks(sampling):
    sampling.stack_source()
    assert sampling.run() == 0
    aiter = json.loads((sampling.out / "capture/manifest.json").read_text())["aiter"]
    assert (aiter["source"], aiter["commit"], aiter["replaced_by_install"]) == ("stack", STACK_COMMIT, True)
    assert aiter["stack_commit"] == STACK_COMMIT
    assert json.loads((sampling.out / "capture/sources.json").read_text())["aiter_stack"] == "stack"


# a model e2e.yaml does not have: the daily four-card one under another name, served by a copy of its recipe
REGISTERED = "dsv41flash-again/mi355x/sglang/8k1k"


def registration(sampling, revision="abc123"):  # the snapshot the stand-in's hub holds
    """Write a runner's file of that model and give its path."""
    from_the_tree = REPOSITORY / "benchmarks/e2e_perf"
    model = yaml.safe_load((from_the_tree / "e2e.yaml").read_text())["models"]["dsv41flash-fp4-tp4"]
    model["weights"] = model["weights"] | {"revision": revision}
    model["recipes"] = {"mi355x/sglang": {"file": "serving.json", "aiter": "image"}}
    recipe = from_the_tree / "recipes/DeepSeek/mi355x/sglang/serving.dsv41flash-fp4-tp4.json"
    write(sampling.root / "runner/serving.json", recipe.read_text())
    given = {"models": {REGISTERED.partition("/")[0]: model}}
    return write(sampling.root / "runner/registered.yaml", yaml.safe_dump(given))


def planned_with(sampling, file):
    """Make the plan of the run one of the registered model, as new_sample does with the runner's file."""
    asked = {"workload": REGISTERED, "concurrency": CONCURRENCY, "registered": str(file)}
    said = capture.resolve(sampling.tree, asked, dict(os.environ))
    sampling.plan |= asked | {
        "recipe_file": said["recipe_file"],
        "recipe_sha256": said["recipe_sha256"],
        "registered_sha256": said["registered_sha256"],
        "weights": said["weights"],
    }


@needs_187
def test_a_registered_models_sample_holds_what_was_registered(sampling, tmp_path):
    file = registration(sampling)
    planned_with(sampling, file)
    assert sampling.run() == 0
    assert all(argv[argv.index("--registered") + 1] == str(file) for _, argv, _ in sampling.ran)
    made = sampling.out / "capture"
    manifest = json.loads((made / "manifest.json").read_text())
    assert manifest["workload"] == REGISTERED
    assert manifest["registered"] == {"sha256": sampling.plan["registered_sha256"]}
    from utils.files import sha256_json

    record = json.loads((made / "registered/record.json").read_text())
    assert sha256_json(record) == sampling.plan["registered_sha256"]
    assert record["weights"]["revision"] == "abc123"
    assert json.loads((made / "registered/recipe.json").read_text()) == record["recipe"]

    # the registry lists it under the digest, and gives it to a plan of the same registration alone
    out = sampling.out
    (out / "baseline/step_time.json").write_text(json.dumps({"usable": True, "share_denominator_ms": 10.0}))
    assert admitted.main([str(out / "plan.json"), str(out), str(out / "admission.json")]) == 0
    listed = tmp_path / "samples.json"
    entry = registry.add(listed, tmp_path / "keep", out, sampling.plan, sampling.tree)
    assert entry["registered_sha256"] == sampling.plan["registered_sha256"]
    assert registry.find(listed, sampling.plan) == (entry, [])
    for other in ("0" * 64, None):
        assert registry.find(listed, sampling.plan | {"registered_sha256": other}) == (None, [])
    with pytest.raises(registry.Refused, match="not of the registration"):
        registry.add(
            listed, tmp_path / "keep", out, sampling.plan | {"registered_sha256": "0" * 64}, sampling.tree
        )


@needs_187
def test_a_registration_that_changed_after_the_plan_stops_before_anything_runs(sampling):
    planned_with(sampling, registration(sampling))
    registration(sampling, revision="d" * 40)  # the same file, the same recipe, other weights
    stops(sampling, "setup", "differs from the plan in: registration")
    assert not sampling.ran and not (sampling.out / "logs/preflight.log").exists()


def stops(sampling, step, message, code=None, **run):
    assert sampling.run(**run) == (code or capture.EXIT[step])
    failed = sampling.said()["failed"]
    assert failed["step"] == step and message in failed["why"], failed
    assert not (sampling.out / "capture").exists()
    assert [s["ok"] for s in sampling.said()["steps"]][-1] is False


@pytest.mark.parametrize(
    "change, message",
    [
        ({"commit": "0" * 40}, "not the planned"),
        ({"recipe_sha256": "0" * 64}, "recipe_sha256"),
        ({"aiter_stack": "stack"}, "AITER source"),
        ({"gpus": 1}, "GPUs"),
    ],
)
def test_a_plan_that_the_tree_does_not_match_stops_before_anything_runs(sampling, change, message):
    sampling.plan |= change
    stops(sampling, "setup", message)
    assert not sampling.ran and not (sampling.out / "logs/preflight.log").exists()


def test_setup_stops_on_a_changed_tree_and_on_another_samples_request(sampling):
    stops(sampling, "setup", "purpose, image or tree", image="other@sha256:" + "0" * 64)
    shutil.rmtree(sampling.out)
    (sampling.tree / "aklr/__init__.py").write_text("changed")
    stops(sampling, "setup", "uncommitted")


def test_a_blocked_preflight_stops_before_the_install(sampling, monkeypatch):
    monkeypatch.setenv("FAKE_PREFLIGHT_EXIT", "3")
    stops(sampling, "preflight", "exit code 3")
    assert json.loads((sampling.out / "logs/preflight.json").read_text())["verdict"] == "blocked"
    assert not (sampling.out / "logs/install.log").exists() and not sampling.ran


def test_no_shape_tool_no_install(sampling):
    (sampling.tracelens / capture.SHAPE_TOOL).unlink()
    stops(sampling, "tracelens", "sitecustomize.py")
    assert not (sampling.out / "logs/install.log").exists()


@needs_187
def test_an_install_that_fails_stops(sampling, monkeypatch):
    monkeypatch.setenv("FAKE_INSTALL_EXIT", "1")
    stops(sampling, "install", "exit code 1")
    assert not sampling.ran


def test_the_check_and_the_plan_have_to_name_the_same_aiter(sampling):
    sampling.checked("stack", AITER_COMMIT)
    stops(sampling, "preflight", "from stack")
    assert not (sampling.out / "logs/install.log").exists()


@needs_187
@pytest.mark.parametrize(
    "reinstalls, version, message",
    [
        ("c" * 40, "1.0.0", "the install replaced the image's"),
        (None, "2.0.0", "the dependency check says 2.0.0"),
    ],
)
def test_the_images_aiter_has_to_be_the_one_installed_and_checked(
    sampling, monkeypatch, reinstalls, version, message
):
    if reinstalls:
        monkeypatch.setenv("FAKE_REINSTALLS", reinstalls)
    sampling.checked("image", AITER_COMMIT, version)
    stops(sampling, "install", message)
    assert not sampling.ran


@needs_187
@pytest.mark.parametrize(
    "reinstalls, message",
    [("", "did not replace"), ("c" * 40, "is not stack.json's")],
)
def test_the_stacks_aiter_has_to_have_been_put_there(sampling, monkeypatch, reinstalls, message):
    sampling.stack_source()
    monkeypatch.setenv("FAKE_REINSTALLS", reinstalls)
    stops(sampling, "install", message)
    assert not sampling.ran


@needs_187
@pytest.mark.parametrize("command, step", [("profile", "profile"), ("measure", "baseline")])
def test_a_command_that_fails_keeps_its_logs(sampling, command, step):
    sampling.fail = command
    stops(sampling, step, "exit code 1")
    name = "profile" if command == "profile" else "baseline"
    assert "last words" in (sampling.out / f"logs/{name}/server/server.log").read_text()
    assert not (sampling.out / "baseline").exists()


# What an SGLang server left whose scheduler took a segmentation fault, as far as the reason is read from it: the
# interpreter's line follows a progress bar, its dump names the crashed thread's frames, and the parent says what it lost
CRASHED = """Capturing batches:  23%|##        | 8/35 [00:47<02:35]Fatal Python error: Segmentation fault

Thread 0x1 (most recent call first):
  File "/usr/lib/python3.12/threading.py", line 655 in wait

Thread 0x2 (most recent call first):
  File !!!!!!! Segfault encountered !!!!!!!
  File "<unknown>", line 0, in PyEval_SetProfile
  File "<unknown>", line 0, in tracer::start(RecordQueue*)

Traceback (most recent call last):
  File "/engine/connection.py", line 399, in _recv
    raise EOFError
EOFError

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/engine/launch_server.py", line 69, in <module>
    run_server(server_args)
RuntimeError: Rank 0 scheduler died during initialization (exit code: -11).
"""

# vLLM puts its process and logger before each line of a message
LOGGED = "(EngineCore pid=7) ERROR 01-02 03:04:05 [core.py:845] "
RAISED = "".join(
    LOGGED + line + "\n"
    for line in (
        "EngineCore failed to start.",
        "Traceback (most recent call last):",
        '  File "/engine/core.py", line 820, in run_engine_core',
        "    engine_core = EngineCoreProc()",
        '  File "/engine/model_runner.py", line 90, in load',
        "    self.model.load_weights()",
        "ValueError: the weights have another shape",
    )
) + (
    "Traceback (most recent call last):\n"
    '  File "/engine/launch.py", line 5, in <module>\n'
    "RuntimeError: Engine core initialization failed.\n"
)


def test_what_a_crashed_server_left_is_read_from_its_log(tmp_path):
    said = capture.crash_in(CRASHED.splitlines())
    assert said["fatal"] == "Segmentation fault"
    assert said["frames"] == [
        'File "<unknown>", line 0, in PyEval_SetProfile',
        'File "<unknown>", line 0, in tracer::start(RecordQueue*)',
    ]
    assert said["error"] == "RuntimeError: Rank 0 scheduler died during initialization (exit code: -11)."

    # of a measurement's servers, the log written last is the one that was running
    for repetition, log, written in ((1, RAISED, 2000), (2, "served and stopped\n", 1000)):
        kept = tmp_path / f"baseline/repetitions/{repetition}/server.log"
        kept.parent.mkdir(parents=True)
        kept.write_text(log)
        os.utime(kept, (written, written))
    said = capture.server_said(tmp_path / "baseline")
    assert said.pop("log") == "baseline/repetitions/1/server.log"
    assert "fatal" not in said and said["raised"] == "ValueError: the weights have another shape"
    assert said["frames"] == [
        'File "/engine/core.py", line 820, in run_engine_core',
        'File "/engine/model_runner.py", line 90, in load',
    ]
    assert said["error"] == "RuntimeError: Engine core initialization failed."

    assert capture.crash_in(["the server's last words", "exit"]) == {}


@needs_187
def test_a_crashed_server_is_said_to_have_crashed_without_opening_its_log(sampling):
    sampling.fail, sampling.last_words = "profile", CRASHED
    stops(sampling, "profile", "exit code 1")
    failed = sampling.said()["failed"]
    assert "fatal: Segmentation fault" in failed["why"] and "(exit code: -11)" in failed["why"]
    assert failed["server"]["log"] == "profile/server/server.log" and failed["server"]["frames"]
    stopped = json.loads((sampling.out / "unpassed/stopped.json").read_text())
    assert (stopped["why"], stopped["server"]) == (failed["why"], failed["server"])


@needs_187
def test_a_failed_command_whose_server_says_nothing_is_reported_as_before(sampling):
    sampling.fail = "profile"
    stops(sampling, "profile", "exit code 1")
    assert sampling.said()["failed"] == {"step": "profile", "why": "exit code 1, see logs/profile.log"}
    assert "server" not in json.loads((sampling.out / "unpassed/stopped.json").read_text())


@needs_187
def test_the_installs_log_and_parts_carry_their_times(sampling, monkeypatch):
    monkeypatch.setenv("FAKE_INSTALL_SAYS", "fetched\nbuilt")
    assert sampling.run() == 0
    lines = (sampling.out / "logs/install.log").read_text().splitlines()
    assert [line.split(" ", 1)[1] for line in lines] == ["fetched", "built", "unbuffered=1"]
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\dZ", line.split(" ")[0]) for line in lines)
    install = next(step for step in sampling.said()["steps"] if step["step"] == "install")
    assert list(install["parts_s"]) == ["read_before", "script", "read_after", "client"]
    assert not list((sampling.out / "logs").glob(".*"))


def test_a_line_is_stamped_when_it_is_printed(tmp_path):
    """The script's Python prints as it goes, so the gap between two lines is in their times."""
    log = tmp_path / "install.log"
    program = "import time; print('first'); time.sleep(1.2); print('second'); print('no newline', end='')"
    env = dict(os.environ) | {"PYTHONUNBUFFERED": "1"}
    with capture.stamped(log) as output:
        assert capture.call([sys.executable, "-c", program], output, env, tmp_path, 60) == 0
    stamps, lines = zip(*(line.split(" ", 1) for line in log.read_text().splitlines()))
    assert lines == ("first", "second", "no newline")
    at = [datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S.%fZ") for stamp in stamps]
    assert (at[1] - at[0]).total_seconds() > 0.8
    assert [path.name for path in tmp_path.iterdir()] == ["install.log"]


def aiter_at(commit):
    return lambda imports: imports | {"amd-aiter": imports["amd-aiter"] | {"commit": commit}}


@needs_187
@pytest.mark.parametrize(
    "records, message",
    [
        ({"imports": aiter_at("c" * 40)}, "amd-aiter commit"),
        (
            {
                "imports": lambda said: (
                    said | {"amd-aiter": said["amd-aiter"] | {"file": "/other/aiter/__init__.py"}}
                )
            },
            "amd-aiter imported from /other",
        ),
        (
            {"imports": lambda imports: imports | {"aklr": imports["aklr"] | {"commit": "c" * 40}}},
            "AKLR commit",
        ),
        ({"plugin": {"registered": False}}, "not registered"),
        ({"env": {"AKLR_DISABLE": "1"}}, "AKLR_DISABLE is 1"),
        ({"model_process": False}, "no record of a model process"),
    ],
)
def test_a_server_that_loaded_something_else_stops_before_the_measurement(sampling, records, message):
    sampling.records = records
    stops(sampling, "versions", message)
    assert [command for command, *_ in sampling.ran] == ["profile"]
    assert (sampling.out / "logs/processes/process.11.json").is_file()


@needs_187
def test_an_aiter_without_the_interface_is_sampled_only_where_the_request_says_image(sampling):
    sampling.records = {"aiter": {"interface": False, "enabled": []}}
    stops(sampling, "versions", "does not say that the image's AITER is meant")
    shutil.rmtree(sampling.out)
    assert sampling.run(stated="image") == 0
    aiter = json.loads((sampling.out / "capture/manifest.json").read_text())["aiter"]
    assert (aiter["source"], aiter["interface"], aiter["stated"]) == ("image", False, True)


@needs_187
def test_what_is_read_before_a_server_starts_is_what_its_processes_say(sampling, tmp_path):
    """The record a real server process writes, against the read of what is installed: the same fields, the same values."""
    record = REPOSITORY / "benchmarks/workload/process_record"
    env = dict(os.environ) | {
        "PYTHONPATH": os.pathsep.join([str(record), str(sampling.site)]),
        "PS_PROCESS_RECORD_DIR": str(tmp_path / "processes"),
    }
    subprocess.run([sys.executable, "-B", "-c", "import aiter, sglang"], env=env, check=True)
    (path,) = (tmp_path / "processes").glob("process.*.json")
    said = json.loads(path.read_text())["imports"]
    read = capture.image_identity(sampling.tree, "sglang", env | {"PYTHONPATH": str(sampling.site)}, tmp_path)
    for name in ("sglang", "amd-aiter"):
        assert {key: said[name][key] for key in ("version", "commit", "file")} == {
            key: read[name][key] for key in ("version", "commit", "file")
        }


@needs_187
def test_a_path_that_was_not_expected_is_recorded_and_stops_nothing(sampling):
    sampling.records = {
        "imports": lambda said: said | {"aklr": said["aklr"] | {"file": "/elsewhere/aklr/x.py"}}
    }
    assert sampling.run() == 0
    assert sampling.said()["warnings"] == [
        f"pid {pid}: aklr imported from /elsewhere/aklr/x.py" for pid in PIDS
    ]


@needs_187
def test_launches_that_differ_stop(sampling, monkeypatch):
    real = capture.launches

    def changed(profiled, measured):
        measured["versions"]["A"]["launch"]["command"] += ["--more"]
        return real(profiled, measured)

    monkeypatch.setattr(capture, "launches", changed)
    stops(sampling, "launch", "launch.command")
    assert not (sampling.out / "baseline").exists()
    assert json.loads((sampling.out / "logs/launch.json").read_text())["same_but_probes"] is False


@needs_187
@pytest.mark.parametrize(
    "command, said, message",
    [
        ("profile", {"cuda_graph_bs_decode": [48]}, "the server's own cuda_graph_bs_decode"),
        ("measure", {"cuda_graph_config": {"decode": [1]}}, "the server's own cuda_graph_config"),
    ],
)
def test_servers_that_say_different_arguments_stop(sampling, command, said, message):
    """An argument only one of them has, or has with another value, whatever the launches say."""
    sampling.arguments[command] = said
    stops(sampling, "launch", message)
    assert not (sampling.out / "baseline").exists()


@needs_187
def test_a_server_that_does_not_say_its_arguments_stops(sampling, monkeypatch):
    monkeypatch.setattr(Sampling, "_says_its_arguments", lambda *args: None)
    stops(sampling, "profile", "does not say the server's arguments")


def logs_of(out):
    """The server logs one command of the workload tool wrote."""
    return (
        [out / "server/server.log"]
        if (out / "server").is_dir()
        else sorted(out.glob("repetitions/*/server.log"))
    )


def also_says(said):
    def add(out):
        with open(logs_of(out)[0], "a") as lines:
            lines.write(f"[t] server_args={said}\n")

    return add


def says_only(said):
    def replace(out):
        for log in logs_of(out):
            log.write_text(f"[t] server_args={said}\n")

    return replace


def short_of_requests(out):
    found = sorted(out.glob("repetitions/2-A/*/c*/result.json"))[0]
    found.write_text(json.dumps(json.loads(found.read_text()) | {"completed": 1}))


@needs_187
@pytest.mark.parametrize(
    "tamper, message",
    [
        ({"measure": lambda out: (out / "repetitions/2-A/server.log").unlink()}, "there is no log 2-A"),
        ({"measure": lambda out: shutil.rmtree(out / "repetitions/2-A")}, "the measurement is of 1-A"),
        ({"measure": short_of_requests}, "run 2-A completed 1 of"),
        ({"measure": says_only({})}, "states no arguments"),
        ({"measure": also_says("{'model_path': '/m', 'dtype': 'bf16'}")}, "2 times and not the same"),
        ({"measure": also_says("{'model_path': '/m', 'port'")}, "cut off"),
    ],
)
def test_statements_that_do_not_bear_the_servers_out_stop(sampling, tamper, message):
    sampling.tamper = tamper
    stops(sampling, "launch", message)
    assert not (sampling.out / "capture").exists() and not (sampling.out / "baseline").exists()
    said = json.loads((sampling.out / "logs/launch.json").read_text())
    assert said["reported_arguments"]["verdict"] == "unverifiable" and said["same_but_probes"] is False


@needs_187
@pytest.mark.parametrize(
    "tamper, message",
    [
        (says_only({}), "states no arguments"),
        (says_only({"port": 1}), "does not name model_path"),
        (also_says("{'model_path': '/m', 'dtype': 'bf16'}"), "2 times and not the same"),
        (also_says(""), "cannot be read"),
    ],
)
def test_a_profiled_server_that_does_not_bear_its_command_out_stops_before_the_measurement(
    sampling, tamper, message
):
    sampling.tamper = {"profile": tamper}
    stops(sampling, "profile", message)
    assert "measure" not in sampling.ran
    assert not (sampling.out / "capture").exists() and not (sampling.out / "baseline").exists()
    said = json.loads((sampling.out / "logs/launch.json").read_text())
    assert said["reported_arguments"]["verdict"] == "unverifiable" and said["same_but_probes"] is False


@needs_187
def test_an_option_the_server_states_otherwise_stops(sampling):
    def lower(out):
        for log in logs_of(out):
            log.write_text(log.read_text().replace("'tp_size': 4", "'tp_size': 1"))

    sampling.tamper = {"measure": lower}
    stops(sampling, "launch", "tp_size 1, not the command's 4")


@needs_187
def test_an_option_the_profiled_server_states_otherwise_stops_before_the_measurement(sampling):
    def lower(out):
        for log in logs_of(out):
            log.write_text(log.read_text().replace("'tp_size': 4", "'tp_size': 1"))

    sampling.tamper = {"profile": lower}
    stops(sampling, "profile", "tp_size 1, not the command's 4")
    assert "measure" not in sampling.ran


def test_a_command_the_engines_parser_cannot_place_stops_before_anything_serves(sampling):
    sampling.parser_of([])  # an image whose parser knows none of the recipe's own options
    stops(sampling, "setup", "could not be held to these options: --")
    assert sampling.ran == []


def test_a_parser_that_cannot_be_read_stops_before_anything_serves(sampling):
    write(sampling.site / "sglang/srt/server_args.py", "raise ImportError('not this image')\n")
    stops(sampling, "setup", "the options of SGLang's parser cannot be read")
    assert sampling.ran == []


VLLM = ["vllm", "serve", "${E2E_MODEL_PATH}", "--port", "${E2E_PORT}", "--max-num-seqs", "64"]
VLLM += ["--served-model-name", "org/m", "--no-enable-prefix-caching", "--trust-remote-code"]
VLLM += ["--tensor-parallel-size", "1"]
SAID = {"model": "/m", "port": 5, "max_num_seqs": 64, "served_model_name": ["org/m"]}
SAID |= {"enable_prefix_caching": False, "trust_remote_code": True}


# what vLLM's parser holds with nothing given, for the options the commands here repeat
PARSER_DEFAULTS = {"tensor_parallel_size": 1, "data_parallel_size": 1, "moe_backend": "auto"}


def compared(tmp_path, profile, *runs, command=VLLM, framework="vllm", options=None, defaults=None):
    """``reported_arguments`` of a sample whose logs hold these lines; a run given as None has no log. ``defaults``:
    those of vLLM's parser, which say which options of the command no server states."""
    marker = capture.REPORTED[framework][0]

    def log(path, said):
        if said is not None:
            write(
                path,
                "".join(
                    f"[t] {marker}{line}\n" for line in ([said] if isinstance(said, dict | str) else said)
                ),
            )

    log(tmp_path / "profile/server/server.log", profile)
    for number, said in enumerate(runs, 1):
        run = tmp_path / f"baseline/repetitions/{number}-A"
        write(run / "8k1k/c48/result.json", json.dumps({"num_prompts": 480, "completed": 480}))
        log(run / "server.log", said)
    if framework == "sglang" and options is None:
        options = options_of_the_parser(command)
    kept = (tmp_path / "profile", tmp_path / "baseline")
    repeated = []
    if framework == "vllm":
        repeated = capture.repeats_default(command, PARSER_DEFAULTS if defaults is None else defaults)
    return capture.reported_arguments(framework, command, *kept, 48, options=options, unsaid=repeated)


def test_what_vllm_states_bears_the_command_out(tmp_path):
    """--no-x as x=False, a model's name as a list of one; a parallel size of 1 is a default it does not state."""
    said = compared(tmp_path, SAID | {"profiler_config": {"a": 1}}, SAID, SAID | {"port": 6})
    assert said["verdict"] == "same" and said["unproven"] == ["tensor_parallel_size"]
    assert said["differing_allowed"] == ["port", "profiler_config"]


@pytest.mark.parametrize(
    "runs, verdict, message",
    [
        ([SAID], "unverifiable", "the measurement is of 1-A"),
        ([SAID, SAID, SAID], "unverifiable", "the measurement is of 1-A, 2-A, 3-A"),
        ([SAID, None], "unverifiable", "there is no log 2-A"),
        ([SAID, "{}"], "unverifiable", "states no arguments"),
        ([SAID, [SAID, SAID | {"dtype": "bf16"}]], "unverifiable", "2 times and not the same"),
        ([SAID, [SAID, "{'model': '/m', 'x'"]], "unverifiable", "cut off"),
        ([SAID, "{'model': '/m', 'model': '/n'}"], "unverifiable", "cannot be read"),
        (
            [SAID, {k: v for k, v in SAID.items() if k != "model"}],
            "differing",
            "does not name model or model_tag",
        ),
        (
            [SAID, {k: v for k, v in SAID.items() if k != "max_num_seqs"}],
            "differing",
            "does not name max_num_seqs",
        ),
        ([SAID, SAID | {"max_num_seqs": 32}], "differing", "max_num_seqs 32, not the command's 64"),
        ([SAID, SAID | {"enable_prefix_caching": True}], "differing", "not the command's False"),
        ([SAID, SAID | {"dtype": "bf16"}], "differing", "the server's own dtype"),
    ],
)
def test_statements_that_are_missing_or_other_do_not_pass(tmp_path, runs, verdict, message):
    said = compared(tmp_path, SAID, *runs)
    assert said["verdict"] == verdict
    assert any(message in line for line in said["differing"] + said["unverifiable"]), said


@pytest.mark.parametrize("words", [["--tensor-parallel-size", "2"], ["--block-size", "1"]])
def test_only_a_parallel_size_of_one_may_go_unsaid(tmp_path, words):
    said = compared(tmp_path, SAID, SAID, SAID, command=[*VLLM[:-2], *words])
    assert said["verdict"] == "unverifiable"


PRINTED = {"model_path": "/m", "tp_size": 4, "mem_fraction_static": 0.8, "chunked_prefill_size": 4096}
PRINTED |= {"cuda_graph_config": {"decode": [1]}, "dp_size": 1, "ep_size": 1, "port": 1}


def sglang(tmp_path, args, options=None, **printed):
    command = ["python3", "-m", "sglang.launch_server", *args]
    said = PRINTED | printed
    return compared(tmp_path, said, said, said, command=command, framework="sglang", options=options)


@pytest.mark.parametrize(
    "option, right",
    [
        ("--tensor-parallel-size", "4"),
        ("--tp-size", "4"),
        ("--tp", "4"),
        ("--data-parallel-size", "1"),
        ("--dp-size", "1"),
        ("--dp", "1"),
        ("--expert-parallel-size", "1"),
        ("--ep-size", "1"),
        ("--ep", "1"),
        ("--chunked", "4096"),
    ],
)
def test_each_spelling_of_an_sglang_option_is_held_to_its_field(tmp_path, option, right):
    assert sglang(tmp_path / "right", [option, right])["verdict"] == "same"
    assert sglang(tmp_path / "joined", [f"{option}={right}"])["verdict"] == "same"
    wrong = sglang(tmp_path / "wrong", [option, "2"])
    assert wrong["verdict"] == "differing" and "not the command's 2" in wrong["differing"][0]


def test_of_a_field_set_twice_the_last_counts(tmp_path):
    assert sglang(tmp_path, ["--tp", "2", "--tensor-parallel-size", "4"])["verdict"] == "same"


@pytest.mark.parametrize(
    "args",
    [
        ["--dcp", "1"],
        ["--no-such-option"],
        ["--config", "serve.yaml"],
        ["--decrypted-draft-config-file", "d.json"],
    ],
)
def test_an_option_that_sets_no_one_field_cannot_be_verified(tmp_path, args):
    """--dcp begins two options of different fields, and a configuration file sets fields no command shows."""
    # a parser that was not told of these words
    options = options_of_the_parser([])
    options["--decrypted-draft-config-file"] = ["decrypted_draft_config_file", True]
    given = {"dcp_size": 1, "config": "serve.yaml", "decrypted_draft_config_file": "d.json"}
    said = sglang(tmp_path, args, options=options, **given)
    assert said["verdict"] == "unverifiable" and "no one field" in said["unverifiable"][0]


@pytest.mark.parametrize(
    "given, printed, passes",
    [
        ("NEXTN", "EAGLE", True),
        ("nextn", "EAGLE", True),
        ("eagle", "EAGLE", True),
        ("EAGLE", "EAGLE", True),
        ("NEXTN", "FROZEN_KV_MTP", False),
        ("EAGLE", "FROZEN_KV_MTP", False),
        ("EAGLE3", "EAGLE3", True),
        ("dflash", "DFLASH", True),
        ("NEXTN", "EAGLE3", False),
        ("EAGLE3", "EAGLE", False),
        ("DFLASH", "FROZEN_KV_MTP", False),
        ("EAGLE", "NEXTN", False),
    ],
)
def test_a_speculative_algorithm_under_the_engines_name_of_it(tmp_path, given, printed, passes):
    said = sglang(tmp_path, ["--speculative-algorithm", given], speculative_algorithm=printed)
    assert (said["verdict"] == "same") is passes


@pytest.mark.parametrize(
    "printed, passes",
    [
        ({}, True),
        ({"speculative_eagle_topk": 2}, False),
        ({"speculative_num_steps": 4}, False),
        ({"speculative_algorithm": "DFLASH"}, False),
    ],
)
def test_the_draft_width_the_engine_gives_one_candidate_over_the_commands(tmp_path, printed, passes):
    said = {"speculative_algorithm": "EAGLE", "speculative_eagle_topk": 1, "speculative_num_steps": 3}
    said |= {"speculative_num_draft_tokens": 4} | printed
    given = sglang(tmp_path, ["--speculative-num-draft-tokens", "8"], **said)
    assert (given["verdict"] == "same") is passes
    assert given["unproven"] == (["speculative_num_draft_tokens"] if passes else [])


def draft(folder, architecture):
    write(folder / "config.json", json.dumps({"architectures": [architecture]}))
    return str(folder)


def with_draft(tmp_path, word, of, printed):
    args = ["--speculative-algorithm", word, "--speculative-draft-model-path", of]
    said = {"speculative_algorithm": printed, "speculative_draft_model_path": of}
    return sglang(tmp_path, args, **said)


@pytest.mark.parametrize(
    "architecture, right, wrong",
    [
        ("LlamaForCausalLMEagle", "EAGLE", "FROZEN_KV_MTP"),
        ("Gemma4AssistantForCausalLM", "FROZEN_KV_MTP", "EAGLE"),
        ("Gemma4UnifiedAssistantForCausalLM", "FROZEN_KV_MTP", "EAGLE"),
    ],
)
def test_the_drafts_architecture_decides_the_name_of_nextn(tmp_path, architecture, right, wrong):
    of = draft(tmp_path / "draft", architecture)
    for word in ("NEXTN", "eagle"):
        said = with_draft(tmp_path / word / "right", word, of, right)
        assert said["verdict"] == "same" and said["draft_config"]["architectures"] == [architecture]
        assert with_draft(tmp_path / word / "wrong", word, of, wrong)["verdict"] == "differing"


def test_a_draft_whose_config_cannot_be_read_cannot_be_verified(tmp_path):
    said = with_draft(tmp_path, "NEXTN", str(tmp_path / "nowhere"), "EAGLE")
    assert said["verdict"] == "unverifiable" and "config.json of the draft" in said["unverifiable"][0]


def test_a_draft_named_by_repository_is_read_from_the_cache(tmp_path, monkeypatch):
    held = tmp_path / "hub/models--org--draft"
    write(held / "refs/main", "abc\n")
    draft(held / "snapshots/abc", "Gemma4AssistantForCausalLM")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    assert with_draft(tmp_path / "sample", "NEXTN", "org/draft", "FROZEN_KV_MTP")["verdict"] == "same"


def test_the_drafts_config_is_kept_in_the_sample_as_it_was_read(tmp_path):
    work, out = tmp_path / "work", tmp_path / "out"
    write(work / "profile/manifest.json", "{}")
    write(work / "profile/sources.json", "{}")
    for name in ("sglang", "aiter"):
        (work / "profile/sources" / name).mkdir(parents=True)
    write(work / "baseline/results.json", "{}")
    write(work / "baseline/repetitions/1-A/server.log", "")
    out.mkdir()
    file = Path(draft(tmp_path / "draft", "LlamaForCausalLMEagle")) / "config.json"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    launch = {"reported_arguments": {"draft_config": {"file": str(file), "sha256": digest}}}
    capture.assemble(work, out, "sglang", {"source": "image"}, launch, "c" * 40, "t" * 40)
    assert (out / "capture/draft_config.json").read_bytes() == file.read_bytes()
    manifest = json.loads((out / "capture/manifest.json").read_text())
    assert manifest["launch"]["reported_arguments"]["draft_config"]["file"] == "draft_config.json"


def test_a_flag_and_its_opposite_say_on_and_off(tmp_path):
    for number, (option, printed) in enumerate(
        [("--enable-profile-thing", True), ("--no-enable-profile-thing", False)]
    ):
        assert sglang(tmp_path / f"{number}a", [option], enable_profile_thing=printed)["verdict"] == "same"
        other = sglang(tmp_path / f"{number}b", [option], enable_profile_thing=not printed)
        assert other["verdict"] == "differing"


@needs_187
@pytest.mark.parametrize(
    "records, message",
    [
        ({"aiter": {"interface": True, "enabled": []}}, "no enabled provider"),
        ({"aiter": {"interface": True, "enabled": ["another"]}}, "no enabled provider"),
        ({"env": {"AKLR_DISABLE": "0", "AITER_PLUGINS": " Off "}}, "AITER_PLUGINS turns"),
    ],
)
def test_a_server_where_aklr_could_not_serve_through_aiter_stops(sampling, records, message):
    sampling.records = records
    stops(sampling, "versions", message)
    assert not (sampling.out / "baseline").exists()


@needs_187
def test_an_engine_of_another_version_than_the_image_states_stops(sampling):
    sampling.plan["framework"]["version"] = "9.9.9"
    stops(sampling, "install", "sglang 1.0.0 is installed, the plan says 9.9.9")
    assert not sampling.ran


@pytest.mark.parametrize(
    "planned, installed, passes",
    [
        ("0.35.0", "0.35.0+rocm101", True),
        ("", "1.2", True),
        ("0.35.0", "0.35.0.post1", False),
        ("1.0", None, False),
    ],
)
def test_the_installed_engine_is_held_against_the_images_tag(planned, installed, passes):
    assert (capture.engine_of("vllm", planned, {"version": installed}) is None) is passes


def ahead_of_the_installed(sampling, monkeypatch, directory):
    """``directory`` first on the servers' and the probe's PYTHONPATH, as an image could set it."""
    from e2e_perf import runtime

    path = os.pathsep.join([str(directory), str(sampling.site)])
    image = ({"image_id": "sha256:1"}, {"PYTHONPATH": path})
    monkeypatch.setattr(runtime, "execution_identity", lambda plan: image)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([path, str(SCRIPTS)]))


@needs_187
def test_an_aiter_that_is_not_the_installed_distributions_stops(sampling, monkeypatch):
    write(sampling.root / "shadow/aiter/__init__.py", "PATCHED = True\n")
    ahead_of_the_installed(sampling, monkeypatch, sampling.root / "shadow")
    stops(sampling, "install", "is not of the amd-aiter distribution")
    assert not sampling.ran


@needs_187
def test_an_aiter_of_no_known_version_stops(sampling):
    shutil.rmtree(sampling.aiter_info)
    stops(sampling, "install", "version of the installed AITER cannot be read")
    assert not sampling.ran


def editable(sampling, monkeypatch, package="aiter"):
    """``package`` installed from a checkout, which its distribution names."""
    source = sampling.root / f"{package}-src"
    write(source / package / "__init__.py", "")
    write(source / package / "kernel.py", "CACHE = None\n")
    write(source / "hsa/kernel.co", "as built\n")
    write(source / ".gitignore", "__pycache__/\n")
    if package == "sglang":  # its parser is read from where it is imported
        shutil.copytree(sampling.site / "sglang/srt", source / "sglang/srt")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    git(source, "add", "-A")
    git(source, "commit", "-qm", package)
    info = sampling.aiter_info
    if package == "aiter":  # the commit the dependency check names is the checkout's
        sampling.checked("image", git(source, "rev-parse", "HEAD"))
    else:
        info = sampling.site / f"{package}-1.0.0.dist-info"
    shutil.rmtree(sampling.site / package)
    url = {"url": f"file://{source}", "dir_info": {"editable": True}}
    write(info / "direct_url.json", json.dumps(url))
    write(info / "RECORD", "")
    ahead_of_the_installed(sampling, monkeypatch, source)
    return source


def as_shipped(source):
    """What the SGLang image ships changed in its checkout of AITER: a module and a code object edited after the clone,
    and a cache of compiled kernels git does not ignore."""
    write(source / "aiter/kernel.py", "CACHE = ...\n")
    write(source / "hsa/kernel.co", "patched\n")
    write(source / "aiter/jit/flydsl_cache/kernel.pkl", "compiled")


@needs_187
def test_what_an_image_ships_changed_in_its_checkout_is_recorded_and_serves(sampling, monkeypatch):
    source = editable(sampling, monkeypatch)
    as_shipped(source)
    write(source / "aiter/added.py", "")
    # an import fills the caches, which are counted and not compared
    monkeypatch.setenv(
        "FAKE_INSTALL_WRITES", f"{source}/aiter/jit/flydsl_cache/other.pkl {source}/aiter/build.log"
    )
    assert sampling.run() == 0, sampling.said()["failed"]
    said = json.loads((sampling.out / "capture/manifest.json").read_text())["aiter"]["checkout"]
    before, after = said["before_install"], said["after_install"]
    assert sorted(before["tracked"]) == [" M aiter/kernel.py", " M hsa/kernel.co"]
    assert list(before["untracked_sources"]) == ["aiter/added.py"]
    for name in ("root", "tracked", "diff_sha256", "untracked_sources"):
        assert before[name] == after[name]
    assert (before["not_compared"]["files"], after["not_compared"]["files"]) == (1, 3)


@needs_187
@pytest.mark.parametrize(
    "written, what",
    [
        ("aiter/kernel.py", "changed during the install: the content of"),  # edited once more
        ("aiter/jit/core.hip", "changed during the install: aiter/jit/core.hip"),
        ("hsa/other.co", "changed during the install: hsa/other.co"),
        (".gitignore", "changed during the install:  M .gitignore"),
    ],
)
def test_an_install_that_changes_the_images_checkout_stops(sampling, monkeypatch, written, what):
    source = editable(sampling, monkeypatch)
    as_shipped(source)
    monkeypatch.setenv("FAKE_INSTALL_WRITES", f"{source}/{written}")
    stops(sampling, "install", what)
    assert not sampling.ran
    assert (
        sampling.said()["aiter"]["checkout"]["before_install"]
        != sampling.said()["aiter"]["checkout"]["after_install"]
    )


@needs_187
def test_an_images_checkout_that_git_cannot_read_stops(sampling, monkeypatch):
    source = editable(sampling, monkeypatch)
    write(source / ".git/index", "broken")
    stops(sampling, "install", "cannot be read before the install")


@needs_187
@pytest.mark.parametrize("written", [None, "sglang/kernel.py", "sglang/added.h"])
def test_the_engines_checkout_has_to_stay_as_the_image_ships_it(sampling, monkeypatch, written):
    source = editable(sampling, monkeypatch, "sglang")
    write(source / "sglang/kernel.py", "PATCHED = True\n")
    write(source / "sglang/shipped.hip", "")
    if written:
        monkeypatch.setenv("FAKE_INSTALL_WRITES", f"{source}/{written}")
        stops(sampling, "install", "the checkout of sglang changed during the install")
    else:
        assert sampling.run() == 0, sampling.said()["failed"]
    said = sampling.said()["engine_checkout"]["before_install"]
    assert (said["tracked"], list(said["untracked_sources"])) == (
        [" M sglang/kernel.py"],
        ["sglang/shipped.hip"],
    )


def held(**more):
    said = {"root": "/x", "tracked": [], "untracked_sources": {}, "diff_sha256": "0", "not_compared": {}}
    return said | more


def test_a_stack_aiter_is_in_no_changed_checkout():
    """stack.json's AITER is what its commit holds: an edit or a source file of its checkout is another AITER."""
    for checkout_of_it, what in (
        (held(tracked=[" M aiter/kernel.py"]), "has local changes:  M aiter/kernel.py"),
        (held(untracked_sources={"aiter/added.py": "1"}), "has local changes: aiter/added.py"),
        ({"root": "/x", "unreadable": "no index"}, "cannot be read: no index"),
    ):
        assert what == capture.not_clean(checkout_of_it)
        image = aiter("1.0.0", "a" * 9, file="/i/aiter/__init__.py")
        stack = aiter("1.0.0", "b" * 9, checkout=checkout_of_it)
        check = {"from": "stack", "version": "1.0.0", "commit": "b" * 40}
        wrong = capture.aiter_of(check, "stack", image, stack, "b" * 40)[1]
        assert wrong == [f"the checkout of AITER at /x/aiter/__init__.py {what}"]
    assert capture.not_clean(None) is None
    assert capture.not_clean(held(not_compared={"files": 9, "bytes": 9})) is None


def test_a_checkout_is_compared_by_what_it_holds_and_not_by_its_caches():
    assert capture.unlike_checkout(None, None) is None
    assert capture.unlike_checkout(held(), held(not_compared={"files": 9, "bytes": 9})) is None
    assert "both before and after" in capture.unlike_checkout(held(), None)
    assert "after the install: no index" in capture.unlike_checkout(held(), {"unreadable": "no index"})


def record_of(sampling):
    return hashlib.sha256((sampling.aiter_info / "RECORD").read_bytes()).hexdigest()


@needs_187
def test_the_record_recorded_of_the_image_is_held_byte_for_byte(sampling):
    record = sampling.aiter_info / "RECORD"
    record.write_bytes(record.read_bytes().replace(b"\n", b"\r\n"))  # as pip writes it
    sampling.expected["aiter_record_sha256"] = record_of(sampling)
    assert sampling.run() == 0


@needs_187
@pytest.mark.parametrize(
    "change, message",
    [
        (
            {"packages": {"amd-aiter": "1.0.0", "sglang": "1.0.0", "flydsl": "0.5.4"}},
            "flydsl 0.5.3 is installed",
        ),
        ({"packages": {"amd-aiter": "1.0.0", "sglang": "1.0.0", "torch": "9.9"}}, "torch None is installed"),
        ({"packages": {"amd-aiter": "1.0.0"}}, "expects no version of sglang"),
        ({"packages": {}}, "expects no version of amd-aiter"),
        ({"aiter_record_sha256": "0" * 64}, "RECORD is not the one recorded of this image"),
    ],
)
def test_an_installation_that_is_not_the_checked_one_stops(sampling, change, message):
    sampling.expected |= change
    stops(sampling, "install", message)
    assert not sampling.ran


@needs_187
@pytest.mark.parametrize("recorded", [False, True])
def test_an_images_aiter_without_a_commit_is_held_to_its_record(sampling, recorded):
    """As the vLLM image's wheel: neither its version nor its origin names a commit."""
    (sampling.aiter_info / "direct_url.json").unlink()
    if recorded:
        sampling.expected["aiter_record_sha256"] = record_of(sampling)
        assert sampling.run() == 0
    else:
        stops(sampling, "install", "names no commit, and no RECORD")


def departed(sampling, **change):
    """The dependency check made before the machine was asked for, as the runner leaves it beside the plan."""
    aiter = {"from": "image", "commit": AITER_COMMIT, "version": "1.0.0"} | change
    sampling.out.mkdir(exist_ok=True)
    write(sampling.out / "preflight.json", json.dumps({"stack": {"aiter": aiter}}))


@needs_187
def test_the_check_before_the_machine_is_compared_with_the_one_on_it(sampling):
    departed(sampling)
    assert sampling.run() == 0
    assert sampling.said()["departure_check"] == {"from": "image", "commit": AITER_COMMIT, "version": "1.0.0"}


@needs_187
def test_a_run_on_its_own_says_that_no_earlier_check_is_here(sampling):
    assert sampling.run() == 0
    assert sampling.said()["departure_check"] == "no dependency check from before the machine is here"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"from": "stack"}, "AITER from was stack before the machine"),
        ({"commit": "c" * 40}, "AITER commit was"),
        ({"version": "0.9"}, "AITER version was 0.9"),
        ({"commit": None}, "AITER commit was None"),
    ],
)
def test_another_check_before_the_machine_stops_before_the_install(sampling, change, message):
    departed(sampling, **change)
    stops(sampling, "preflight", message)
    assert not (sampling.out / "logs/install.log").exists()


def test_an_unreadable_earlier_check_stops(sampling):
    sampling.out.mkdir(exist_ok=True)
    write(sampling.out / "preflight.json", "{}")
    stops(sampling, "preflight", "from before the machine cannot be read")


@pytest.mark.parametrize("how", ["elsewhere", "edited", "no checkout"])
def test_a_tracelens_that_is_not_the_pinned_commit_stops(sampling, how):
    if how == "elsewhere":
        git(sampling.tracelens, "commit", "-qm", "later", "--allow-empty")
    elif how == "edited":
        write(sampling.tracelens / capture.SHAPE_TOOL, "changed\n")
    else:
        shutil.rmtree(sampling.tracelens / ".git")
    assert sampling.run() == capture.EXIT["tracelens"]
    assert not sampling.ran and not (sampling.out / "logs/install.log").exists()


@needs_187
def test_the_commit_of_tracelens_is_recorded(sampling):
    assert sampling.run() == 0
    manifest = json.loads((sampling.out / "capture/manifest.json").read_text())
    assert manifest["tracelens_commit"] == sampling.said()["tracelens_commit"] == capture.TRACELENS_COMMIT


def stand_in_vllm(root, parser):
    """A ``vllm`` whose parser holds these defaults."""
    write(
        root / "vllm/utils/argparse_utils.py",
        "from argparse import ArgumentParser as FlexibleArgumentParser\n",
    )
    write(
        root / "vllm/entrypoints/common/cli_args.py",
        f"def make_arg_parser(parser):\n{parser}    return parser\n",
    )
    for package in ("vllm", "vllm/utils", "vllm/entrypoints", "vllm/entrypoints/common"):
        write(root / package / "__init__.py", "")
    return dict(os.environ) | {"PYTHONPATH": str(root)}


def test_the_defaults_of_vllms_parser_are_read(tmp_path):
    parser = '    parser.add_argument("--max-num-seqs", type=int, default=64)\n'
    parser += '    parser.add_argument("--enable-prefix-caching", action="store_true", default=True)\n'
    parser += '    parser.add_argument("--served-model-name", nargs="+", default=None)\n'
    env = stand_in_vllm(tmp_path / "image", parser)
    defaults = capture.engine_defaults("vllm", env, tmp_path)
    assert defaults == {"max_num_seqs": 64, "enable_prefix_caching": True, "served_model_name": None}
    assert capture.engine_defaults("sglang", env, tmp_path) == {}
    command = [*VLLM, "--enable-prefix-caching"]
    command.remove("--no-enable-prefix-caching")
    assert capture.repeats_default(command, defaults) == ["max_num_seqs", "enable_prefix_caching"]
    # a server does not state these, and nothing the sampling knows of them stands for its statement
    unstated = {
        name: value for name, value in SAID.items() if name not in ("max_num_seqs", "enable_prefix_caching")
    }
    said = compared(tmp_path / "sample", unstated, unstated, unstated, command=command)
    assert said["verdict"] == "unverifiable" and "max_num_seqs" in said["unverifiable"][0]
    # the parser's defaults say why they are not stated: unproven, which the gate before serving has to allow first
    known = defaults | {"tensor_parallel_size": 1}  # the command gives that one too
    said = compared(tmp_path / "known", unstated, unstated, unstated, command=command, defaults=known)
    assert said["verdict"] == "same" and {"max_num_seqs", "enable_prefix_caching"} <= set(said["unproven"])


def test_an_option_that_spells_out_the_engines_default_stops_before_anything_serves(sampling, monkeypatch):
    monkeypatch.setattr(capture, "engine_defaults", lambda *args: {"trust_remote_code": True})
    stops(sampling, "setup", "engine's own default for trust_remote_code")
    assert sampling.ran == []


def vllm_sources(folder, flag, default):
    """The two files of a vLLM's sources that register its arguments, with one argument of this default, as text."""
    registering = "class EngineArgs:\n    @staticmethod\n    def add_cli_args(parser):\n"
    registering += f'        parser.add_argument("{flag}", default={default})\n        return parser\n'
    write(folder / "vllm/engine/arg_utils.py", registering)
    write(folder / "vllm/entrypoints/common/cli_args.py", "def make_arg_parser(parser):\n    return parser\n")
    write(folder / "vllm/__init__.py", "")
    return folder


@pytest.mark.parametrize(
    "word, written, passes",
    [("auto", '"auto"', True), ("triton", '"auto"', False), ("auto", "pick_one()", False)],
)
def test_the_gate_before_serving_and_admission_conclude_alike(tmp_path, word, written, passes):
    of_sources = pytest.importorskip("discover.engine_defaults")
    from discover import admission

    image = vllm_sources(tmp_path / "image", "--moe-backend", written)
    env = dict(os.environ) | {"PYTHONPATH": str(image)}
    proofs, refused = capture.source_proofs(["moe_backend"], {"moe_backend": [word]}, env, tmp_path)
    assert (sorted(proofs), sorted(refused)) == ((["moe_backend"], []) if passes else ([], ["moe_backend"]))
    command = ["vllm", "serve", "/m", "--moe-backend", word]
    kept = of_sources.Sources(image)
    differs, untold, unproven = admission.command_shown("vllm", command, {"model": "'/m'"}, sources=kept)
    assert (not differs and not untold) is passes, (differs, untold)
    assert [one.split("=")[0] for one in unproven] == sorted(proofs)


@pytest.mark.parametrize("in_sources, passes", [("True", True), ("False", False)])
@needs_187
def test_a_default_the_parser_and_the_sources_do_not_give_alike_stops_at_setup(
    sampling, monkeypatch, in_sources, passes
):
    pytest.importorskip("discover.engine_defaults")
    # the parser's account: the recipe's --trust-remote-code repeats a default; the image's sources give ``in_sources``
    monkeypatch.setattr(capture, "engine_defaults", lambda *args: {"trust_remote_code": True})
    vllm_sources(sampling.site, "--trust-remote-code", in_sources)
    if passes:
        assert sampling.run() == 0, sampling.said()["failed"]
        (proof,) = sampling.said()["defaults_not_stated"]
        assert proof["option"] == "trust_remote_code" and proof["value"] is True and proof["sources"]
    else:
        stops(sampling, "setup", "trust_remote_code: the command's value is not the default")
        assert sampling.ran == []


def test_a_default_that_nothing_can_be_read_for_stops_and_names_the_option(tmp_path):
    env = dict(os.environ) | {"PYTHONPATH": str(tmp_path)}  # no vllm to be found
    proofs, refused = capture.source_proofs(["moe_backend"], {"moe_backend": ["auto"]}, env, tmp_path)
    assert proofs == {} and list(refused) == ["moe_backend"] and refused["moe_backend"]


def test_defaults_that_cannot_be_read_stop_before_anything_serves(sampling, monkeypatch):
    real = capture.engine_defaults
    monkeypatch.setattr(capture, "engine_defaults", lambda framework, env, cwd: real("vllm", env, cwd))
    stops(sampling, "setup", "defaults of vLLM's parser cannot be read")
    assert not sampling.ran and not (sampling.out / "logs/install.log").exists()


@pytest.mark.parametrize(
    "word, stated_as, passes",
    [
        ("NEXTN", "EAGLE", True),
        ("eagle", "EAGLE", True),
        ("EAGLE3", "EAGLE3", True),
        ("NEXTN", "EAGLE3", False),
    ],
)
def test_sglang_states_a_speculative_algorithm_in_capitals_and_nextn_as_eagle(
    tmp_path, word, stated_as, passes
):
    command = ["python3", "-m", "sglang.launch_server", "--speculative-algorithm", word]
    said = {"model_path": "/m", "tp_size": 1, "mem_fraction_static": 0.8, "chunked_prefill_size": 4096}
    said |= {"cuda_graph_config": {"decode": [1]}, "speculative_algorithm": stated_as}
    found = compared(tmp_path, said, said, said, command=command, framework="sglang")
    assert found["verdict"] == ("same" if passes else "differing"), found


def test_arguments_are_cut_at_the_commas_outside_brackets_and_strings():
    text = "{'a': 'x, {y', 'b': [1, 2], 'c': Config(d='e)', f={'g': 1}), 'h': None} and more, after"
    assert capture.arguments_of(text) == {
        "a": "'x, {y'",
        "b": "[1, 2]",
        "c": "Config(d='e)', f={'g': 1})",
        "h": "None",
    }
    with pytest.raises(ValueError, match="cut off"):
        capture.arguments_of("{'a': [1, 2")


@needs_187
def test_a_link_in_the_profile_is_not_copied(sampling, monkeypatch, tmp_path):
    real = capture.assemble

    def linked(work, *rest):
        (work / "profile/outside").symlink_to(tmp_path)
        return real(work, *rest)

    monkeypatch.setattr(capture, "assemble", linked)
    stops(sampling, "assemble", "outside")
    assert not (sampling.out / "baseline").exists()


def test_no_time_left_stops_the_next_step(sampling):
    sampling.plan["limits_s"]["capture"] = 0.001
    stops(sampling, "preflight", "no time is left")


@needs_187
def test_a_used_directory_is_refused(sampling):
    assert sampling.run() == 0
    assert sampling.run() == capture.EXIT["setup"]


def aiter(version, commit, **more):
    said = {
        "version": version,
        "commit": commit,
        "file": "/x/aiter/__init__.py",
        "belongs": True,
        "checkout": None,
    }
    return {"amd-aiter": said | more}


def test_a_commit_that_a_version_abbreviates_is_the_checks_commit():
    """As the SGLang image ships AITER: the version says the commit in part, the dependency check in full."""
    version, short = "0.1.29.dev156+g581579ab5.d20261201", "581579ab5"
    check = {"from": "image", "version": version, "commit": "581579ab51ca26ddd4a08a6aa6aa983a78aaf276"}
    said, wrong = capture.aiter_of(check, "image", aiter(version, short), aiter(version, short), None)
    assert wrong == [] and (said["source"], said["commit"]) == ("image", short)
    for other in ("581579ac5", "5815", None):
        assert not capture.same_commit(other, check["commit"])
    built = aiter(version, "c" * 9)
    assert "is installed" in capture.aiter_of(check, "image", built, built, None)[1][0]


def test_eager_is_taken_from_the_recipe_or_the_owners_grant(tmp_path):
    grant = write(tmp_path / "grant.json", json.dumps({"arguments": {"enforce-eager": ["on"]}}))
    assert capture.eager_overrides("sglang", [], None) == {}
    assert capture.eager_overrides("vllm", ["vllm", "--enforce-eager"], None) == {}
    assert capture.eager_overrides("vllm", ["vllm"], grant) == {"enforce-eager": "on"}
    for given in (None, write(tmp_path / "none.json", "{}")):
        with pytest.raises(ValueError, match="eager server"):
            capture.eager_overrides("vllm", ["vllm"], given)


def test_the_image_file_given_is_held_against_the_planned_image(tmp_path):
    image = "name:tag@sha256:" + "d" * 64
    said = {"Id": "sha256:" + "e" * 64, "RepoDigests": [image], "Config": {"Env": []}}
    path = write(tmp_path / "execution.json", json.dumps(said))
    env = dict(os.environ) | {"AKLR_EXECUTION_FILE": str(path)}
    assert capture.execution_file(REPOSITORY, image, tmp_path, env) == path
    with pytest.raises(ValueError, match="does not match the planned digest"):
        capture.execution_file(REPOSITORY, "name@sha256:" + "f" * 64, tmp_path, env)


def stopped_at_the_launch(sampling):
    sampling.tamper = {"measure": lambda out: (out / "repetitions/2-A/server.log").unlink()}
    stops(sampling, "launch", "there is no log 2-A")
    return sampling.out / "unpassed"


@needs_187
def test_a_stopped_run_keeps_what_it_sampled_under_another_name(sampling):
    kept = stopped_at_the_launch(sampling)
    said = json.loads((kept / "stopped.json").read_text())
    assert (said["step"], said["kept"]) == ("launch", "all") and "there is no log 2-A" in said["why"]
    assert (kept / "profile/results.json").is_file() and (kept / "profile/server/server.log").is_file()
    assert (kept / "baseline/results.json").is_file()
    assert (kept / "profile/stopped_manifest.json").is_file() and not (
        kept / "profile/manifest.json"
    ).exists()
    assert not (sampling.out / "capture").exists() and not (sampling.out / "baseline").exists()
    assert sampling.run() == capture.EXIT["setup"]  # the directory is a used one


@needs_187
def test_a_run_that_passes_keeps_nothing_as_unpassed(sampling):
    assert sampling.run() == 0, sampling.said()["failed"]
    assert not (sampling.out / "unpassed").exists()


@needs_187
def test_a_stopped_run_past_the_limit_keeps_its_logs_and_results_alone(sampling, monkeypatch):
    monkeypatch.setattr(capture, "UNPASSED_LIMIT", 10)
    kept = stopped_at_the_launch(sampling)
    assert json.loads((kept / "stopped.json").read_text())["kept"] == "logs and results"
    names = {path.name for path in kept.rglob("*") if path.is_file()} - {"stopped.json"}
    assert names and all(name.endswith(".log") or name in ("result.json", "results.json") for name in names)


@pytest.mark.parametrize("gpus, kept", [(1, "logs and results"), (4, "all")])
def test_the_limit_of_what_a_stopped_run_keeps_is_per_card(tmp_path, monkeypatch, gpus, kept):
    monkeypatch.setattr(capture, "UNPASSED_LIMIT", 100)
    write(tmp_path / "work/profile/traces/one.trace.json.gz", "x" * 300)
    (tmp_path / "out").mkdir()
    capture.keep_unpassed(tmp_path / "work", tmp_path / "out", "launch", "why", gpus)
    assert json.loads((tmp_path / "out/unpassed/stopped.json").read_text())["kept"] == kept


@needs_187
def test_a_stopped_run_is_held_to_the_limit_of_its_number_of_cards(sampling, monkeypatch):
    seen, keep = [], capture.keep_unpassed
    monkeypatch.setattr(capture, "keep_unpassed", lambda *args: seen.append(args[4]) or keep(*args))
    stopped_at_the_launch(sampling)
    assert seen == [4]


@needs_187
def test_what_cannot_be_kept_changes_neither_the_reason_nor_the_code(sampling, monkeypatch):
    def full(*args):
        raise OSError("No space left on device")

    monkeypatch.setattr(capture, "keep_unpassed", full)
    stopped_at_the_launch(sampling)  # holds the step, the reason and the launch's exit code
    assert "could not be kept: No space left" in sampling.said()["warnings"][-1]


def test_what_is_kept_of_a_stopped_run_is_plain_files(tmp_path):
    write(tmp_path / "work/profile/server/server.log", "said")
    write(tmp_path / "outside", "not of the run")
    (tmp_path / "work/profile/linked").symlink_to(tmp_path / "outside")
    (tmp_path / "work/profile/folder").symlink_to(tmp_path)
    os.mkfifo(tmp_path / "work/profile/pipe")
    (tmp_path / "out").mkdir()
    capture.keep_unpassed(tmp_path / "work", tmp_path / "out", "profile", "why")
    kept = tmp_path / "out/unpassed"
    assert sorted(str(path.relative_to(kept)) for path in kept.rglob("*")) == [
        "profile",
        "profile/server",
        "profile/server/server.log",
        "stopped.json",
    ]


@pytest.mark.parametrize("start", ["profile", "baseline"])
@pytest.mark.parametrize("kind", ["link", "file", "fifo"])
def test_a_start_that_is_no_directory_of_its_own_is_left_alone(tmp_path, start, kind):
    write(tmp_path / "elsewhere/other.log", "not of the run")
    other = {"profile": "baseline", "baseline": "profile"}[start]
    write(tmp_path / "work" / other / "server.log", "said")
    top = tmp_path / "work" / start
    if kind == "link":
        top.symlink_to(tmp_path / "elsewhere")
    elif kind == "file":
        write(top, "not a directory")
    else:
        os.mkfifo(top)
    (tmp_path / "out").mkdir()
    left = capture.keep_unpassed(tmp_path / "work", tmp_path / "out", "profile", "why")
    assert left == [f"nothing of {start}/ was kept: it is not a directory of its own"]
    kept = tmp_path / "out/unpassed"
    assert sorted(path.name for path in kept.rglob("*") if path.is_file()) == ["server.log", "stopped.json"]
    assert (kept / other / "server.log").is_file()


@pytest.mark.parametrize("start", ["profile", "baseline"])
def test_no_copy_of_a_runs_files_starts_through_a_link(tmp_path, start):
    for name in ("results.json", "repetitions/1-A/server.log", "processes/process.1.json"):
        write(tmp_path / "elsewhere" / name, "not of the run")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / start).symlink_to(tmp_path / "elsewhere")
    capture.Run.keep_logs(SimpleNamespace(logs=tmp_path / "logs"), tmp_path / "work", start)
    assert not (tmp_path / "logs").exists() and not list(capture.plain_files(tmp_path / "work" / start))
    with pytest.raises(ValueError, match=f"{start} is not a directory of its own"):
        capture.copy_files(tmp_path / "work" / start, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_a_copy_of_the_logs_follows_no_link(tmp_path):
    write(tmp_path / "work/profile/server/server.log", "said")
    write(tmp_path / "outside/other.log", "not of the run")
    (tmp_path / "work/profile/linked.log").symlink_to(tmp_path / "outside/other.log")
    (tmp_path / "work/profile/folder").symlink_to(tmp_path / "outside")
    os.mkfifo(tmp_path / "work/profile/pipe.log")
    capture.Run.keep_logs(SimpleNamespace(logs=tmp_path / "logs"), tmp_path / "work", "profile")
    assert [path.name for path in (tmp_path / "logs").rglob("*") if path.is_file()] == ["server.log"]


@needs_187
def test_a_stopped_run_says_what_of_it_was_not_kept(sampling, monkeypatch):
    monkeypatch.setattr(capture, "keep_unpassed", lambda *args: ["nothing of profile/ was kept"])
    stopped_at_the_launch(sampling)
    assert sampling.said()["warnings"][-1] == "nothing of profile/ was kept"


@needs_187
def test_admission_does_not_take_what_a_stopped_run_kept(sampling):
    admission = pytest.importorskip("discover.admission", reason="admission is not in this checkout")
    stopped_at_the_launch(sampling)
    out = sampling.out
    argv = [out / "plan.json", out, out / "admission.json", "--tree", sampling.tree]
    assert admission.main([str(word) for word in argv]) != 0


@needs_187
def test_nothing_registers_what_a_stopped_run_kept(sampling):
    registry = pytest.importorskip("discover.registry", reason="the registry is not in this checkout")
    stopped_at_the_launch(sampling)
    with pytest.raises(registry.Refused):
        registry.checked(sampling.out, sampling.plan, sampling.tree)


@needs_187
def test_nothing_packs_what_a_stopped_run_kept(sampling, monkeypatch):
    evidence = REPOSITORY / "harness/automations/shepherd/scripts/discover/evidence"
    if not (evidence / "capture.py").is_file():
        pytest.skip("the evidence pack, discover/evidence, is not in this checkout")
    spec = importlib.util.spec_from_file_location("evidence_loader", evidence / "capture.py")
    loader = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, loader)
    spec.loader.exec_module(loader)
    kept = stopped_at_the_launch(sampling)
    for folder in (kept, kept / "profile"):
        with pytest.raises(loader.Unreadable, match="neither manifest.json nor capture.json"):
            loader.load(folder)


def test_every_step_that_can_stop_has_its_own_exit_code():
    assert len(set(capture.EXIT.values())) == len(capture.EXIT)
    assert not {0, 1} & set(capture.EXIT.values())
    assert verdicts.ADMISSION  # the admission that reads the sample


def on_cards(sampling, changes, more=None):
    """Say something else of the model processes of these ranks ({rank: fields}), and do ``more`` to the profile."""

    def change(out):
        for number, said in changes.items():
            path = out / f"processes/process.{PIDS[number]}.json"
            path.write_text(json.dumps(json.loads(path.read_text()) | said))
        if more:
            more(out)

    sampling.tamper["profile"] = change


def stopped_over_ranks(sampling, match):
    assert sampling.run() == capture.EXIT["versions"], sampling.said()["failed"]
    assert match in sampling.said()["failed"]["why"], sampling.said()["failed"]["why"]


def graph_log(*captured, extra=()):
    """The lines of an SGLang server that captured the graphs ``captured`` names, each with the batch sizes 1 and 2."""
    lines = [
        "[t] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8], avail mem=1.00 GB",
        "[t] Capture target prefill CUDA graph end. elapsed=1.00 s, avail mem=1.00 GB.",
    ]
    for what in captured:
        # the target's sizes are said at the end, a draft's at the beginning
        begin, end = ("", "bs=[1, 2], ") if what.startswith("target ") else (", bs=[1, 2]", "")
        lines.append(f"[t] Capture {what} CUDA graph begin. backend=full{begin}, avail mem=1.00 GB")
        lines.append(f"[t] Capture {what} CUDA graph end. {end}elapsed=1.00 s, avail mem=1.00 GB.")
    return [*lines, *extra]


def said_graphs(backend="full", **said):
    """The statement of an SGLang server's arguments, as far as its graphs go."""
    held = {"cuda_graph_config": {"decode": {"backend": backend, "bs": [1, 2]}}} | said
    return f"[t] server_args={held!r}"


def graph_profile(root, names, log, refused=(), arguments=None, unchecked=None):
    listed = [{"file": f"traces/graph_capture_profile/{name}_rank0.json.gz"} for name in names]
    moved = [{"file": f"{name}_rank0.json.gz"} for name in refused]
    write(
        root / "manifest.json", json.dumps({"graph_captures": listed, "capture_stacks": {"refused": moved}})
    )
    stated = said_graphs() if arguments is None else arguments
    write(root / "server/server.log", "\n".join([stated, *log]) + "\n")
    return capture.unlike_graphs(root, unchecked)


SPECULATIVE = ("target verify", "draft decode", "draft extend")
RUNNERS = ("DecodeCudaGraphRunner", "EAGLEDraftCudaGraphRunner", "EAGLEDraftExtendCudaGraphRunner")
WHOLE = [f"{runner}_bs_{size}" for runner in RUNNERS for size in (1, 2)]


def test_the_graphs_a_server_says_it_captured_are_all_there(tmp_path):
    assert graph_profile(tmp_path, WHOLE, graph_log(*SPECULATIVE)) == []
    plain = ["DecodeCudaGraphRunner_bs_1", "DecodeCudaGraphRunner_bs_2"]
    assert graph_profile(tmp_path, plain, graph_log("target decode")) == []


@pytest.mark.parametrize("what, runner", list(zip(SPECULATIVE, RUNNERS)))
def test_a_whole_kind_of_graph_that_is_not_there_is_found(tmp_path, what, runner):
    names = [name for name in WHOLE if not name.startswith(runner + "_")]
    (wrong,) = graph_profile(tmp_path, names, graph_log(*SPECULATIVE))
    assert f"the {what} graphs" in wrong and "no trace of one" in wrong


def test_a_batch_size_that_is_not_there_is_found_unless_the_profile_moved_it_aside(tmp_path):
    lacked = "EAGLEDraftCudaGraphRunner_bs_2"
    names = [name for name in WHOLE if name != lacked]
    (wrong,) = graph_profile(tmp_path, names, graph_log(*SPECULATIVE))
    assert "draft decode" in wrong and "[2]" in wrong
    assert graph_profile(tmp_path, names, graph_log(*SPECULATIVE), refused=[lacked]) == []


def test_a_kind_all_of_which_was_moved_aside_is_lacked(tmp_path):
    moved = [name for name in WHOLE if name.startswith("EAGLEDraftExtend")]
    names = [name for name in WHOLE if name not in moved]
    (wrong,) = graph_profile(tmp_path, names, graph_log(*SPECULATIVE), refused=moved)
    assert "draft extend" in wrong


def test_each_of_the_two_decode_graphs_has_to_be_there(tmp_path):
    dual = graph_log(
        "target verify", extra=["[t] [dense-decode] DSA dual-graph enabled: capturing dense + sparse"]
    )
    both = [f"DecodeCudaGraphRunner_bs_{size}_{kind}" for size in (1, 2) for kind in ("dense", "sparse")]
    assert graph_profile(tmp_path, both, dual) == []
    (wrong,) = graph_profile(tmp_path, [name for name in both if "sparse" not in name], dual)
    assert "sparse target verify" in wrong and "[1, 2]" in wrong


@pytest.mark.parametrize(
    "names, log, match",
    [
        ([*WHOLE, "DecodeCudaGraphRunner_bs_3"], graph_log(*SPECULATIVE), "the server does not name"),
        (WHOLE, ["[t] ready"], "says nothing of the graphs"),
        (WHOLE, graph_log(*SPECULATIVE, "tree draft"), "does not know"),
        (WHOLE, graph_log(*SPECULATIVE)[:-1], "does not say it ended"),
    ],
)
def test_graph_traces_that_cannot_be_held_to_the_server_are_said(tmp_path, names, log, match):
    wrong = graph_profile(tmp_path, names, log)
    assert any(match in one for one in wrong), wrong


@pytest.mark.parametrize(
    "arguments",
    [
        said_graphs("disabled"),
        said_graphs(disable_decode_cuda_graph=True),
        said_graphs(disable_cuda_graph=True),
    ],
)
def test_a_server_that_replays_no_graph_owes_none(tmp_path, arguments):
    assert graph_profile(tmp_path, [], ["[t] ready"], arguments=arguments) == []


def test_a_server_that_replays_graphs_owes_traces_whatever_its_log_says(tmp_path):
    (wrong,) = graph_profile(tmp_path, [], ["[t] ready"])
    assert "holds no trace of the capture of one" in wrong


@pytest.mark.parametrize(
    "arguments, match",
    [
        ("[t] ready", "does not say the server's arguments"),
        ("[t] server_args={'tp_size': 1}", "do not say whether it captures graphs"),
        (said_graphs().replace("'backend'", "'engine'"), "do not say whether it captures graphs"),
    ],
)
def test_arguments_that_do_not_say_whether_graphs_are_captured_are_refused(tmp_path, arguments, match):
    (wrong,) = graph_profile(tmp_path, WHOLE, graph_log(*SPECULATIVE), arguments=arguments)
    assert match in wrong


@pytest.mark.parametrize(
    "what, said",
    [
        ("frozen-kv mtp draft", "Capture Frozen-KV MTP draft cuda graph"),
        ("draft extend", "Capture single-CG draft extend"),
    ],
)
def test_a_kind_said_in_other_words_of_the_engine_is_held_too(tmp_path, what, said):
    target = ["DecodeCudaGraphRunner_bs_1", "DecodeCudaGraphRunner_bs_2"]
    log = graph_log("target verify", extra=[f"[t] {said} begin.", f"[t] {said} end."])
    wrong = graph_profile(tmp_path, target, log)
    assert any(f"captured the {what} graphs" in one and "no trace of one" in one for one in wrong), wrong


@pytest.mark.parametrize(
    "said",
    [("Capture draft extend CUDA graph", " step=1,"), ("Capture single-CG draft extend", "")],
)
def test_a_draft_extend_that_lists_no_batch_size_is_held_to_its_traces(tmp_path, said):
    kind, step = said
    log = [f"[t] {kind} begin.{step} avail mem=1.00 GB", f"[t] {kind} end.{step} elapsed=1.00 s"]
    extend = ["MultiLayerEagleDraftExtendCudaGraphRunner_bs_1"]
    assert graph_profile(tmp_path, extend, log) == []
    (wrong,) = graph_profile(tmp_path, ["DecodeCudaGraphRunner_bs_1"], log)
    assert "the draft extend graphs" in wrong and "no trace of one" in wrong


@pytest.mark.parametrize("other", ["draft decode", "draft verify"])
@pytest.mark.parametrize(
    "said",
    [("Capture draft extend CUDA graph", " step=1,"), ("Capture single-CG draft extend", "")],
)
def test_a_draft_extend_is_held_to_the_batch_sizes_the_draft_drafts_at(tmp_path, said, other):
    kind, step = said
    lines = [f"[t] {kind} begin.{step} avail mem=1.00 GB", f"[t] {kind} end.{step} elapsed=1.00 s"]
    log = graph_log(other, extra=lines)
    draft = [f"EAGLEDraftCudaGraphRunner_bs_{size}" for size in (1, 2)]
    extend = [f"MultiLayerEagleDraftExtendCudaGraphRunner_bs_{size}" for size in (1, 2)]
    assert graph_profile(tmp_path, draft + extend, log) == []
    (wrong,) = graph_profile(tmp_path, draft + extend[:1], log)
    assert "draft extend graphs" in wrong and "[2]" in wrong
    assert graph_profile(tmp_path, draft + extend[:1], log, refused=extend[1:]) == []


def test_graphs_no_line_gives_the_batch_sizes_of_are_said_to_be_unchecked(tmp_path):
    lines = [
        "[t] Capture single-CG draft extend begin. avail mem=1.00 GB",
        "[t] Capture single-CG draft extend end.",
    ]
    extend = ["MultiLayerEagleDraftExtendCudaGraphRunner_bs_1"]
    target = [f"DecodeCudaGraphRunner_bs_{size}" for size in (1, 2)]
    unchecked = []
    assert (
        graph_profile(tmp_path, target + extend, graph_log("target verify", extra=lines), unchecked=unchecked)
        == []
    )
    assert unchecked == [
        "the batch sizes of the draft extend graphs are not checked: the server's log lists none"
    ]
    draft = [f"EAGLEDraftCudaGraphRunner_bs_{size}" for size in (1, 2)]
    log = graph_log("target verify", "draft decode", extra=lines)
    unchecked = []
    assert graph_profile(tmp_path, target + draft + extend, log, unchecked=unchecked) != []
    assert unchecked == []  # the draft's sizes are listed: the extend is held to them


def test_the_traces_names_say_there_are_two_graphs_where_the_log_does_not(tmp_path):
    dense = [f"DecodeCudaGraphRunner_bs_{size}_dense" for size in (1, 2)]
    (wrong,) = graph_profile(tmp_path, dense, graph_log("target verify"))
    assert "sparse target verify" in wrong and "[1, 2]" in wrong


@pytest.mark.parametrize("listed", ["bs=(1, 2)", "batch_sizes=[1, 2]", "bs=[1, 2, ...]", "bs=[]"])
def test_batch_sizes_that_cannot_be_read_are_refused(tmp_path, listed):
    log = [line.replace("bs=[1, 2]", listed) for line in graph_log("target verify")]
    wrong = graph_profile(tmp_path, ["DecodeCudaGraphRunner_bs_1"], log)
    assert any("batch sizes of the target verify graphs cannot be read" in one for one in wrong), wrong


@needs_187
def test_a_profile_without_a_graph_its_server_captured_stops_before_the_baseline(sampling):
    def lose(out):
        manifest = json.loads((out / "manifest.json").read_text())
        (out / "manifest.json").write_text(json.dumps(manifest | {"graph_captures": []}))

    sampling.tamper["profile"] = lose
    assert sampling.run() == capture.EXIT["versions"], sampling.said()["failed"]
    assert "the target decode graphs" in sampling.said()["failed"]["why"]
    assert "measure" not in [command for command, *_ in sampling.ran]


def without_process(out, rank):
    (out / f"processes/process.{PIDS[rank]}.json").unlink()


def another_record(out, pid=15, **said):
    """A further process's record, made from that of rank 1."""
    held = json.loads((out / f"processes/process.{PIDS[1]}.json").read_text())
    write(out / f"processes/process.{pid}.json", json.dumps(held | {"pid": pid} | said))


NOT_EACH = "not 4 different cards"


@needs_187
@pytest.mark.parametrize(
    "changes, why",
    [
        ({1: {"cards": []}}, "a model process that holds 0 cards"),
        ({1: {"cards": None, "unread": {"cards": "no CUDA"}}}, "({'cards': 'no CUDA'})"),
        ({1: {"rank": 0}}, "ranks {11: 0, 12: 0, 13: 2, 14: 3}: not 0..3"),
        ({1: {"rank": None, "unread": {"rank": "no group"}}}, "({'rank': 'no group'})"),
        ({0: {"world_size": 2}, 1: {"world_size": 1}}, "pid 12: a world of 1 and 1 replicas, on 4 cards"),
        ({0: {"cards": ["uuid-0", "uuid-1"]}}, "holds 2 cards: ['uuid-0', 'uuid-1']"),
        ({1: {"cards": ["uuid-0"]}}, "{11: ['uuid-0'], 12: ['uuid-0'], 13: ['uuid-2'], 14: ['uuid-3']}"),
        # a plan of four cards served as two replicas of two: the ranks repeat, whatever the server states
        (
            {n: {"rank": n % 2, "world_size": 2} for n in range(4)},
            "a world of 2 and 1 replicas, on 4 cards",
        ),
        ({1: {"model_process": False}}, NOT_EACH),
    ],
)
def test_on_several_cards_each_card_and_rank_is_one_model_process(sampling, changes, why):
    on_cards(sampling, changes)
    stopped_over_ranks(sampling, why)


@needs_187
@pytest.mark.parametrize(
    "more, why",
    [
        (lambda out: without_process(out, 1), NOT_EACH),
        (lambda out: [without_process(out, rank) for rank in (1, 2, 3)], NOT_EACH),
        (lambda out: another_record(out, cards=["uuid-9"]), NOT_EACH),
    ],
)
def test_on_several_cards_a_process_record_too_few_or_too_many_stops(sampling, more, why):
    on_cards(sampling, {}, more)
    stopped_over_ranks(sampling, why)


@needs_187
def test_a_plan_of_eight_cards_that_left_the_record_of_one_process_stops(sampling, monkeypatch):
    resolve = capture.resolve

    def eight(tree, plan, env):
        said = resolve(tree, plan, env)
        said["recipe"]["gpus"] = 8
        return said

    def alone(out):
        for rank in (1, 2, 3):
            without_process(out, rank)
            (out / f"route_attrs/route_attrs.{PIDS[rank]}.json").unlink()

    monkeypatch.setattr(capture, "resolve", eight)
    monkeypatch.setattr(capture, "gpu_count", lambda env, cwd: 8)
    sampling.plan["gpus"] = 8
    on_cards(sampling, {0: {"world_size": 8}}, alone)  # the one record is right as far as it goes
    stopped_over_ranks(sampling, "not 8 different cards")


@needs_187
def test_records_of_processes_that_ran_no_model_and_of_the_preflight_count_for_nothing(sampling):
    def more(out):
        another_record(out, 15, model_process=False, rank=None, world_size=None, cards=[])
        another_record(out, 16, model_process=False, cards=None)
        again = [{"pid": PIDS[n], "model_process": True, "rank": n} for n in range(2)]
        write(out / "server/preflight/runtime_check.json", json.dumps({"processes": again}))

    on_cards(sampling, {}, more)
    assert sampling.run() == 0, sampling.said()["failed"]
    said = sampling.said()["model_processes"]
    assert [one["pid"] for one in said] == list(PIDS)
    assert said[2] == {"pid": 13, "rank": 2, "world_size": 4, "cards": ["uuid-2"], "unread": {}}


def graph_of(out, rank):
    manifest = json.loads((out / "manifest.json").read_text())
    return next(out / one["file"] for one in manifest["graph_captures"] if f"_rank{rank}." in one["file"])


def trace_of(out, rank):
    return next(out.glob(f"traces/decode-TP-{rank}[.-]*trace.json.gz"))


def unlisted(out, file):
    manifest = json.loads((out / "manifest.json").read_text())
    name = str(file.relative_to(out))
    for key in ("traces", "graph_captures"):
        manifest[key] = [one for one in manifest[key] if one["file"] != name]
    (out / "manifest.json").write_text(json.dumps(manifest))


def one_trace_more(out):
    """A further trace in the decode window, of a process without a record."""
    manifest = json.loads((out / "manifest.json").read_text())
    file = out / "traces/decode-TP-9.trace.json.gz"
    file.write_bytes(trace_of(out, 0).read_bytes())
    of_rank(file, 0, pid=99)
    listed = next(one for one in manifest["traces"] if one["phase"] == "decode")
    manifest["traces"].append(listed | {"file": str(file.relative_to(out))})
    (out / "manifest.json").write_text(json.dumps(manifest))


def route(out, of, **said):
    path = out / f"route_attrs/route_attrs.{PIDS[of]}.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | said))


def swapped(out):
    of_rank(trace_of(out, 0), 1, pid=PIDS[0])
    of_rank(trace_of(out, 1), 0, pid=PIDS[1])


@needs_187
@pytest.mark.parametrize(
    "change, why",
    [
        (lambda out: unlisted(out, trace_of(out, 2)), "the decode window: not one trace of each"),
        (lambda out: of_rank(trace_of(out, 2), 1), "without [(13, 2, 4)], beyond them [(12, 1, 4)]"),
        (one_trace_more, "beyond them [(99, 0, 4)]"),
        (swapped, "without [(11, 0, 4), (12, 1, 4)], beyond them [(11, 1, 4), (12, 0, 4)]"),
        # the file's name and the manifest say rank 1, the trace itself says 0
        (lambda out: of_rank(trace_of(out, 1), 0, pid=PIDS[1]), "beyond them [(12, 0, 4)]"),
        (lambda out: of_rank(trace_of(out, 1), 1, world=8), "beyond them [(12, 1, 8)]"),
        (lambda out: unlisted(out, graph_of(out, 3)), "the graph "),
        (lambda out: of_rank(graph_of(out, 3), 0), "without [(14, 3, 4)], beyond them [(11, 0, 4)]"),
        (lambda out: (out / "route_attrs/route_attrs.14.json").unlink(), "route records of the pids"),
        (lambda out: route(out, 1, pid=11), "route records of the pids"),
        (lambda out: [route(out, 0, rank=1), route(out, 1, rank=0)], "pid 11 says rank 1, its process"),
        (
            lambda out: trace_of(out, 0).write_bytes(gzip.compress(b'{"traceEvents": []}')),
            "does not say which",
        ),
    ],
)
def test_on_several_cards_each_trace_and_route_record_is_of_its_process(sampling, change, why):
    sampling.tamper["profile"] = change
    stopped_over_ranks(sampling, why)


@needs_187
def test_a_route_record_of_a_process_that_ran_no_model_does_not_stop_the_run(sampling):
    sampling.tamper["profile"] = lambda out: write(
        out / "route_attrs/route_attrs.99.json",
        json.dumps({"schema": "route-attrs/1", "routes": [], "pid": 99}),
    )
    assert sampling.run() == 0, sampling.said()["failed"]


@needs_187
def test_a_route_record_that_states_no_rank_is_matched_by_its_pid(sampling):
    sampling.tamper["profile"] = lambda out: route(out, 1, rank=None)
    assert sampling.run() == 0, sampling.said()["failed"]


@needs_187
def test_a_server_that_states_data_parallel_replicas_stops_the_run(sampling):
    def replicas(out):
        log = out / "server/server.log"
        log.write_text(log.read_text().replace("'tp_size': 4", "'tp_size': 4, 'dp_size': 2"))
        assert "'dp_size': 2" in log.read_text()

    on_cards(sampling, {n: {"rank": n % 2, "world_size": 2} for n in range(4)}, replicas)
    stopped_over_ranks(sampling, "the server states 2 data-parallel replicas")


def process_said(pid, rank, card, **more):
    said = {"pid": pid, "model_process": True, "rank": rank, "world_size": 2, "cards": [card]}
    return said | {"unread": {}} | more


@pytest.mark.parametrize(
    "records, why",
    [
        # any two of a machine's cards, and whatever each process numbers them
        ([process_said(1, 0, "u3"), process_said(2, 1, "u5")], None),
        ([process_said(1, 0, "u0"), process_said(1, 0, "u0"), process_said(2, 1, "u1")], None),
        ([process_said(1, 0, "u0"), process_said(1, 1, "u0"), process_said(2, 1, "u1")], "that differ"),
        ([process_said(1, 0, "u0"), process_said(2, 0, "u1")], "ranks {1: 0, 2: 0}"),
        ([process_said(1, 0, "u0")], "not 2 different cards"),
        ([], "not 2 different cards"),
        ([process_said(1, 0, ""), process_said(2, 1, "u1")], "pid 1: cards [''] do not name each card"),
        ([process_said(1, 0, "u0"), process_said(2, 1, None)], "pid 2: cards [None] do not name each card"),
    ],
)
def test_what_the_model_processes_of_two_cards_have_to_say(records, why):
    ranks, wrong = capture.ranks_of(records, 2, 1)
    if why is None:
        assert (ranks, wrong) == ({1: 0, 2: 1}, [])
    else:
        assert why in "; ".join(wrong), wrong


def vllm_profile(out, windows):
    """A vLLM profile of two cards: traces listed by window, a route record of each process."""
    listed = []
    for name, ranks in windows.items():
        phase, kind = name.split("-")
        traces = []
        for number, rank in enumerate(ranks):
            file = out / f"traces/{name}_{number}.pt.trace.json.gz"
            write(file, "")
            file.write_bytes(gzip.compress(b""))
            of_rank(file, rank, world=2)
            traces.append({"file": str(file.relative_to(out))})
        listed.append({"window": name, "phase": phase, "kind": kind, "traces": traces})
    write(out / "manifest.json", json.dumps({"windows": listed}))
    for rank in range(2):
        write(out / f"route_attrs/route_attrs.{PIDS[rank]}.json", json.dumps({"pid": PIDS[rank]}))
    return {PIDS[rank]: rank for rank in range(2)}


@pytest.mark.parametrize("missing", [None, "decode-timed", "decode-stacks", "prefill-stacks"])
def test_timed_and_stack_windows_are_each_held_to_the_ranks(tmp_path, missing):
    names = ("decode-timed", "decode-stacks", "prefill-timed", "prefill-stacks")
    ranks = vllm_profile(tmp_path, {name: [0] if name == missing else [0, 1] for name in names})
    wrong = capture.unlike_ranks(tmp_path, ranks, 2)
    if missing is None:
        assert wrong == []
    else:
        assert len(wrong) == 1 and wrong[0].startswith(f"the {missing} window"), wrong


def test_a_window_without_any_trace_is_not_passed_over(tmp_path):
    ranks = vllm_profile(tmp_path, {"decode-timed": [0, 1], "decode-stacks": []})
    assert capture.unlike_ranks(tmp_path, ranks, 2)[0].startswith("the decode-stacks window")


def test_a_route_record_of_a_process_that_ran_no_model_is_not_read(tmp_path):
    ranks = vllm_profile(tmp_path, {"decode-timed": [0, 1]})
    # a process of the server that asks a route without running the model: the engine's main process
    write(tmp_path / "route_attrs/route_attrs.99.json", json.dumps({"pid": 99, "rank": 7}))
    assert capture.unlike_ranks(tmp_path, ranks, 2) == []
    # and it does not stand in for a model process whose record is not there
    (tmp_path / f"route_attrs/route_attrs.{PIDS[1]}.json").unlink()
    assert capture.unlike_ranks(tmp_path, ranks, 2) == [
        f"route records of the pids [{PIDS[0]}], not one of each model process [{PIDS[0]}, {PIDS[1]}]"
    ]


def test_a_trace_of_another_world_is_not_one_of_these_processes(tmp_path):
    ranks = vllm_profile(tmp_path, {"decode-timed": [0, 1]})
    of_rank(tmp_path / "traces/decode-timed_1.pt.trace.json.gz", 1, world=8)
    (wrong,) = capture.unlike_ranks(tmp_path, ranks, 2)
    assert f"without [({PIDS[1]}, 1, 2)], beyond them [({PIDS[1]}, 1, 8)]" in wrong


@needs_187
@pytest.mark.parametrize("option", [["--dp", "2"], ["--data-parallel-size", "2"], ["--dp-size=4"]])
def test_a_plan_with_data_parallel_replicas_is_not_sampled(sampling, monkeypatch, option):
    resolve = capture.resolve

    def replicas(tree, plan, env):
        said = resolve(tree, plan, env)
        said["recipe"]["launch"]["command"] += option
        sampling.parser_of(said["recipe"]["launch"]["command"])
        return said

    monkeypatch.setattr(capture, "resolve", replicas)
    assert sampling.run() == capture.EXIT["setup"]
    assert "data-parallel replicas or pipeline stages is not sampled" in sampling.said()["failed"]["why"]
    assert not sampling.ran


@needs_187
def test_one_card_is_sampled_with_records_that_say_no_rank_or_card(sampling, monkeypatch):
    resolve = capture.resolve

    def one(tree, plan, env):
        said = resolve(tree, plan, env)
        said["recipe"]["gpus"] = 1
        return said

    monkeypatch.setattr(capture, "resolve", one)
    monkeypatch.setattr(capture, "gpu_count", lambda env, cwd: 1)
    sampling.plan["gpus"] = 1
    sampling.records = {name: None for name in ("rank", "world_size", "cards")}
    assert sampling.run() == 0, sampling.said()["failed"]
    assert sampling.said()["model_processes"][0]["cards"] is None


@needs_187
def test_a_plan_that_names_no_number_of_cards_stops_with_its_own_code(sampling):
    del sampling.plan["gpus"]
    assert sampling.run() == capture.EXIT["setup"]
    assert "'gpus'" in sampling.said()["failed"]["why"]


@pytest.mark.parametrize(
    "command, options, replicated",
    [
        (["serve", "--data-parallel-size", "2"], None, True),
        (["serve", "-dp", "2"], None, True),
        (["serve", "-dp=2"], None, True),
        (["serve", "-dp", "1", "--data_parallel_size=1"], None, False),
        (["serve", "--tensor-parallel-size", "8"], None, False),
        (["serve", "--pipeline-parallel-size", "2"], None, False),  # vLLM captures no graph
        (["serve", "--dp", "2"], {"--dp": ["dp_size", None], "--dp-size": ["dp_size", None]}, True),
        (["serve", "--dp-s", "1"], {"--dp-size": ["dp_size", None]}, False),
        (["serve", "--pp", "2"], {"--pp": ["pp_size", None], "--pp-size": ["pp_size", None]}, True),
    ],
)
def test_what_a_several_card_sample_cannot_hold_apart(command, options, replicated):
    assert capture.replicated(command, options) is replicated


def test_a_trace_says_its_process_wherever_the_events_begin(tmp_path):
    event = {"ph": "X", "cat": "cpu_op", "name": 'a "quoted" {name}', "pid": 41, "tid": 41}
    kernel = {"ph": "X", "cat": "kernel", "name": "k", "pid": 2}
    # as Kineto writes it for a process in several groups: objects stand before the rank is said
    info = {"backend": "nccl", "pg_config": [{"ranks": [0, 5]}], "rank": 5, "world_size": 8}
    said = {"distributedInfo": info, "pad": "x" * (3 << 20)}
    file = tmp_path / "one.trace.json.gz"
    file.write_bytes(gzip.compress(json.dumps(said | {"traceEvents": [kernel, event]}).encode()))
    assert capture.trace_process(file) == (41, 5, 8)
    # the operators of a second process, far behind the first one's
    other = said | {"traceEvents": [event, {**event, "name": "x" * (3 << 20)}, {**event, "pid": 42}]}
    file.write_bytes(gzip.compress(json.dumps(other).encode()))
    with pytest.raises(ValueError, match="holds the CPU operators of 2 processes: 41, 42"):
        capture.trace_process(file)
    file.write_bytes(gzip.compress(json.dumps({"traceEvents": [kernel, event]}).encode()))
    with pytest.raises(ValueError, match="does not say which process"):
        capture.trace_process(file)


READ_BYTES = 1 << 20  # what trace_process takes of a trace at a time
TRACE_OPERATOR = '{"ph": "X", "cat": "cpu_op", "name": "aten::add", "pid": 4224, "tid": 1}'
TRACE_HEAD = '{"distributedInfo": {"rank": 0, "world_size": 1}, "traceEvents": [\n'


@pytest.mark.parametrize("digits", [1, 2, 3, 4])
def test_a_read_that_ends_inside_a_pid_does_not_make_a_second_process(tmp_path, digits):
    into = TRACE_OPERATOR.index("4224") + digits  # of the first operator, what the first read holds
    text = (
        TRACE_HEAD
        + " " * (READ_BYTES - len(TRACE_HEAD) - into)
        + TRACE_OPERATOR
        + ",\n"
        + TRACE_OPERATOR
        + "\n]}"
    )
    assert text[:READ_BYTES].endswith("4224"[:digits])
    file = tmp_path / "one.trace.json"
    file.write_text(text)
    assert capture.trace_process(file) == (4224, 0, 1)


def test_the_digits_a_trace_ends_on_are_no_pid(tmp_path):
    file = tmp_path / "cut.trace.json"  # cut off inside the pid of its second operator
    file.write_text(TRACE_HEAD + TRACE_OPERATOR + ",\n" + TRACE_OPERATOR[: TRACE_OPERATOR.index("4224") + 2])
    assert capture.trace_process(file) == (4224, 0, 1)


def test_the_rank_is_read_where_a_read_ends_just_before_it(tmp_path):
    head, key = '{"pad": "', '", "distributedInfo":'
    text = head + "x" * (READ_BYTES - len(head) - len(key) - 2) + key + " " * 8
    text += '{"rank": 1, "world_size": 2}, "traceEvents": [' + TRACE_OPERATOR + "]}"
    assert text[:READ_BYTES].endswith(":  ")
    file = tmp_path / "one.trace.json"
    file.write_text(text)
    assert capture.trace_process(file) == (4224, 1, 2)


@pytest.mark.parametrize("damage", ["cut off", "overwritten"])
def test_a_trace_that_does_not_unpack_is_named(tmp_path, damage):
    whole = gzip.compress((TRACE_HEAD + TRACE_OPERATOR + "]}").encode())
    broken = {"cut off": whole[: len(whole) // 2], "overwritten": whole[:10] + b"\xff" * (len(whole) - 10)}
    file = tmp_path / "one.trace.json.gz"
    file.write_bytes(broken[damage])
    # what the sample catches, so that it stops in order and keeps what it has
    with pytest.raises(ValueError, match="one.trace.json.gz does not unpack"):
        capture.trace_process(file)


# a tree's jit_cache.py as far as a sampling asks it: what this run is, and where an entry says otherwise
SAME_BUILD = """
def here(aiter_commit=None, image=None):
    build = {"hipcc": "AMD clang version 1", "python": "3.12", "torch": "2.0", "rocm": "1"}
    return build | {"aiter_commit": aiter_commit, "image": image}


def other_build(label, identity):
    return [f"another {name}" for name, value in identity.items() if label.get(name) not in (None, value)]
"""


@pytest.fixture
def warming(sampling, tmp_path):
    """A sampling with a store, whose profiled server compiles one library into the cache it was given."""
    write(sampling.tree / "benchmarks/workload/jit_cache.py", SAME_BUILD)
    git(sampling.tree, "add", "-A")
    git(sampling.tree, "commit", "-qm", "compare builds")
    sampling.plan["commit"] = git(sampling.tree, "rev-parse", "HEAD")
    triton = "Metadata-Version: 2.1\nName: triton\nVersion: 3.8.0\n"
    write(sampling.site / "triton-3.8.0.dist-info/METADATA", triton)
    sampling.warm = tmp_path / "store"
    serving = sampling._call

    def building(real, argv, log, env, cwd, seconds):
        if argv[1:5] == ["-B", "-m", "workload", "profile"]:
            write(Path(env["TRITON_CACHE_DIR"]).parent / "aklr-kernels/hip/aklr_hip_0/0/built", "")
        return serving(real, argv, log, env, cwd, seconds)

    sampling._call = building
    return sampling


@needs_187
def test_what_a_run_built_is_restored_to_the_next(warming, tmp_path):
    assert warming.run() == 0
    first = warming.said()["warm_cache"]
    assert first["used"] is None and first["saved"]["entries"]["aklr-kernels/hip"] == 1
    manifest = json.loads((warming.warm / first["saved"]["entry"] / "manifest.json").read_text())
    assert manifest["aiter_source"] == "image"
    warming.out = tmp_path / "again"
    assert warming.run() == 0
    second = warming.said()["warm_cache"]
    assert second["used"] == first["saved"]["entry"] and second["restored"]["aklr-kernels/hip"] == 1
    sample = json.loads((warming.out / "capture/manifest.json").read_text())["warm_cache"]
    assert (sample["used"], sample["built"]["aklr-kernels/hip"]) == (second["used"], 0)
    assert second["not_saved"] == "nothing was built that was not restored"


@needs_187
def test_a_run_that_stops_still_saves_what_was_built(warming):
    warming.fail = "measure"
    stops(warming, "baseline", "exit code 1")
    assert warming.said()["warm_cache"]["saved"]["entries"]["aklr-kernels/hip"] == 1


DISPATCH = {"AKLR_TRACE", "AKLR_EXPORT", "AKLR_EXPORT_DIR"}


def started(monkeypatch):
    """(its log, its AKLR variables) of each server a run starts."""
    from e2e_perf import runtime

    seen, real = [], runtime.start_server

    def start_server(command, env, log, cwd=None):
        seen.append((Path(log), {name: value for name, value in env.items() if name.startswith("AKLR_")}))
        return real(command, env, log, cwd)

    monkeypatch.setattr(runtime, "start_server", start_server)
    return seen


def said_of(reason):
    result = "served" if reason == "-" else "fallback"
    return (
        f"[aklr op] pid=7 contract=moe@1.0 scenario=moe point=n=8 result={result} kernel=- reason={reason}\n"
    )


def dispatching(sampling, profiled="-", timed="-", records="{}\n"):
    """Both servers log one dispatch, with the reason given (None: no line), and the profiled one writes ``records``."""
    sampling.asked = ["--dispatch-records"]

    def say(log, reason):
        if reason is not None:
            with open(log, "a") as lines:
                lines.write(said_of(reason))

    def of_the_profiled(out):
        say(out / "server/server.log", profiled)
        write(out / "call_records/calls.pid7.run.jsonl", records)

    def of_the_timed(out):
        for log in out.glob("repetitions/*/server.log"):
            say(log, timed)

    sampling.tamper = {"profile": of_the_profiled, "measure": of_the_timed}


def recorded(sampling):
    return json.loads((sampling.out / "capture/manifest.json").read_text())["dispatch_records"]


@needs_187
def test_no_server_logs_or_keeps_its_dispatches_unless_asked(sampling, monkeypatch):
    seen = started(monkeypatch)
    assert sampling.run() == 0
    assert len(seen) == 3  # the profiled server and two timed ones
    assert not any(DISPATCH & set(env) for _, env in seen)
    assert not {"--trace-dispatch", "--call-records"} & {
        word for _, words, _ in sampling.ran for word in words
    }
    assert recorded(sampling) == {"on": False}
    assert "extra_env" not in json.loads((sampling.out / "capture/results.json").read_text())


@needs_187
def test_both_servers_log_their_dispatches_and_the_profiled_one_alone_keeps_them(sampling, monkeypatch):
    seen = started(monkeypatch)
    dispatching(sampling)
    assert sampling.run() == 0
    (first, profiled), *timed = seen
    assert (profiled["AKLR_TRACE"], profiled["AKLR_EXPORT"]) == ("op", "1")
    assert Path(profiled["AKLR_EXPORT_DIR"]) == first.parents[1] / "call_records"
    assert [sorted(DISPATCH & set(env)) for _, env in timed] == [["AKLR_TRACE"]] * 2
    assert recorded(sampling) == {"on": True, "compared": "same", "distinct": 1, "records": "call_records"}
    assert (sampling.out / "capture/call_records/calls.pid7.run.jsonl").read_text() == "{}\n"
    assert sampling.said()["warnings"] == []


@needs_187
def test_records_of_a_server_that_dispatches_otherwise_are_not_the_samples(sampling):
    dispatching(sampling, profiled="no_workload")
    assert sampling.run() == 0  # the rest of the sample is judged as before
    said = recorded(sampling)
    assert said["compared"] == "differs" and "records" not in said
    assert said["only_profiled"] == ["moe@1.0 moe fallback no_workload"]
    assert said["only_timed"] == ["moe@1.0 moe served -"]
    assert not (sampling.out / "capture/call_records").exists()
    assert (sampling.out / "logs/call_records_not_the_services/calls.pid7.run.jsonl").is_file()
    assert "were not held to the timed server" in sampling.said()["warnings"][-1]


@needs_187
@pytest.mark.parametrize("silent", ["profiled", "timed"])
def test_records_that_could_not_be_held_to_the_timed_server_say_so(sampling, silent):
    dispatching(sampling, **{silent: None})
    assert sampling.run() == 0
    said = recorded(sampling)
    assert said["compared"] == "unchecked" and silent in said["why"]
    assert said["records"] == "call_records" and (sampling.out / "capture/call_records").is_dir()
    assert "were not held to the timed server" in sampling.said()["warnings"][-1]


@needs_187
def test_records_over_their_limit_are_left_out(sampling, monkeypatch):
    monkeypatch.setattr(capture.dispatch_records, "RECORDS_LIMIT", 2)
    dispatching(sampling)
    assert sampling.run() == 0
    assert recorded(sampling)["records_left_out"] == "3 bytes, over the limit of 2"
    assert not (sampling.out / "capture/call_records").exists()


@needs_187
def test_nothing_is_turned_on_where_a_plugin_reads_the_export_flag(sampling, monkeypatch):
    write(
        sampling.tree / "aklr/plugins/sglang/route.py",
        "from aklr.core.platform import env\nX = env.AKLR_EXPORT\n",
    )
    git(sampling.tree, "add", "-A")
    git(sampling.tree, "commit", "-qm", "a route that reads it")
    sampling.plan["commit"] = git(sampling.tree, "rev-parse", "HEAD")
    seen = started(monkeypatch)
    sampling.asked = ["--dispatch-records"]
    assert sampling.run() == 0
    assert not any(DISPATCH & set(env) for _, env in seen)
    assert recorded(sampling) == {
        "on": False,
        "why": "a plugin this server loads reads AKLR_EXPORT: aklr/plugins/sglang/route.py:2",
    }
    assert any(warning.startswith("no dispatch records") for warning in sampling.said()["warnings"])


@needs_187
def test_nothing_is_turned_on_in_a_tree_whose_workload_does_not_take_the_switches(sampling, monkeypatch):
    write(sampling.tree / "benchmarks/workload/__main__.py", 'command.add_argument("--route-record")\n')
    git(sampling.tree, "commit", "-qam", "an older workload")
    sampling.plan["commit"] = git(sampling.tree, "rev-parse", "HEAD")
    seen = started(monkeypatch)
    sampling.asked = ["--dispatch-records"]
    assert sampling.run() == 0
    assert not any(DISPATCH & set(env) for _, env in seen)
    assert recorded(sampling)["on"] is False and "does not take --trace-dispatch" in recorded(sampling)["why"]

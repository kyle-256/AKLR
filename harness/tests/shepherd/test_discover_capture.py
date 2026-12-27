"""discover.capture: what a run writes, what stops it and with which code. The servers, the client, the GPUs and the
image are the stand-ins of tests/benchmarks; the preflight and the install are stubs in a small checkout. No GPU, no
model, no torch."""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("yaml")  # the recipes are read for the workload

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
printf 'TRITON_CACHE_DIR=%s/triton\\nAKLR_COMPAT_PATCHES_STRICT=1\\n' "$1" > "$1/aklr.env"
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
    said = {"tp_size": 1, "chunked_prefill_size": 8192, "cuda_graph_config": {"decode": [1, 2]}}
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
        self.fail = None
        self.tamper = {}  # what is done to a command's output after it ended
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

    def _call(self, real, argv, log, env, cwd, seconds):
        """The workload commands run here, against the stand-ins; everything else runs as it is."""
        if argv[1:4] != ["-B", "-m", "workload"]:
            return real(argv, log, env, cwd, seconds)
        from workload import __main__ as cli

        command = argv[4]
        self.ran.append((command, argv[5:], env))
        if self.fail == command:
            out = Path(argv[argv.index("--out") + 1])
            write(out / "server/server.log", "the server's last words\n")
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
        for found in out.glob(
            "repetitions/*/*/c*/result.json"
        ):  # as the real client, which also says what it asked
            result = json.loads(found.read_text())
            found.write_text(json.dumps(result | {"num_prompts": result["completed"]}))
        self._says_its_arguments(command, out)
        if command in self.tamper:
            self.tamper[command](out)
        return code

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
        """The process record a real server would have written (benchmarks/workload/process_record/)."""
        identity = capture.image_identity(self.tree, "sglang", dict(os.environ), self.root)
        aklr = {
            "version": "0",
            "commit": self.plan["commit"],
            "file": str(work / "versions/A/aklr/__init__.py"),
        }
        record = {
            "schema": "aklr-server-process/1",
            "pid": 11,
            "model_process": True,
            "env": {"AKLR_DISABLE": "0"},
            "imports": {**identity, "aklr": aklr},
            "plugin": {"registered": True},
            "aiter": {"interface": True, "enabled": ["aklr"]},
        }
        for name, said in self.records.items():
            record[name] = said(record[name]) if callable(said) else said
        write(out / "processes/process.11.json", json.dumps(record))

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
        return capture.main([str(word) for word in argv])

    def said(self):
        return json.loads((self.out / "capture_run.json").read_text())


@pytest.fixture
def sampling(tmp_path, monkeypatch):
    return Sampling(tmp_path, monkeypatch)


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
        "interface": True,
        "model_processes": 1,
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
    assert sampling.said()["warnings"] == ["pid 11: aklr imported from /elsewhere/aklr/x.py"]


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


def compared(tmp_path, profile, *runs, command=VLLM, framework="vllm", options=None):
    """``reported_arguments`` of a sample whose logs hold these lines; a run given as None has no log."""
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
    return capture.reported_arguments(framework, command, *kept, 48, options=options)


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


def editable(sampling, monkeypatch):
    """AITER installed from a checkout, which its distribution names."""
    source = sampling.root / "aiter-src"
    write(source / "aiter/__init__.py", "")
    write(source / ".gitignore", "__pycache__/\n")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    git(source, "add", "-A")
    git(source, "commit", "-qm", "aiter")
    shutil.rmtree(sampling.site / "aiter")
    url = {"url": f"file://{source}", "dir_info": {"editable": True}}
    write(sampling.aiter_info / "direct_url.json", json.dumps(url))
    write(sampling.aiter_info / "RECORD", "")
    ahead_of_the_installed(sampling, monkeypatch, source)
    return source


@needs_187
@pytest.mark.parametrize("edited", [False, True])
def test_a_checkout_aiter_is_installed_from_has_to_be_clean(sampling, monkeypatch, edited):
    source = editable(sampling, monkeypatch)
    if edited:
        write(source / "aiter/__init__.py", "DIRTY = True\n")
    env = dict(os.environ)
    found = capture.image_identity(sampling.tree, "sglang", env, sampling.root)["amd-aiter"]
    assert (found["belongs"], found["changed"]) == (True, edited)
    said = {"version": found["version"], "commit": found["commit"]}
    check = {"from": "image"} | said
    wrong = capture.aiter_of(check, "image", {"amd-aiter": found}, {"amd-aiter": found}, None)[1]
    assert [line for line in wrong if "local changes" in line] == (wrong if edited else [])
    assert bool(wrong) is edited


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


def test_an_option_that_spells_out_the_engines_default_stops_before_anything_serves(sampling, monkeypatch):
    monkeypatch.setattr(capture, "engine_defaults", lambda *args: {"trust_remote_code": True})
    stops(sampling, "setup", "engine's own default for trust_remote_code")
    assert sampling.ran == []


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
        "changed": None,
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

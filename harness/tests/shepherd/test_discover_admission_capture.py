"""Admission beside the sampling program, discover.capture. Both hold a server's statement of its arguments against the
command it was started with, so both are given the same pairs. And a sample the sampling program writes of stand-in
engines is judged by admission as it was written. The stand-ins write a sample's evidence while the program runs them:
the synthetic traces of the evidence tests, the route record, the sources, the timing lines and the results. No GPU."""

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")  # the sampling program's tests read the recipes

TESTS = Path(__file__).resolve().parent
REPOSITORY = TESTS.parents[2]
SCRIPTS = REPOSITORY / "harness/automations/shepherd/scripts"
for folder in (SCRIPTS, TESTS):
    sys.path.insert(0, str(folder))

pytest.importorskip(
    "discover.capture", reason="the sampling program, discover.capture, is not in this checkout"
)

import test_discover_admission as beside  # noqa: E402
import test_discover_capture as harness  # noqa: E402
from discover import admission, capture, engine_defaults  # noqa: E402

PROCESS_RECORD = REPOSITORY / "benchmarks/workload/process_record"

# ---- the two comparisons of a statement with a command

BASE = {
    "sglang": {
        "model_path": "/m",
        "tp_size": 4,
        "mem_fraction_static": 0.8,
        "chunked_prefill_size": 4096,
        "cuda_graph_config": {"decode": [1]},
        "speculative_draft_model_path": None,
    },
    "vllm": {"model": "/m", "served_model_name": ["a"], "max_model_len": 4096},
}
SERVE = {"sglang": "python3 -m sglang.launch_server", "vllm": "vllm serve /m"}
# every writing of an option that SGLang prints under another name: (option, printed name, a value, another one)
OTHER_WRITINGS = [
    ("--model", "model_path", "/m", "/other"),
    ("--nccl-init-addr", "dist_init_addr", "h:1", "h:2"),
    ("--tensor-parallel-size", "tp_size", 4, 2),
    ("--tp", "tp_size", 4, 2),
    ("--data-parallel-size", "dp_size", 2, 3),
    ("--dp", "dp_size", 2, 3),
    ("--pipeline-parallel-size", "pp_size", 2, 3),
    ("--pp", "pp_size", 2, 3),
    ("--decode-context-parallel-size", "dcp_size", 2, 3),
    ("--attention-data-parallel-size", "attn_dp_size", 2, 3),
    ("--attention-context-parallel-size", "attn_cp_size", 2, 3),
    ("--moe-data-parallel-size", "moe_dp_size", 2, 3),
    ("--expert-parallel-size", "ep_size", 2, 3),
    ("--ep-size", "ep_size", 2, 3),
    ("--ep", "ep_size", 2, 3),
    ("--elastic-ep-join-mode", "ep_join_mode", "a", "b"),
    ("--elastic-ep-join-rank-offset", "ep_join_rank_offset", 1, 2),
    ("--speculative-draft-model", "speculative_draft_model_path", "/d", "/e"),
    ("--context-bucket", "cuda_graph_prefill_max_context", 2048, 1024),
    ("--enable-hicache", "enable_hierarchical_cache", True, False),
    ("--hierarchical-sparse-attention-extra-config", "hisparse_config", "/h", "/i"),
    ("--fp8-gemm-backend", "fp8_gemm_runner_backend", "aiter", "triton"),
    ("--fp4-gemm-backend", "fp4_gemm_runner_backend", "aiter", "triton"),
]
# the algorithm a command names, what the server states, whether that is the command's
ALGORITHMS = [
    ("NEXTN", "EAGLE", True),
    ("eagle", "EAGLE", True),
    ("EAGLE3", "EAGLE3", True),
    ("eagle3", "EAGLE3", True),
    ("NEXTN", "FROZEN_KV_MTP", False),  # no draft is given, so there is nothing to promote
    ("EAGLE", "FROZEN_KV_MTP", False),
    ("EAGLE", "EAGLE", True),
    ("NEXTN", "EAGLE3", False),
    ("EAGLE3", "EAGLE", False),
    ("EAGLE3", "FROZEN_KV_MTP", False),
]


def pairs():
    """``(framework, words of the command, what is printed beside or instead of BASE, whether that bears it out)``"""
    cases = []
    for option, name, value, other in OTHER_WRITINGS:
        words = option if value is True else f"{option} {value}"
        cases.append(("sglang", words, {name: value}, True))
        cases.append(("sglang", words, {name: other}, False))
    for word, stated, good in ALGORITHMS:
        cases.append(("sglang", f"--speculative-algorithm {word}", {"speculative_algorithm": stated}, good))
    small = {"tp_size": 4, "ep_size": 1, "dp_size": 1}
    cases.append(("sglang", "--tp 4 --ep 1 --dp 1", small, True))
    cases.append(
        ("sglang", "--tensor-parallel-size 4 --expert-parallel-size 1 --data-parallel-size 1", small, True)
    )
    cases.append(("vllm", "--no-enable-prefix-caching", {"enable_prefix_caching": False}, True))
    cases.append(("vllm", "--no-enable-prefix-caching", {"enable_prefix_caching": True}, False))
    cases.append(("vllm", "--no-enable-prefix-caching", {}, False))
    cases.append(("vllm", "--served-model-name a", {}, True))
    cases.append(("vllm", "--served-model-name b", {}, False))
    cases.append(("vllm", "--tensor-parallel-size 1", {}, True))  # a default, which vLLM does not print
    cases.append(("vllm", "--tensor-parallel-size 4", {}, False))
    cases.append(("vllm", "--tensor-parallel-size 4", {"tensor_parallel_size": 4}, True))
    cases.append(("vllm", "--tensor-parallel-size 4", {"tensor_parallel_size": 2}, False))
    return cases


def printed(framework, beside):
    """What a server prints: BASE with ``beside`` in it. A pair about tp_size states it itself."""
    return BASE[framework] | beside


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    """A vLLM sample's sources with the parser, for an option that vLLM does not print."""
    return engine_defaults.Sources(beside.write_parser_sources(tmp_path_factory.mktemp("sources")))


@pytest.mark.parametrize("framework, words, beside, good", pairs())
def test_admission_reads_a_statement_as_it_is_meant(sources, framework, words, beside, good):
    command = [*SERVE[framework].split(), *words.split()]
    said = {name: repr(value) for name, value in printed(framework, beside).items()}
    differs, untold, _ = admission.command_shown(framework, command, said, sources=sources)
    assert (not differs and not untold) is good, (differs, untold)


def unproven_by_admission(framework, command, said, sources=None, draft=None):
    shown = {name: repr(value) for name, value in said.items()}
    found = admission.command_shown(framework, command, shown, draft, sources)
    return sorted(one.split("=")[0] for one in found[2])


@pytest.mark.parametrize("framework, words, beside, good", pairs())
def test_the_sampling_program_reads_it_the_same(tmp_path, sources, framework, words, beside, good):
    command = [*SERVE[framework].split(), *words.split()]
    said = printed(framework, beside)
    result = harness.compared(tmp_path, said, said, said, command=command, framework=framework)
    assert (result["verdict"] == "same") is good, result
    if good:
        assert result["unproven"] == unproven_by_admission(framework, command, said, sources)


# the architectures of the draft's config.json, what the server states for NEXTN, whether that is the command's
DRAFTS = [
    (["LlamaForCausalLM"], "EAGLE", True),
    (["LlamaForCausalLM"], "FROZEN_KV_MTP", False),
    (["Gemma4AssistantForCausalLM"], "FROZEN_KV_MTP", True),
    (["Gemma4AssistantForCausalLM"], "EAGLE", False),
    (["Gemma4UnifiedAssistantForCausalLM"], "FROZEN_KV_MTP", True),
    (None, "EAGLE", False),  # a config.json that names no architectures
    (None, "FROZEN_KV_MTP", False),
]


@pytest.mark.parametrize("architectures, stated, good", DRAFTS)
def test_both_let_the_drafts_config_decide(tmp_path, architectures, stated, good):
    folder = tmp_path / "draft"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"architectures": architectures} if architectures else {}))
    words = f"--speculative-algorithm NEXTN --speculative-draft-model-path {folder}"
    command = [*SERVE["sglang"].split(), *words.split()]
    said = printed("sglang", {"speculative_algorithm": stated, "speculative_draft_model_path": str(folder)})
    result = harness.compared(tmp_path, said, said, said, command=command, framework="sglang")
    draft = (str(folder), architectures) if architectures else None
    shown = {name: repr(value) for name, value in said.items()}
    differs, untold, _ = admission.command_shown("sglang", command, shown, draft)
    assert ((result["verdict"] == "same"), not (differs or untold)) == (good, good), (result, differs, untold)


@pytest.mark.parametrize("algorithm", ["EAGLE", "EAGLE3", "STANDALONE", "UNO"])
def test_both_treat_a_draft_width_the_engine_sets_alike(tmp_path, algorithm):
    """With one candidate the width is the steps and one, whatever the command gives, for some algorithms only."""
    good = algorithm != "UNO"
    words = f"--speculative-algorithm {algorithm} --speculative-num-draft-tokens 8"
    command = [*SERVE["sglang"].split(), *words.split()]
    beside = {
        "speculative_algorithm": algorithm,
        "speculative_num_draft_tokens": 4,
        "speculative_num_steps": 3,
    }
    said = printed("sglang", beside | {"speculative_eagle_topk": 1})
    result = harness.compared(tmp_path, said, said, said, command=command, framework="sglang")
    shown = {name: repr(value) for name, value in said.items()}
    differs, untold, _ = admission.command_shown("sglang", command, shown)
    assert ((result["verdict"] == "same"), not (differs or untold)) == (good, good), (result, differs, untold)
    if good:
        assert result["unproven"] == unproven_by_admission("sglang", command, said)
        assert result["unproven"] == ["speculative_num_draft_tokens"]


# ---- a sample of stand-in engines, from the sampling program to admission

VLLM_WORKLOAD = "minimaxm3-fp8/mi355x/vllm/8k1k"
EVIDENCE = SCRIPTS / "discover/evidence"
RATE = {"sglang": 3840.0, "vllm": 1000.0}
STEP_MS = {"sglang": 12.5, "vllm": 20.0}  # the step of each synthetic sample's traces


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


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


def vllm_statement(command):
    """What a vLLM server started with ``command`` prints: what it was given."""
    said, name = {}, None
    for word in command[command.index("serve") + 2 :]:
        if word.startswith("--"):
            name = word[2:].replace("-", "_")
            off = name.startswith("no_")
            name = name.removeprefix("no_")
            said[name] = not off
        else:
            said[name] = value(word)
    said["served_model_name"] = [said["served_model_name"]]
    return {"model_tag": "/m", "model": "/m"} | said


class Evidence(harness.Sampling):
    """The sampling program's test run, with stand-ins that write all of a sample's evidence, in place of the
    workload's commands. ``left_out``: the one thing they do not write."""

    def __init__(self, root, monkeypatch, framework, left_out=None):
        self.framework, self.left_out = framework, left_out
        small = harness.checkout

        def with_all_of_aklr(folder):
            tree = small(folder)
            ignored = shutil.ignore_patterns("__pycache__", "*.pyc")
            for part in ("aklr", "benchmarks/e2e_perf"):
                shutil.copytree(REPOSITORY / part, tree / part, ignore=ignored, dirs_exist_ok=True)
            harness.git(tree, "add", "-A")
            harness.git(tree, "commit", "-qm", "all of aklr and the recipes, which the evidence check reads")
            return tree

        monkeypatch.setattr(harness, "checkout", with_all_of_aklr)
        super().__init__(root, monkeypatch)
        if framework == "vllm":
            self._install_vllm()
        self._plan_of_the_synthetic_sample()

    def _install_vllm(self):
        """vLLM in the stand-in image, with the parser the sampling program reads vLLM's defaults from."""
        harness.installed(self.site, "vllm", "vllm", harness.ENGINE_COMMIT)
        for package in ("vllm/entrypoints", "vllm/entrypoints/common", "vllm/utils"):
            harness.write(self.site / package / "__init__.py", "")
        parser = "def make_arg_parser(parser):\n    return parser\n"
        harness.write(self.site / "vllm/entrypoints/common/cli_args.py", parser)
        flexible = "from argparse import ArgumentParser as FlexibleArgumentParser\n"
        harness.write(self.site / "vllm/utils/argparse_utils.py", flexible)
        self.expected = {"packages": {"amd-aiter": "1.0.0", "vllm": "1.0.0", "flydsl": "0.5.3"}}

    def _synthetic(self):
        name = "synthetic" if self.framework == "sglang" else "synthetic_vllm"
        return module(EVIDENCE / f"tests/{name}.py", f"written_by_{name}")

    def _plan_of_the_synthetic_sample(self):
        """The evidence check holds a sample against the recipe of its workload, so the run is of the synthetic
        sample's workload, on as many cards, and on the AITER that recipe serves."""
        workload = self._synthetic().WORKLOAD
        said = capture.resolve(self.tree, {"workload": workload, "concurrency": 48}, dict(os.environ))
        self.plan |= {
            "workload": workload,
            "image": said["image"]["run"],
            "framework": {"name": self.framework, "version": "1.0.0"},
            "recipe_file": str(Path(said["recipe_file"]).relative_to(harness.REPOSITORY)),
            "recipe_sha256": said["recipe_sha256"],
            "switches": said["switches"],
            "gpus": said["recipe"]["gpus"],
            "weights": said["weights"],
        }
        self.monkeypatch.setattr(capture, "gpu_count", lambda env, cwd: said["recipe"]["gpus"])
        if said["recipe"].get("aiter") == "stack":
            self.stack_source()

    def run(self):
        if self.framework == "vllm":
            grant = harness.write(
                self.root / "grant.json", json.dumps({"arguments": {"enforce-eager": ["on"]}})
            )
            main = capture.main
            self.monkeypatch.setattr(capture, "main", lambda argv: main([*argv, "--grant", str(grant)]))
        code = super().run()
        if code == 0:
            self._leave_out(self.out / "capture")
        return code

    def _leave_out(self, folder):
        """A trace or the route records go from the finished sample: the sampling program writes none without them."""
        if self.left_out == "a trace":  # SGLang's manifest lists its traces, vLLM's lists them by window
            manifest = json.loads((folder / "manifest.json").read_text())
            listed = manifest.get("traces") or [t for window in manifest["windows"] for t in window["traces"]]
            (folder / listed[-1]["file"]).unlink()
        if self.left_out == "route record":
            shutil.rmtree(folder / "route_attrs")

    def _call(self, real, argv, log, env, cwd, seconds):
        if self._fetches(argv):
            return 0
        if argv[1:4] != ["-B", "-m", "workload"]:
            return real(argv, log, env, cwd, seconds)
        command, out = argv[4], Path(argv[argv.index("--out") + 1])
        work = Path(argv[argv.index("--work") + 1])
        self.ran.append((command, argv[5:], env))
        (self._profile if command == "profile" else self._measure)(out, work)
        return 0

    def _results(self, work, outcome):
        said = capture.resolve(self.tree, self.plan, dict(os.environ))
        launched = list(said["recipe"]["launch"]["command"])
        overrides = {"enforce-eager": "on"} if self.framework == "vllm" else {}
        launched += [f"--{name}" for name in overrides]
        launch = {"command": launched, "env": {"PYTHONPATH": f"{work}/versions/A", "AKLR_DISABLE": "0"}}
        _, check, _ = admission.evidence()
        version = {"aklr_sha": self.plan["commit"], "aklr_digest": check.tree_digest(self.tree / "aklr")}
        version |= {"launch": launch, "overrides": overrides, "loaded": {}}
        return {"outcome": outcome, "workload": self.plan["workload"], "versions": {"A": version}}

    def _log(self, path, results, probes, start):
        """A server's log: its statement of its arguments, then the lines of its batches."""
        launched = results["versions"]["A"]["launch"]["command"]
        if self.framework == "sglang":
            # SGLang prints every field it holds, the defaults too
            said = {"dp_size": 1} | harness.stated(launched) | {"port": 30000 + start, "random_seed": start}
            said |= {"enable_profile_cuda_graph": probes, "admin_api_key": "<redacted>" if probes else None}
        else:
            said = vllm_statement(launched) | {"port": 30000 + start}
            said |= {"profiler_config": {"torch_profiler_dir": "/traces"}} if probes else {}
        lines = [f"[2026-12-27 00:00:00] {admission.SAID[self.framework]}{said!r}"]
        if self.framework == "sglang":
            # SGLang says at every start which graphs it captures, and lists their batch sizes; the synthetic sample
            # holds the trace of the capture of the target's decode graph at one size
            graph = "[2026-12-27 00:00:00] Capture target decode CUDA graph"
            sizes = [self._synthetic().BATCH]
            lines.append(f"{graph} begin. backend=full, num_tokens_per_req=1, avail mem=1.00 GB")
            lines.append(f"{graph} end. bs={sizes}, elapsed=1.00 s, mem usage=1.00 GB, avail mem=1.00 GB.")
        if not (self.left_out == "timing lines" and not probes):
            lines += beside.server_lines(self.framework, RATE[self.framework]).splitlines()
        harness.write(path, "".join(f"{line}\n" for line in lines))

    def _profile(self, out, work):
        written = self._synthetic().write(self.root / "synthetic", self.tree)
        shutil.copytree(written, out)
        if self.framework == "vllm":  # the served sources hold the parser, whose defaults admission reads
            beside.write_parser_sources(out / "sources/vllm")
        results = self._results(work, "captured")
        profiled = {"arguments": [], "env": {"TORCH_PROFILER_DIR": str(out / "traces")}}
        if self.framework == "sglang":
            profiled["arguments"] = ["--enable-profile-cuda-graph"]
        harness.write(out / "results.json", json.dumps(results | {"capture": profiled}))

        manifest = json.loads((out / "manifest.json").read_text())
        manifest |= {"workload": self.plan["workload"], "requests_in_flight": self.plan["concurrency"]}
        for window in manifest["windows"]:
            window |= {"started_at": "2026-12-27T00:00:10Z", "exported_at": "2026-12-27T00:00:15Z"}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
        beside.as_each_card_writes(out, manifest, [11 + rank for rank in range(self.plan["gpus"])])
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

        # what the real server's model process records, as the sampling program's test writes it for SGLang
        identity = capture.image_identity(self.tree, self.framework, dict(os.environ), self.root)
        aklr = {
            "version": "0",
            "commit": self.plan["commit"],
            "file": str(work / "versions/A/aklr/__init__.py"),
        }
        record = {
            "schema": "aklr-server-process/1",
            "pid": 11,
            "model_process": True,
            "plugin": {"registered": True},
        }
        record |= {"env": {"AKLR_DISABLE": "0"} | manifest["switches"], "imports": {**identity, "aklr": aklr}}
        record |= {"aiter": {"interface": True, "enabled": ["aklr"]}}
        # one process a card, each with its record
        cards = self.plan["gpus"]
        records = [
            record
            | {"pid": 11 + rank, "rank": rank, "world_size": cards, "cards": [f"uuid-{rank}"], "unread": {}}
            for rank in range(cards)
        ]
        for said in records:
            harness.write(out / f"processes/process.{said['pid']}.json", json.dumps(said))
        harness.write(out / "server/preflight/runtime_check.json", json.dumps({"processes": records}))
        (work / "versions/A").mkdir(parents=True)  # the measurement makes the version again
        self._log(out / "server/server.log", results, True, 1)
        route = {"kind": "op", "file": "routes.py", "function": "route", "line": 1}
        route |= {"target": ["kernel"], "groups": []}
        for one in records:
            path = out / f"route_attrs/route_attrs.{one['pid']}.json"
            said = {"pid": one["pid"], "rank": one["rank"], "errors": [], "routes": [route]}
            harness.write(path, json.dumps(said))

    def _measure(self, out, work):
        (work / "versions/A").mkdir(parents=True)
        results = self._results(work, "measured")
        harness.write(out / "results.json", json.dumps(results))
        point = f"{self.plan['workload'].rsplit('/', 1)[-1]}/c{self.plan['concurrency']}"
        for number in (1, 2):
            run = out / f"repetitions/{number}-A"
            said = {"median_itl_ms": STEP_MS[self.framework], "num_prompts": 480, "completed": 480}
            harness.write(run / point / "result.json", json.dumps(said))
            harness.write(run / point / "client.log", "done\n")
            self._log(run / "server.log", results, False, 1 + number)


def digests(out):
    return {
        str(path.relative_to(out)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name != "admission.json"
    }


def admitted(tmp_path, monkeypatch, framework, left_out=None):
    """One sample, sampled and then judged: (exit code of admission, the checks that did not pass, {id: why})."""
    beside.needs_aklr()
    sampling = Evidence(tmp_path, monkeypatch, framework, left_out)
    stack = sampling.plan["aiter_stack"] == "stack"
    aiter = {"from": "stack", "commit": harness.STACK_COMMIT} if stack else {}
    harness.departed(sampling, **aiter)
    assert sampling.run() == 0, sampling.said()["failed"]
    out = sampling.out
    before = digests(out)
    code = admission.main(
        [str(out / "plan.json"), str(out), str(out / "admission.json"), "--tree", str(sampling.tree)]
    )
    after = digests(out)  # admission adds its own files; those of the sample stay as they were
    assert {name: after.get(name) for name in before} == before, "admission changed a file of the sample"
    checks = json.loads((out / "admission.json").read_text())["checks"]
    assert len(checks) == 7
    return code, {row["id"]: row.get("why") for row in checks if not row["ok"]}


@pytest.fixture
def whole():
    if not PROCESS_RECORD.is_dir():
        pytest.skip(
            "the servers' process record, benchmarks/workload/process_record, is not in this checkout"
        )
    if not EVIDENCE.is_dir():
        pytest.skip("the evidence check, discover/evidence, is not in this checkout")


@pytest.mark.parametrize("framework", ["sglang", "vllm"])
def test_a_sample_the_sampling_program_writes_passes_all_seven(whole, tmp_path, monkeypatch, framework):
    code, failed = admitted(tmp_path, monkeypatch, framework)
    assert (code, failed) == (0, {})


@pytest.mark.parametrize("framework", ["sglang", "vllm"])
@pytest.mark.parametrize(
    "left_out, check",
    [("route record", "route_record"), ("timing lines", "disturbance_gate"), ("a trace", "sample_present")],
)
def test_what_the_stand_ins_do_not_write_is_missed(whole, tmp_path, monkeypatch, framework, left_out, check):
    code, failed = admitted(tmp_path, monkeypatch, framework, left_out)
    assert code != 0 and check in failed, failed

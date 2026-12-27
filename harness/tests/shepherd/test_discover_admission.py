"""discover.admission and discover.gates on made-up samples: what is admitted, and what keeps a sample out."""

import gzip
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
SCRIPTS = REPOSITORY / "harness" / "automations" / "shepherd" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from discover import admission, engine_defaults, gates, registry, verdicts  # noqa: E402

NEEDED = ("evidence/check.py", "evidence/tests/synthetic.py", "evidence/tests/synthetic_vllm.py")
MISSING = [name for name in NEEDED if not (SCRIPTS / "discover" / name).is_file()]
needs_parts = pytest.mark.skipif(bool(MISSING), reason=f"not in this repository: {', '.join(MISSING)}")

COMMIT_OF_AITER = "c" * 40
ALL = tuple(verdicts.ADMISSION)


# --- the parts that need no evidence check --------------------------------------------------------------------------


def said_line(marker, arguments):
    return f"[2026-12-27 00:00:30] INFO: {marker}{arguments}\n"


def test_printed_arguments_are_kept_as_they_are_written(tmp_path):
    log = tmp_path / "server.log"
    held = "{'port': 1, 'key': '<redacted>', 'kind': <class 'a.B'>, 'profiler': Config(steps=[1, 2]), 'seed': None}"
    log.write_text("starting\n\x1b[32m" + said_line("non-default args: ", held).rstrip() + "\x1b[0m\n")
    said = admission.server_arguments("vllm", log)
    assert said == {
        "port": "1",
        "key": "'<redacted>'",
        "kind": repr("<class 'a.B'>"),
        "profiler": "Config(steps=[1, 2])",
        "seed": "None",
    }


@pytest.mark.parametrize(
    "text, why",
    [
        ("no arguments here\n", "does not say"),
        (said_line("server_args=", "{}"), "empty"),
        (said_line("server_args=", "{'port': 1, 'x': }"), "cannot be read"),
        (said_line("server_args=", "{'port': 1,"), "cannot be read"),
        (said_line("server_args=", "{'port': 1, 'port': 2}"), "twice"),
        (said_line("server_args=", "{'a': 1}") + said_line("server_args=", "{'a': 2}"), "two sets"),
        (said_line("server_args=", "{'a': True}") + said_line("server_args=", "{'a': 1}"), "two sets"),
        (said_line("server_args=", "{'a': 1}") + said_line("server_args=", "{'a': 1, 'b"), "cannot be read"),
    ],
)
def test_a_server_that_did_not_say_its_arguments_readably_has_not_passed(tmp_path, text, why):
    (tmp_path / "server.log").write_text(text)
    with pytest.raises(admission.Failed, match=why):
        admission.server_arguments("sglang", tmp_path / "server.log")


def test_only_the_listed_arguments_may_differ():
    ours = {
        "port": "1",
        "random_seed": "2",
        "enable_profile_cuda_graph": "True",
        "admin_api_key": "'k'",
        "n": "48",
    }
    theirs = {"port": "3", "random_seed": "4", "enable_profile_cuda_graph": "False", "n": "48"}
    assert admission.served_apart("sglang", ours, theirs) == []
    assert admission.served_apart("sglang", ours, theirs | {"n": "512"}) == ["n"]
    assert admission.served_apart("sglang", ours, theirs | {"extra": "None"}) == ["extra"]
    # a probe in the measured server is not the absence of one
    assert admission.served_apart("sglang", ours, theirs | {"admin_api_key": "'other'"}) == ["admin_api_key"]
    assert admission.served_apart("vllm", {"random_seed": "1"}, {"random_seed": "2"}) == ["random_seed"]


# run in a fresh interpreter: the scripts' folder, a folder of other modules of the evidence check's names, and whether
# those are imported first
BESIDE = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
if sys.argv[3] == "first":
    import capture, check, route_record, times
from discover import admission
before = {name: sys.modules.get(name) for name in ("capture", "check", "route_record", "times")}
path = list(sys.path)
capture_, check_, route_record_ = admission.evidence()
assert {name: sys.modules.get(name) for name in before} == before, "a plain name was taken or left"
assert sys.path == path, "sys.path was left changed"
assert check_.tree_digest and check_.capture is capture_, "the check has another capture than the one loaded"
# what an import inside one of their functions finds
assert check_.__builtins__["__import__"]("times").__name__ == "aklr_evidence_times"
assert sys.path == path and sys.modules.get("times") is before["times"]
"""


@needs_parts
@pytest.mark.parametrize("order", ["first", "after"])
def test_the_evidence_check_keeps_to_names_of_its_own(tmp_path, order):
    """The checker of campaign/check is also ``check``: in one process, neither may be taken for the other."""
    for name in ("capture", "check", "route_record", "times"):
        (tmp_path / f"{name}.py").write_text("another = True\n")
    ran = subprocess.run(
        [sys.executable, "-B", "-c", BESIDE, str(SCRIPTS), str(tmp_path), order],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert ran.returncode == 0, ran.stderr


# A parser laid out as vLLM's is, as far as the defaults of its arguments go. It is read, never run.
PARSER_SOURCES = {
    "vllm/engine/arg_utils.py": """\
class EngineArgs:
    tensor_parallel_size: int = ParallelConfig.tensor_parallel_size
    data_parallel_size: int = ParallelConfig.data_parallel_size
    moe_backend: str = KernelConfig.moe_backend

    @staticmethod
    def add_cli_args(parser):
        parallel_kwargs = get_kwargs(ParallelConfig)
        parser.add_argument("--tensor-parallel-size", "-tp", **parallel_kwargs["tensor_parallel_size"])
        parser.add_argument("--data-parallel-size", "-dp", **parallel_kwargs["data_parallel_size"])
        kernel_kwargs = get_kwargs(KernelConfig)
        moe_backend_kwargs = kernel_kwargs["moe_backend"]
        moe_backend_kwargs["type"] = str
        parser.add_argument("--moe-backend", **moe_backend_kwargs)
        parser.add_argument("--enable-autotune", **kernel_kwargs["enable_autotune"])
        return parser
""",
    "vllm/entrypoints/common/cli_args.py": """\
class FrontendArgs:
    response_role: str | None = None

    @classmethod
    def add_cli_args(cls, parser):
        frontend_kwargs = get_kwargs(cls)
        frontend_kwargs = cls._customize_cli_kwargs(frontend_kwargs)
        for key, value in frontend_kwargs.items():
            parser.add_argument(f"--{key.replace('_', '-')}", **value)
        return parser

    @classmethod
    def _customize_cli_kwargs(cls, frontend_kwargs):
        frontend_kwargs["response_role"]["type"] = str
        return frontend_kwargs


def make_arg_parser(parser):
    parser.add_argument("model_tag", nargs="?")
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--api-server-count", type=int, default=2)
    parser = FrontendArgs.add_cli_args(parser)
    parser = EngineArgs.add_cli_args(parser)
    return parser
""",
    "vllm/config/parallel.py": """\
class ParallelConfig:
    tensor_parallel_size: int = Field(default=1, ge=1)
    data_parallel_size: int = 1
""",
    "vllm/config/kernel.py": """\
class KernelConfig:
    moe_backend: str = "auto"
    enable_autotune: bool = False
""",
}


def write_parser_sources(folder):
    """A sample's sources/vllm with the parser above in it; its defaults: tensor_parallel_size and data_parallel_size 1,
    moe_backend "auto"."""
    for name, text in PARSER_SOURCES.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    return folder


def rewritten(folder, file, old, new):
    text = (folder / file).read_text()
    assert old in text, old
    (folder / file).write_text(text.replace(old, new, 1))


ENGINE, KERNEL = "vllm/engine/arg_utils.py", "vllm/config/kernel.py"


@pytest.mark.parametrize(
    "option, words, value",
    [
        ("moe_backend", ["auto"], "auto"),
        ("tensor_parallel_size", ["1"], 1),
        ("data_parallel_size", ["1"], 1),
        ("no_enable_autotune", [], False),
        ("api_server_count", ["2"], 2),
        ("response_role", ["None"], None),
    ],
)
def test_a_default_is_read_from_the_sample_sources(tmp_path, option, words, value):
    sources = engine_defaults.Sources(write_parser_sources(tmp_path))
    if (
        value is None
    ):  # None is no word of a command: what the engine makes of "None" is not read from a default
        with pytest.raises(engine_defaults.Unread, match="not the default"):
            engine_defaults.unprinted(sources, option, words)
        return
    proof = engine_defaults.unprinted(sources, option, words)
    assert (proof["option"], proof["value"]) == (option, value)
    assert all(re.fullmatch(r"vllm/[\w/]+\.py:\d+", place) for place in proof["sources"]), proof
    assert len(proof["sources"]) >= 1


def test_a_default_names_every_file_and_line_it_was_read_from(tmp_path):
    sources = engine_defaults.Sources(write_parser_sources(tmp_path))
    assert engine_defaults.unprinted(sources, "moe_backend", ["auto"])["sources"] == [
        "vllm/engine/arg_utils.py:14",  # the argument's registration
        "vllm/config/kernel.py:2",  # the config class's field
        "vllm/engine/arg_utils.py:4",  # EngineArgs' own field, which refers to it
    ]


def refers(*chain):
    """Classes A, B, ... whose field each refers to the next, the last one saying the value."""
    return "".join(f"class {name}:\n    x: str = {value}\n\n\n" for name, value in chain)


REFUSED = {
    "the command gives another value": ("moe_backend", ["triton"], [], "not the default"),
    "the command gives another number": ("tensor_parallel_size", ["4"], [], "not the default"),
    "a flag that is not the default": ("enable_autotune", [], [], "not the default"),
    "a switch that is off without it": ("headless", [], [], "not the default"),
    "a value written as a variable": ("moe_backend", ["${BACKEND}"], [], "can be held"),
    "a value written as JSON": ("moe_backend", ["{}"], [], "can be held"),
    "the field has another name": (
        "moe_backend",
        ["auto"],
        [(KERNEL, "moe_backend: str", "backend_of_moe: str")],
        "declares no field moe_backend",
    ),
    "the argument has another name": (
        "moe_backend",
        ["auto"],
        [(ENGINE, '"--moe-backend"', '"--moe-kernel"')],
        "no argument",
    ),
    "the default is an operation": (
        "moe_backend",
        ["auto"],
        [(KERNEL, '"auto"', '"au" + "to"')],
        "not a written value",
    ),
    "the default is a module's constant": (
        "moe_backend",
        ["auto"],
        [(KERNEL, '"auto"', "AUTO")],
        "not a written",
    ),
    "the default is a call": ("moe_backend", ["auto"], [(KERNEL, '"auto"', "choose()")], "made by a call"),
    "the default is a factory": (
        "moe_backend",
        ["auto"],
        [(KERNEL, '"auto"', "Field(default_factory=str)")],
        "made by a call",
    ),
    "the field has no default": ("moe_backend", ["auto"], [(KERNEL, ' = "auto"', "")], "no default"),
    "the default is three references away": (
        "moe_backend",
        ["auto"],
        [(KERNEL, '"auto"', "A.x\n\n\n" + refers(("A", "B.x"), ("B", "C.x"), ("C", '"auto"')))],
        "more than 2 references",
    ),
    "the references go round": (
        "moe_backend",
        ["auto"],
        [(KERNEL, '"auto"', "A.x\n\n\n" + refers(("A", "KernelConfig.moe_backend")))],
        "refers back",
    ),
    "a reference leads nowhere": (
        "moe_backend",
        ["auto"],
        [(KERNEL, '"auto"', "Elsewhere.x")],
        "no class named",
    ),
    "two classes have the name": (
        "moe_backend",
        ["auto"],
        [
            (
                KERNEL,
                "class KernelConfig:",
                'class KernelConfig:\n    moe_backend: str = "auto"\n\n\nclass KernelConfig:',
            )
        ],
        "2 classes named",
    ),
    "add_argument writes another default": (
        "moe_backend",
        ["auto"],
        [(ENGINE, "**moe_backend_kwargs)", '**{**moe_backend_kwargs, "default": "triton"})')],
        "different defaults",
    ),
    "EngineArgs says another default": (
        "moe_backend",
        ["auto"],
        [(ENGINE, "moe_backend: str = KernelConfig.moe_backend", 'moe_backend: str = "triton"')],
        "different defaults",
    ),
    "the keywords are given another default": (
        "moe_backend",
        ["auto"],
        [(ENGINE, 'moe_backend_kwargs["type"] = str', 'moe_backend_kwargs["default"] = "triton"')],
        "different defaults",
    ),
    "the keywords are changed by a call": (
        "moe_backend",
        ["auto"],
        [(ENGINE, 'moe_backend_kwargs["type"] = str', "moe_backend_kwargs.update(other)")],
        "by a call",
    ),
    "the keywords are handed to a call": (
        "moe_backend",
        ["auto"],
        [(ENGINE, 'moe_backend_kwargs["type"] = str', "adjust(moe_backend_kwargs)")],
        "hands the argument's keywords",
    ),
    "the parser's default is set afterwards": (
        "moe_backend",
        ["auto"],
        [
            (
                ENGINE,
                "        return parser",
                '        parser.set_defaults(moe_backend="triton")\n        return parser',
            )
        ],
        "sets defaults",
    ),
    "it is registered twice": (
        "moe_backend",
        ["auto"],
        [
            (
                ENGINE,
                "        return parser",
                '        parser.add_argument("--moe-backend", default="auto")\n        return parser',
            )
        ],
        "more than once",
    ),
    "a name is computed": (
        "moe_backend",
        ["auto"],
        [
            (
                ENGINE,
                "        return parser",
                '        parser.add_argument(f"--{other}", default=1)\n        return parser',
            )
        ],
        "is computed",
    ),
    "the file cannot be parsed": (
        "moe_backend",
        ["auto"],
        [(ENGINE, "class EngineArgs:", "class (")],
        "parsed",
    ),
}


@pytest.mark.parametrize("option, words, edits, why", REFUSED.values(), ids=REFUSED)
def test_a_default_that_cannot_be_read_one_way_shows_nothing(tmp_path, option, words, edits, why):
    folder = write_parser_sources(tmp_path)
    for file, old, new in edits:
        rewritten(folder, file, old, new)
    with pytest.raises(engine_defaults.Unread, match=why):
        engine_defaults.unprinted(engine_defaults.Sources(folder), option, words)


def test_a_sample_without_the_parser_s_sources_shows_nothing(tmp_path):
    with pytest.raises(engine_defaults.Unread, match="cannot be read"):
        engine_defaults.unprinted(engine_defaults.Sources(tmp_path), "moe_backend", ["auto"])


VLLM_SAID = {
    "model": "'/m'",
    "served_model_name": "['a/b']",
    "timeout": "1200.0",
    "enable_prefix_caching": "False",
}


@pytest.mark.parametrize(
    "words, differs, untold, unprinted",
    [
        ("--served-model-name a/b --timeout 1200 --no-enable-prefix-caching", 0, 0, []),
        ("--served-model-name ${NAME} --timeout={}", 0, 0, []),
        ("--served-model-name a/c", 1, 0, []),
        ("--timeout 1201", 1, 0, []),
        ("--enable-prefix-caching", 1, 0, []),
        ("--enforce-eager", 0, 1, []),
        ("--tensor-parallel-size 1", 0, 0, ["tensor_parallel_size=1"]),
        ("--tensor-parallel-size 2", 0, 1, []),
        ("--moe-backend auto", 0, 0, ["moe_backend=auto"]),
        ("--moe-backend triton", 0, 1, []),
        ("--no-enable-autotune", 0, 0, ["no_enable_autotune"]),
    ],
)
def test_a_statement_has_to_show_the_command(tmp_path, words, differs, untold, unprinted):
    command = ["vllm", "serve", "${MODEL}", *words.split()]
    sources, proofs = engine_defaults.Sources(write_parser_sources(tmp_path)), {}
    got = admission.command_shown("vllm", command, VLLM_SAID, sources=sources, proofs=proofs)
    assert (len(got[0]), len(got[1]), got[2]) == (differs, untold, unprinted), got
    assert sorted(proofs) == sorted(one.split("=")[0] for one in unprinted)


def test_without_the_sources_an_option_that_is_not_printed_shows_nothing():
    got = admission.command_shown("vllm", ["vllm", "serve", "--tensor-parallel-size", "1"], VLLM_SAID)
    assert got[1] == ["tensor_parallel_size is not printed"] and got[2] == []


def test_sglang_prints_every_argument_so_no_source_stands_in_for_one(tmp_path):
    sources = engine_defaults.Sources(write_parser_sources(tmp_path))
    said = {"model_path": "'/m'", "tp_size": "1", "ep_size": "1", "dp_size": "1"}
    got = admission.command_shown("sglang", ["s", "--moe-backend", "auto"], said, sources=sources)
    assert "moe_backend is not printed" in got[1] and got[2] == []


SGLANG_SAID = {
    "model_path": "'/m'",
    "tp_size": "4",
    "ep_size": "1",
    "dp_size": "1",
    "dtype": "'auto'",
    "mem_fraction_static": "0.7",
    "chunked_prefill_size": "8192",
    "cuda_graph_config": "{}",
    "fp8_gemm_runner_backend": "'aiter'",
    "disable_radix_cache": "True",
    "speculative_draft_model_path": "None",
}


@pytest.mark.parametrize(
    "words, differs, untold",
    [
        ("--tp 4 --ep 1 --dp 1", 0, 0),
        ("--tensor-parallel-size 4 --expert-parallel-size 1 --data-parallel-size 1 --model /m", 0, 0),
        ("--fp8-gemm-backend aiter --disable-radix", 0, 0),
        ("--tp 2", 1, 0),
        ("--fp8-gemm-backend flydsl", 1, 0),
        # a prefix of several options says nothing of which was meant
        ("--d 1", 0, 1),
        ("--not-an-option 1", 0, 1),
    ],
)
def test_an_option_is_found_under_the_name_the_server_prints(words, differs, untold):
    got = admission.command_shown("sglang", ["sglang", "serve", *words.split()], SGLANG_SAID)
    assert (len(got[0]), len(got[1])) == (differs, untold), got


@pytest.mark.parametrize(
    "words, printed, differs",
    [
        ("--speculative-algorithm NEXTN", {"speculative_algorithm": "'EAGLE'"}, 0),
        # without a draft there is nothing to promote
        ("--speculative-algorithm eagle", {"speculative_algorithm": "'FROZEN_KV_MTP'"}, 1),
        ("--speculative-algorithm dspark", {"speculative_algorithm": "'DSPARK'"}, 0),
        ("--speculative-algorithm NEXTN", {"speculative_algorithm": "'EAGLE3'"}, 1),
        ("--speculative-algorithm DSPARK", {"speculative_algorithm": "'EAGLE'"}, 1),
        (
            "--speculative-num-draft-tokens 8",
            {
                "speculative_algorithm": "'EAGLE3'",
                "speculative_num_draft_tokens": "4",
                "speculative_num_steps": "3",
                "speculative_eagle_topk": "1",
            },
            0,
        ),
        (  # another algorithm keeps the width it was given
            "--speculative-num-draft-tokens 8",
            {
                "speculative_algorithm": "'UNO'",
                "speculative_num_draft_tokens": "4",
                "speculative_num_steps": "3",
                "speculative_eagle_topk": "1",
            },
            1,
        ),
        (
            "--speculative-num-draft-tokens 8",
            {
                "speculative_algorithm": "'EAGLE3'",
                "speculative_num_draft_tokens": "4",
                "speculative_num_steps": "3",
                "speculative_eagle_topk": "4",
            },
            1,
        ),
        ("--mem-fraction-static 0.9", {}, 0),
    ],
)
def test_a_value_the_server_rewrites_is_taken_as_it_rewrites_it(words, printed, differs):
    got = admission.command_shown("sglang", ["sglang", "serve", *words.split()], SGLANG_SAID | printed)
    assert (len(got[0]), len(got[1])) == (differs, 0), got


GEMMA4 = ["Gemma4AssistantForCausalLM"]
ANOTHER = ["LlamaForCausalLM"]
WITH_DRAFT = "--speculative-algorithm NEXTN --speculative-draft-model-path /d"


@pytest.mark.parametrize(
    "words, path, draft, served, differs, untold",
    [
        # the command gives no draft: EAGLE, whatever draft path SGLang then fills in
        ("--speculative-algorithm NEXTN", "None", None, "EAGLE", 0, 0),
        ("--speculative-algorithm NEXTN", "None", None, "FROZEN_KV_MTP", 1, 0),
        ("--speculative-algorithm EAGLE", "'/target'", None, "EAGLE", 0, 0),
        ("--speculative-algorithm EAGLE", "'/target'", ("/target", GEMMA4), "FROZEN_KV_MTP", 1, 0),
        (WITH_DRAFT, "'/d'", ("/d", ANOTHER), "EAGLE", 0, 0),
        (WITH_DRAFT, "'/d'", ("/d", ANOTHER), "FROZEN_KV_MTP", 1, 0),
        (WITH_DRAFT, "'/d'", ("/d", GEMMA4), "FROZEN_KV_MTP", 0, 0),
        (WITH_DRAFT, "'/d'", ("/d", ["Gemma4UnifiedAssistantForCausalLM"]), "FROZEN_KV_MTP", 0, 0),
        (WITH_DRAFT, "'/d'", ("/d", GEMMA4), "EAGLE", 1, 0),
        ("--speculative-algorithm eagle --speculative-draft-model /d", "'/d'", ("/d", GEMMA4), "EAGLE", 1, 0),
        # no copy of the draft's config.json, or one of another path: neither is shown
        (WITH_DRAFT, "'/d'", None, "EAGLE", 0, 1),
        (WITH_DRAFT, "'/d'", None, "FROZEN_KV_MTP", 0, 1),
        (WITH_DRAFT, "'/d'", ("/other", GEMMA4), "FROZEN_KV_MTP", 0, 1),
        # another file may give what SGLang read
        ("--speculative-algorithm NEXTN --config /c", "'None'", None, "EAGLE", 0, 1),
    ],
)
def test_eagle_is_served_as_the_draft_decides(words, path, draft, served, differs, untold):
    said = SGLANG_SAID | {"speculative_algorithm": repr(served), "speculative_draft_model_path": path}
    said |= {"config": "'/c'"}
    got = admission.command_shown("sglang", ["sglang", "serve", *words.split()], said, draft)
    assert (len(got[0]), len(got[1])) == (differs, untold), got


def test_vllm_prints_only_some_so_a_prefix_proves_nothing():
    got = admission.command_shown("vllm", ["vllm", "serve", "--served-model", "a/b"], VLLM_SAID)
    assert got[1] == ["served_model is not printed"], got


@pytest.mark.parametrize(
    "a, b, same",
    [
        ("0123456789abcdef", "0123456789abcdef", True),
        ("0123456", "0123456789abcdef", True),
        ("012345", "0123456789abcdef", False),
        ("0123457", "0123456789abcdef", False),
        (None, "0123456789abcdef", False),
        ("", "", False),
    ],
)
def test_a_commit_and_its_abbreviation(a, b, same):
    assert admission.same_commit(a, b) is same


def vllm_line(prompt, gen, running):
    return (
        f"INFO 12-27 10:00:00 [loggers.py:347] Engine 000: Avg prompt throughput: {prompt} tokens/s, Avg generation "
        f"throughput: {gen} tokens/s, Running: {running} reqs, Waiting: 0 reqs"
    )


def progress(period, waves):
    bars = "".join(
        f"\r 10%| | {48 * w + 3}/480 [{(60 + period * w) // 60:02d}:{(60 + period * w) % 60:02d}<00:10, x]"
        for w in range(waves)
    )
    return (
        "Starting initial single prompt test run...\n 1%| | 1/96 [00:13<x]\n\r 0%| | 0/480 [00:00<?]"
        + bars
        + "\nStarting main benchmark run..."
    )


STEADY = [vllm_line(0.0, 1000.0, 48)] * 5


@pytest.mark.parametrize(
    "captured, baseline, waves, result, basis",
    [
        (STEADY, STEADY, None, "pass", "decode_only"),
        ([vllm_line(0.0, 812.5, 39)] * 5, STEADY, None, "pass", "decode_only"),
        ([vllm_line(0.0, 880.0, 48)] * 5, STEADY, None, "fail", "decode_only"),
        ([vllm_line(0.0, 1120.0, 48)] * 5, STEADY, None, "fail", "decode_only"),
        ([vllm_line(0.0, 700.0, 38)] * 5, STEADY, None, "not compared", None),
        (STEADY[:4], STEADY, None, "not compared", None),
        ([vllm_line(5.0, 500.0, 48)] * 9, [vllm_line(5.0, 500.0, 48)] * 9, None, "not compared", None),
        (
            STEADY + [vllm_line(5.0, 100.0, 48)] * 9,
            STEADY + [vllm_line(5.0, 900.0, 48)] * 9,
            None,
            "pass",
            "decode_only",
        ),
        (STEADY[:2], STEADY, (20, 7, 20, 7), "pass", "client_waves"),
        (STEADY[:2], STEADY, (25, 7, 20, 7), "fail", "client_waves"),
        (STEADY[:2], STEADY, (16, 7, 20, 7), "fail", "client_waves"),
        (STEADY[:2], STEADY, (20, 5, 20, 7), "not compared", None),
    ],
)
def test_interference_is_judged_on_like_lines_and_otherwise_on_waves(
    tmp_path, captured, baseline, waves, result, basis
):
    profile, base = tmp_path / "profile", tmp_path / "base"
    for folder in (profile / "server", profile / "client", base / "repetitions/1-A/8k1k/c48"):
        folder.mkdir(parents=True)
    (profile / "manifest.json").write_text(json.dumps({"windows": []}))
    (profile / "server/server.log").write_text("\n".join(captured))
    (base / "repetitions/1-A/server.log").write_text("\n".join(baseline))
    if waves:
        (profile / "client/client.log").write_text(progress(*waves[:2]))
        (base / "repetitions/1-A/8k1k/c48/client.log").write_text(progress(*waves[2:]))
    got = gates.interference("vllm", profile / "server/server.log", base, 48, str(profile / "manifest.json"))
    assert (got["result"], got.get("basis")) == (result, basis)


# --- a whole sample -------------------------------------------------------------------------------------------------

FRAMEWORKS = ("sglang", "vllm")
# what each recipe starts its server with, and what the server prints of that
COMMANDS = {
    "sglang": "python3 -m sglang.launch_server --model-path ${E2E_MODEL_PATH} --port ${E2E_PORT} --tensor-parallel-size 8"
    " --mem-fraction-static 0.8 --chunked-prefill-size 16384 --trust-remote-code --cuda-graph-bs-decode 48",
    "vllm": "vllm serve ${E2E_MODEL_PATH} --served-model-name a/model --port ${E2E_PORT} --tensor-parallel-size 1"
    " --max-model-len 16384 --no-enable-prefix-caching --trust-remote-code",
}
PRINTED = {
    "sglang": {
        "model_path": "/models/a",
        "tensor_parallel_size": 8,
        "tp_size": 8,
        "dp_size": 1,
        "mem_fraction_static": 0.68,
        "chunked_prefill_size": 16384,
        "cuda_graph_config": {"decode": {"bs": [48]}},
        "cuda_graph_bs_decode": [48],
        "trust_remote_code": True,
        "batch": 48,
    },
    "vllm": {
        "model": "/models/a",
        "served_model_name": ["a/model"],
        "max_model_len": 16384,
        "enable_prefix_caching": False,
        "trust_remote_code": True,
    },
}
# the arguments of a sample's captured server and of its measured ones that differ, all of them listed ones
DIFFERING = {
    "sglang": ["admin_api_key", "enable_profile_cuda_graph", "port", "random_seed"],
    "vllm": ["port", "profiler_config"],
}


def arguments(framework, probes, port=30000):
    held = PRINTED[framework] | {"port": port}
    if framework == "sglang":
        held |= {"random_seed": 7 if probes else 8, "enable_profile_cuda_graph": probes}
        held["admin_api_key"] = "<redacted>" if probes else None
    elif probes:
        held["profiler_config"] = "torch"
    return said_line(admission.SAID[framework], repr(held))


def server_lines(framework, rate):
    if framework == "vllm":
        return "".join(
            vllm_line(0.0, rate, 48).replace("10:00:00", f"00:01:{n:02d}") + "\n" for n in range(8)
        )
    return "".join(
        f"[2026-12-27 00:01:{n:02d}] Decode batch, #running-req: 48, #token: 100, gen throughput (token/s): {rate}\n"
        for n in range(8)
    )


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document))


def edit(path, change):
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def run_record(framework, commit, digest, workload, folder):
    launch = {
        "command": COMMANDS[framework].split(),
        "env": {"PYTHONPATH": f"/out/{folder}/work/versions/A:/opt/tools", "AKLR_DISABLE": "0"},
    }
    version = {"aklr_sha": commit, "aklr_digest": digest, "launch": launch}
    return {"outcome": "measured", "workload": workload, "versions": {"A": version}}


def listed_traces(manifest):
    """SGLang's manifest lists its traces, vLLM's lists them by window."""
    return manifest.get("traces") or [t for window in manifest["windows"] for t in window["traces"]]


def trace_edit(path, change):
    document = json.loads(gzip.decompress(path.read_bytes()))
    change(document)
    path.write_bytes(gzip.compress(json.dumps(document).encode(), mtime=0))
    return path.stat().st_size


def of_process(document, pid):
    """Everything but the kernels, which are under the card's index, is the process's."""
    for event in document["traceEvents"]:
        if event.get("cat") != "kernel":
            event["pid"] = pid


def as_each_card_writes(folder, manifest, pids):
    """The synthetic traces of ``folder`` as the process of each card writes them (``pids``: by rank): its own pid on
    everything but the kernels, and a CPU operator where the synthetic trace has none, as a real one has. The synthetic
    graph capture is of rank 0 and states no rank, which a real one does: one of each rank is made of it."""

    def written(source, target, rank):
        def change(document):
            mine = document["distributedInfo"]["rank"] if rank is None else rank
            document.setdefault("distributedInfo", {"world_size": len(pids)})["rank"] = mine
            of_process(document, pids[mine])
            events = document["traceEvents"]
            if not any(event.get("cat") == "cpu_op" for event in events):
                said = {
                    "ph": "X",
                    "cat": "cpu_op",
                    "name": "stand_in::who",
                    "pid": pids[mine],
                    "tid": pids[mine],
                }
                events.insert(0, said | {"ts": events[0]["ts"], "dur": 0})

        if source != target:
            target.write_bytes(source.read_bytes())
        return trace_edit(target, change)

    for trace in listed_traces(manifest):
        trace["bytes"] = written(folder / trace["file"], folder / trace["file"], None)
    captured = []
    for one in manifest.get("graph_captures") or []:
        first = folder / one["file"]
        for rank in reversed(range(len(pids))):  # rank 0's last: it is what the others are made of
            file = first.with_name(first.name.replace("_rank0.", f"_rank{rank}."))
            captured.append({"file": str(file.relative_to(folder)), "bytes": written(first, file, rank)})
    if captured:
        manifest["graph_captures"] = captured[::-1]


def builder(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"discover/evidence/tests/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(framework, out):
    """A synthetic sample with everything admission asks for beside it: capture/, baseline/, preflight.json, plan.json."""
    synthetic = builder("synthetic")
    made = synthetic if framework == "sglang" else builder("synthetic_vllm")
    capture = made.write(out, REPOSITORY)
    if framework == "vllm":  # what alone shows that an option vLLM did not print is its default
        write_parser_sources(capture / "sources/vllm")
    (out / "step_time.json").unlink(missing_ok=True)
    commit = synthetic.commit_of(REPOSITORY) or "0" * 40
    workload, concurrency = made.WORKLOAD, 48

    _, check, _ = admission.evidence()
    digest = check.tree_digest(REPOSITORY / "aklr")  # what the run would have recorded of the AKLR it served
    profiled, measured = (
        run_record(framework, commit, digest, workload, name) for name in ("profile", "baseline")
    )
    write_json(capture / "results.json", profiled | {"outcome": "captured"})
    aiter_commit = json.loads((REPOSITORY / "stack.json").read_text())["aiter"]
    checked = {"from": "stack", "version": "0.1.30", "commit": aiter_commit}
    aiter = {"source": "stack", "version": "0.1.30", "commit": aiter_commit[:9], "stack_commit": aiter_commit}
    aiter |= {
        "path": "/site/aiter/__init__.py",
        "dependency_check": checked,
        "stated": False,
        "interface": True,
    }
    launches = {
        name: run["versions"]["A"]["launch"] for name, run in (("profile", profiled), ("baseline", measured))
    }
    reported = {"differing": [], "differing_allowed": DIFFERING[framework]}
    reported["unproven"] = ["tensor_parallel_size"] if framework == "vllm" else []

    def complete_manifest(manifest):
        for window in manifest["windows"]:
            window |= {"started_at": "2026-12-27T00:00:00Z", "exported_at": "2026-12-27T00:00:05Z"}
        manifest["aiter"] = aiter
        manifest["launch"] = launches | {"same_but_probes": True, "reported_arguments": reported}

    edit(capture / "manifest.json", complete_manifest)
    rate = 3840.0 if framework == "sglang" else 1000.0
    (capture / "server/server.log").write_text(arguments(framework, True) + server_lines(framework, rate))
    route = {
        "kind": "op",
        "file": "routes.py",
        "function": "route",
        "line": 1,
        "target": ["kernel"],
        "groups": [],
    }
    # each process that ran the model: its own record, its own card and its own traces
    models = [
        said
        for said in check.stated_processes(admission.evidence()[0].load(capture))
        if said.get("model_process")
    ]
    for said in models:
        said.pop("record")
        own = said | {"world_size": len(models), "cards": [f"uuid-{said['rank']}"], "unread": {}}
        write_json(capture / f"processes/process.{said['pid']}.json", own)
    edit(
        capture / "manifest.json",
        lambda m: as_each_card_writes(capture, m, {s["rank"]: s["pid"] for s in models}),
    )
    # one route record of each, and one of another process that was asked through a route
    asked = [(said["pid"], said["rank"]) for said in models]
    for pid, rank in [(1, 0), *asked]:
        record = {"pid": pid, "rank": rank, "errors": [], "routes": [route]}
        write_json(capture / f"route_attrs/route_attrs.{pid}.json", record)

    write_json(out / "preflight.json", {"stack": {"aiter": checked}})
    write_json(out / "baseline/results.json", measured)
    for repetition in ("1-A", "2-A"):
        folder = out / "baseline/repetitions" / repetition
        point = folder / workload.rsplit("/", 1)[-1] / f"c{concurrency}"
        write_json(point / "result.json", {"median_itl_ms": 12.5, "num_prompts": 480, "completed": 480})
        (point / "client.log").write_text("done\n")
        (folder / "server.log").write_text(arguments(framework, False, 30001) + server_lines(framework, rate))
    plan = {"workload": workload, "concurrency": concurrency, "commit": commit, "aiter_stack": "stack"}
    write_json(out / "plan.json", plan | {"framework": {"name": framework}, "gpus": len(models)})
    return out


@pytest.fixture(scope="module")
def complete(tmp_path_factory):
    return build("sglang", tmp_path_factory.mktemp("sglang"))


@pytest.fixture(scope="module")
def complete_vllm(tmp_path_factory):
    return build("vllm", tmp_path_factory.mktemp("vllm"))


@pytest.fixture
def sample(complete, tmp_path):
    return Path(shutil.copytree(complete, tmp_path / "out", symlinks=True))


@pytest.fixture(params=FRAMEWORKS)
def either(request, tmp_path):
    complete = request.getfixturevalue("complete" if request.param == "sglang" else "complete_vllm")
    return request.param, Path(shutil.copytree(complete, tmp_path / "out", symlinks=True))


def needs_aklr():
    """Skips where the tree's AKLR cannot load. Admission of a whole sample loads it, which takes torch and pydantic:
    the shepherd tests' job installs neither, and the job with CPU torch runs these files too."""
    pytest.importorskip("pydantic")
    pytest.importorskip("torch")


def admit(out):
    needs_aklr()
    record = out / "admission.json"
    code = admission.main([str(out / "plan.json"), str(out), str(record), "--tree", str(REPOSITORY)])
    document = json.loads(record.read_text())
    rows = {row["id"]: row for row in document["checks"]}
    return code, document, {name for name, row in rows.items() if not row["ok"]}, rows


def one_check(check, out):
    """One check alone, for what it can tell without the evidence check: (why it did not pass, or None; what it noted)."""
    plan = json.loads((out / "plan.json").read_text())
    run = SimpleNamespace(
        out=out, tree=REPOSITORY, plan=plan, framework=plan["framework"]["name"], recorded={}
    )
    try:
        check(run)
    except admission.Failed as failed:
        return str(failed), run.recorded
    return None, run.recorded


def all_logs(out):
    return [out / "capture/server/server.log", *baseline_logs(out)]


def baseline_logs(out):
    return sorted((out / "baseline/repetitions").glob("*/server.log"))


def rewrite(path, old, new):
    text = path.read_text()
    assert old in text, (old, text[:300])
    path.write_text(text.replace(old, new, 1))


def restate(path, said):
    """``path`` with the dict of its first statement of arguments replaced."""
    text, count = re.subn(
        r"((?:server_args=|non-default args: )).*", lambda m: m[1] + said, path.read_text(), count=1
    )
    assert count == 1
    path.write_text(text)


def say_again(path, old, new):
    """A second statement after the first, with ``old`` replaced by ``new``."""
    first = next(line for line in path.read_text().splitlines(keepends=True) if "{" in line)
    assert old in first
    path.write_text(path.read_text() + first.replace(old, new))


def started_with(out, change):
    """Both runs' records, and the manifest's account of them, with the launch command changed alike."""
    for path in (out / "capture/results.json", out / "baseline/results.json"):
        edit(path, lambda r: change(r["versions"]["A"]["launch"]["command"]))
    edit(
        out / "capture/manifest.json",
        lambda m: [change(m["launch"][n]["command"]) for n in ("profile", "baseline")],
    )


def drafted(out, architectures, served):
    """The SGLang sample of a server started with a draft, its config.json copied as the sampling program leaves it."""
    words = ["--speculative-algorithm", "NEXTN", "--speculative-draft-model-path", "/d"]
    started_with(out, lambda command: command.extend(words))
    printed = f"'speculative_algorithm': {served!r}, 'speculative_draft_model_path': '/d'"
    for path in all_logs(out):
        rewrite(path, "'batch': 48", f"'batch': 48, {printed}")
    data = json.dumps({"architectures": architectures}).encode()
    (out / "capture/draft_config.json").write_bytes(data)
    entry = {"file": "draft_config.json", "of": "/d", "sha256": hashlib.sha256(data).hexdigest()}
    entry["architectures"] = architectures
    edit(
        out / "capture/manifest.json", lambda m: m["launch"]["reported_arguments"].update(draft_config=entry)
    )


@needs_parts
@pytest.mark.parametrize(
    "architectures, served, copy, passes",
    [
        (GEMMA4, "FROZEN_KV_MTP", "kept", True),
        (ANOTHER, "EAGLE", "kept", True),
        (ANOTHER, "FROZEN_KV_MTP", "kept", False),
        (GEMMA4, "EAGLE", "kept", False),
        (GEMMA4, "FROZEN_KV_MTP", "removed", False),
        (
            ANOTHER,
            "FROZEN_KV_MTP",
            "altered",
            False,
        ),  # says Gemma 4 now, and is not the file the manifest describes
    ],
)
def test_the_drafts_own_config_decides_for_a_whole_sample(sample, architectures, served, copy, passes):
    drafted(sample, architectures, served)
    if copy == "removed":
        (sample / "capture/draft_config.json").unlink()
    elif copy == "altered":
        (sample / "capture/draft_config.json").write_text(json.dumps({"architectures": GEMMA4}))
    code, _, failed, rows = admit(sample)
    assert (code == 0, failed) == (passes, set() if passes else {"baseline_present"}), rows[
        "baseline_present"
    ]


@needs_parts
def test_a_complete_sample_passes_all_seven(either):
    framework, out = either
    code, document, failed, rows = admit(out)
    assert (code, failed) == (0, set()), {name: rows[name]["why"] for name in failed}
    assert tuple(rows) == ALL
    sums = registry.digest_of(out / "capture")
    step = verdicts.digest((out / "step_time.json").read_bytes())
    assert verdicts.admission_fault(document, sums, step) is None
    # vLLM prints what differs from its default; the one option that cannot be seen so is said to be unproven
    unproven = document["recorded"].get("launch_the_logs_cannot_prove")
    assert unproven == (["tensor_parallel_size=1"] if framework == "vllm" else None)
    shown = document["recorded"].get("defaults_the_sample_sources_show")
    if framework == "vllm":
        assert [(one["option"], one["value"]) for one in shown] == [("tensor_parallel_size", 1)]
        assert "vllm/config/parallel.py:2" in shown[0]["sources"]
    else:
        assert shown is None


@needs_parts
def test_what_the_sampling_could_not_check_of_the_graphs_is_recorded(sample):
    manifest = sample / "capture/manifest.json"
    said = ["the batch sizes of the draft extend graphs are not checked: the server's log lists none"]
    manifest.write_text(json.dumps(json.loads(manifest.read_text()) | {"graphs_unchecked": said}))
    code, document, failed, rows = admit(sample)
    assert (code, failed) == (0, set()), {name: rows[name]["why"] for name in failed}
    assert document["recorded"]["graphs_unchecked"] == said


@needs_parts
def test_an_image_aiter_without_a_commit_of_its_own_is_taken_at_the_dependency_checks(sample):
    """A package in an image may name no commit; the dependency checks list the image's, and the record says so."""
    of_the_image(sample)
    code, document, failed, rows = admit(sample)
    assert (code, failed) == (0, set()), {name: rows[name]["why"] for name in failed}
    assert "dependency checks' alone" in document["recorded"]["aiter_commit"]


# --- one thing wrong, all seven checks ------------------------------------------------------------------------------


def linked_file(out):
    (out / "capture/linked").symlink_to(out / "plan.json")


def another_batch(out):
    for log in baseline_logs(out):
        rewrite(log, "'batch': 48", "'batch': 512")


def no_aiter_block(out):
    edit(out / "capture/manifest.json", lambda m: m.pop("aiter"))


def lost_kernel_records(out):
    """The profiler dropped half of one rank's kernel records, and the listing counts what the file holds."""
    manifest = json.loads((out / "capture/manifest.json").read_text())
    listed = next(t for t in manifest["traces"] if t["phase"] == "decode" and not t["rank"])
    trace = out / "capture" / listed["file"]
    with gzip.open(trace, "rt") as file:
        document = json.load(file)
    events = document["traceEvents"]
    kernels = [i for i, event in enumerate(events) if event.get("cat") == "kernel"]
    gone = set(kernels[len(kernels) // 2 :])
    document["traceEvents"] = [event for i, event in enumerate(events) if i not in gone]
    trace.write_bytes(gzip.compress(json.dumps(document).encode()))
    listed |= {"kernels": len(kernels) - len(gone), "bytes": trace.stat().st_size}
    (out / "capture/manifest.json").write_text(json.dumps(manifest))


def slower_under_the_profiler(out):
    log = out / "capture/server/server.log"
    log.write_text(log.read_text().replace("(token/s): 3840.0", "(token/s): 3000.0"))


def no_latency(out):
    for result in out.glob("baseline/repetitions/*/*/*/result.json"):
        edit(result, lambda r: r.pop("median_itl_ms"))


def no_route_record(out):
    shutil.rmtree(out / "capture/route_attrs")


# a gate that did not pass leaves no usable step time, so the two go together
GATED = {"disturbance_gate", "step_time"}
ONE_WRONG = [
    (linked_file, {"sample_present"}, "holds links"),
    (another_batch, {"baseline_present"}, "different: .*given different batch"),
    (no_aiter_block, {"capture_check"}, "no aiter.source"),
    (lost_kernel_records, {"lost_kernels"}, "kernel"),
    (slower_under_the_profiler, GATED, "interference fail"),
    (no_latency, GATED, "duration not compared"),
    (no_route_record, {"route_record"}, "no route_attrs"),
]


def outcome_is(value):
    def change(out):
        def set_outcome(said):
            said.pop("outcome") if value is None else said.update(outcome=value)

        edit(out / "capture/results.json", set_outcome)

    return change


def one_record(change):
    def apply(out):
        edit(sorted(out.glob("capture/route_attrs/route_attrs.*.json"))[-1], change)

    return apply


def another_record(change):
    """Of the process that did not run the model."""

    def apply(out):
        edit(out / "capture/route_attrs/route_attrs.1.json", change)

    return apply


def no_record_of_one_process(out):
    sorted(out.glob("capture/route_attrs/route_attrs.*.json"))[-1].unlink()


def model_record(change):
    """The records of one process that ran the model: the preflight's of it and its own."""

    def apply(out):
        def last(document):
            said = [said for said in document["processes"] if said.get("model_process")][-1]
            own = out / f"capture/processes/process.{said['pid']}.json"
            change(said)
            edit(own, change)

        edit(out / "capture/server/preflight/runtime_check.json", last)

    return apply


def model_process_gone(out):
    def drop(document):
        models = [said for said in document["processes"] if said.get("model_process")]
        document["processes"].remove(models[-1])
        (out / f"capture/processes/process.{models[-1]['pid']}.json").unlink()

    edit(out / "capture/server/preflight/runtime_check.json", drop)


def route_without(key):
    return one_record(lambda r: r["routes"][0].update({key: ""}))


def aiter_path(value):
    def apply(out):
        edit(out / "capture/manifest.json", lambda m: m["aiter"].update(path=value))

    return apply


NOT_FINISHED_OR_NOT_RECORDED = [
    (outcome_is("failed"), "sample_present", "ended 'failed'"),
    (outcome_is("measured"), "sample_present", "ended 'measured'"),
    (outcome_is(None), "sample_present", "ended None"),
    (one_record(lambda r: r.update(routes=[])), "route_record", "records no route"),
    (one_record(lambda r: r.pop("routes")), "route_record", "records no route"),
    (another_record(lambda r: r.update(routes=[])), "route_record", "route_attrs.1.json records no route"),
    (one_record(lambda r: r.update(routes=[], errors=["no tool"])), "route_record", "says: no tool"),
    (no_record_of_one_process, "route_record", "left no route_attrs"),
    (one_record(lambda r: r.pop("errors")), "route_record", "does not list its errors"),
    (one_record(lambda r: r.update(errors="no tool")), "route_record", "does not list its errors"),
    (one_record(lambda r: r.pop("pid")), "route_record", "is not of the process"),
    (route_without("function"), "route_record", "without its kind, file or function"),
    (route_without("file"), "route_record", "without its kind, file or function"),
    (model_process_gone, "capture_check", "ranks, and"),
    (model_record(lambda r: r.update(model_process=False)), "capture_check", "ranks, and"),
    (model_record(lambda r: r.pop("imports")), "capture_check", "does not say where it loaded"),
    (model_record(lambda r: r["imports"].pop("aklr")), "capture_check", "where it loaded aklr"),
    (model_record(lambda r: r["plugin"].update(registered=False)), "capture_check", "plugin is registered"),
    (model_record(lambda r: r.pop("plugin")), "capture_check", "plugin is registered"),
    (model_record(lambda r: r["env"].pop("AKLR_DISABLE")), "capture_check", "AKLR_DISABLE is 0"),
    (aiter_path(123), "capture_check", "where the AITER was imported from"),
    (one_record(lambda r: r.pop("rank")), "route_record", "says no rank"),
]


@needs_parts
@pytest.mark.parametrize("framework", ["sglang", "vllm"])
@pytest.mark.parametrize("change, failing, why", NOT_FINISHED_OR_NOT_RECORDED)
def test_a_run_that_did_not_finish_or_record_is_kept_out(request, tmp_path, framework, change, failing, why):
    built = request.getfixturevalue("complete" if framework == "sglang" else "complete_vllm")
    out = Path(shutil.copytree(built, tmp_path / "out", symlinks=True))
    change(out)
    code, _, failed, rows = admit(out)
    assert code == 3 and failed == {failing} and why in rows[failing]["why"]


@needs_parts
@pytest.mark.parametrize("framework", ["sglang", "vllm"])
@pytest.mark.parametrize("value", [0, -1.0, float("nan"), True, "7.5"])
def test_a_time_no_token_can_take_gives_no_step_time(request, tmp_path, framework, value):
    built = request.getfixturevalue("complete" if framework == "sglang" else "complete_vllm")
    out = Path(shutil.copytree(built, tmp_path / "out", symlinks=True))
    first = sorted(out.glob("baseline/repetitions/1-A/*/*/result.json"))[0]
    edit(first, lambda r: r.update(median_itl_ms=value))
    code, _, failed, _ = admit(out)
    assert code == 3 and "step_time" in failed


@needs_parts
@pytest.mark.parametrize("framework", ["sglang", "vllm"])
def test_of_several_cards_a_process_without_a_rank_cannot_be_verified(request, tmp_path, framework):
    built = request.getfixturevalue("complete" if framework == "sglang" else "complete_vllm")
    out = Path(shutil.copytree(built, tmp_path / "out", symlinks=True))
    assert json.loads((out / "plan.json").read_text())["gpus"] > 1
    model_record(lambda r: r.pop("rank"))(out)
    code, _, failed, rows = admit(out)
    assert code == 3 and failed == {"capture_check", "route_record"}
    assert all("says no rank" in rows[name]["why"] for name in failed)


@needs_parts
@pytest.mark.parametrize("cards", [None, 0, "8"])
def test_a_plan_that_does_not_say_its_cards_cannot_be_verified(complete, tmp_path, cards):
    out = Path(shutil.copytree(complete, tmp_path / "out", symlinks=True))
    edit(out / "plan.json", lambda plan: plan.update(gpus=cards))
    code, _, failed, rows = admit(out)
    assert code == 3 and failed == {"capture_check", "route_record"}
    assert all("how many cards" in rows[name]["why"] for name in failed)


@needs_parts
def test_an_option_the_logs_cannot_prove_has_to_be_listed(complete_vllm, tmp_path):
    out = Path(shutil.copytree(complete_vllm, tmp_path / "out", symlinks=True))
    edit(out / "capture/manifest.json", lambda m: m["launch"]["reported_arguments"].pop("unproven"))
    code, _, failed, rows = admit(out)
    assert code == 3 and failed == {"baseline_present"} and "as unproven" in rows["baseline_present"]["why"]


@needs_parts
def test_errors_beside_routes_are_written_out(sample):
    one_record(lambda r: r.update(errors=["one value could not be read"]))(sample)
    code, record, _, _ = admit(sample)
    said = record["recorded"]["route_attr_errors"]
    assert code == 0 and len(said) == 1 and said[0].endswith("one value could not be read")


@needs_parts
@pytest.mark.parametrize("change, failing, why", ONE_WRONG)
def test_one_thing_wrong_keeps_the_sample_out(sample, change, failing, why):
    change(sample)
    code, document, failed, rows = admit(sample)
    assert (code, document["verdict"], failed) == (3, "fail", failing), {n: rows[n]["why"] for n in failed}
    said = " | ".join(rows[name]["why"] for name in sorted(failed))
    assert re.search(why, said), said


def test_every_check_has_a_sample_it_keeps_out():
    assert set().union(*(failing for _, failing, _ in ONE_WRONG)) == set(ALL)


@needs_parts
@pytest.mark.parametrize(
    "file, old, new, why",
    [
        ("vllm/config/parallel.py", "tensor_parallel_size: int", "tp: int", "declares no field"),
        ("vllm/config/parallel.py", "default=1, ge=1", "default=2, ge=1", "not the default"),
        ("vllm/config/parallel.py", "Field(default=1, ge=1)", "len(devices)", "made by a call"),
        ("vllm/engine/arg_utils.py", None, None, "cannot be read"),
    ],
)
def test_an_option_vllm_did_not_print_needs_the_sample_s_sources(
    complete_vllm, tmp_path, file, old, new, why
):
    out = Path(shutil.copytree(complete_vllm, tmp_path / "out", symlinks=True))
    if old is None:
        (out / "capture/sources/vllm" / file).unlink()
    else:
        rewritten(out / "capture/sources/vllm", file, old, new)
    said, noted = one_check(admission.baseline_present, out)
    # the manifest, written where the option was accepted, is said to disagree as well
    assert "cannot be verified: " in said and "tensor_parallel_size is not printed" in said, said
    assert why in said and "defaults_the_sample_sources_show" not in noted, said


@needs_parts
@pytest.mark.parametrize(
    "said",
    [
        "{}",
        "{'port': 1}",
        "{'port': 1, 'random_seed': 2, 'admin_api_key': None}",
        "{'model_path': '/m', 'model': '/m'}",
    ],
    ids=["empty", "the port only", "allowed ones only", "the model only"],
)
def test_statements_that_show_nothing_are_not_alike(either, said):
    """Three servers that print the same are not thereby shown to have been started the same."""
    _, out = either
    for log in all_logs(out):
        restate(log, said)
    code, _, failed, rows = admit(out)
    # of several cards the capture check reads the server's statement too, for its data parallel size
    assert code == 3 and {"baseline_present"} <= failed <= {"baseline_present", "capture_check"}, {
        name: rows[name]["why"] for name in failed
    }
    assert "cannot be verified" in rows["baseline_present"]["why"]


# --- the launches, check by check -----------------------------------------------------------------------------------


def one_run_only(out):
    shutil.rmtree(out / "baseline/repetitions/2-A")


def a_third_run(out):
    shutil.copytree(out / "baseline/repetitions/2-A", out / "baseline/repetitions/3-A")


def a_request_not_completed(out):
    for result in out.glob("baseline/repetitions/2-A/*/*/result.json"):
        edit(result, lambda r: r.update(completed=479))


def no_result(out):
    for result in out.glob("baseline/repetitions/1-A/*/*/result.json"):
        result.unlink()


def capture_says_another_later(out):
    say_again(out / "capture/server/server.log", "'trust_remote_code': True", "'trust_remote_code': False")


def a_run_says_another_later(out):
    say_again(baseline_logs(out)[0], "'trust_remote_code': True", "'trust_remote_code': False")


def cut_off_the_second_time(out):
    say_again(baseline_logs(out)[0], "'trust_remote_code': True", "'tru")


def another_value_in_one_run(out):
    rewrite(baseline_logs(out)[1], "'trust_remote_code': True", "'trust_remote_code': False")


def silent_captured_server(out):
    rewrite(out / "capture/server/server.log", admission.SAID[framework_of(out)], "started with ")


def silent_measured_server(out):
    rewrite(baseline_logs(out)[1], admission.SAID[framework_of(out)], "started with ")


def framework_of(out):
    return json.loads((out / "plan.json").read_text())["framework"]["name"]


def an_option_no_server_printed(out):
    started_with(out, lambda command: command.extend(["--not-printed", "3"]))


def an_option_the_servers_contradict(out):
    started_with(out, lambda command: command.__setitem__(command.index("16384"), "8192"))


def no_launch_block(out):
    edit(out / "capture/manifest.json", lambda m: m.pop("launch"))


def launches_said_apart(out):
    edit(out / "capture/manifest.json", lambda m: m["launch"].update(same_but_probes=False))


def launch_block_of_another_run(out):
    edit(out / "capture/manifest.json", lambda m: m["launch"]["baseline"].update(command=["other"]))


def no_reported_arguments(out):
    edit(out / "capture/manifest.json", lambda m: m["launch"].pop("reported_arguments"))


def other_reported_arguments(out):
    edit(
        out / "capture/manifest.json",
        lambda m: m["launch"]["reported_arguments"].update(differing_allowed=[]),
    )


def other_unproven_options(out):
    edit(
        out / "capture/manifest.json",
        lambda m: m["launch"]["reported_arguments"].update(unproven=["something"]),
    )


def another_command(out):
    edit(
        out / "baseline/results.json",
        lambda r: r["versions"]["A"]["launch"]["command"].append("--trust-remote-code"),
    )
    edit(
        out / "capture/manifest.json",
        lambda m: m["launch"]["baseline"]["command"].append("--trust-remote-code"),
    )


@needs_parts
@pytest.mark.parametrize(
    "change, why",
    [
        (one_run_only, "cannot be verified: the baseline is of 1-A, not of"),
        (a_third_run, "not of 1-A and 2-A"),
        (a_request_not_completed, "2-A completed 479 of 480"),
        (no_result, "1-A does not hold the one result.json"),
        (capture_says_another_later, "the captured server: .*two sets"),
        (a_run_says_another_later, "1-A: .*two sets"),
        (cut_off_the_second_time, "1-A: .*cannot be read"),
        (another_value_in_one_run, "different: .*2-A were given different trust_remote_code"),
        (silent_captured_server, "the captured server: .*does not say"),
        (silent_measured_server, "2-A: .*does not say"),
        (an_option_no_server_printed, "cannot be verified: .*not_printed is not printed"),
        (an_option_the_servers_contradict, "different: .*the command gives .* 8192, the server says 16384"),
        (no_launch_block, "no launch block"),
        (launches_said_apart, "launched alike"),
        (launch_block_of_another_run, "launch.baseline is not"),
        (no_reported_arguments, "no reported_arguments"),
        (other_reported_arguments, "reported_arguments are not what"),
        (other_unproven_options, "different: .*as unproven"),
        (another_command, "different: the launch commands differ"),
    ],
)
def test_a_baseline_that_does_not_stand_up_is_refused(either, change, why):
    _, out = either
    change(out)
    said, _ = one_check(admission.baseline_present, out)
    assert said is not None and re.search(why, said), said


@needs_parts
def test_the_same_statement_said_twice_is_one(either):
    _, out = either
    for log in all_logs(out):
        say_again(log, "'", "'")
    assert one_check(admission.baseline_present, out)[0] is None


OTHER = "9" * 40


def of_the_image(out):
    """The same sample on the image's AITER, whose package names no commit of its own."""
    edit(out / "plan.json", lambda p: p.update(aiter_stack="image"))
    edit(out / "preflight.json", lambda p: p["stack"]["aiter"].update({"from": "image"}))

    def image(manifest):
        manifest["aiter"] |= {"source": "image", "commit": None, "stack_commit": None}
        manifest["aiter"]["dependency_check"] |= {"from": "image"}

    edit(out / "capture/manifest.json", image)


def preflight(**said):
    return lambda out: edit(out / "preflight.json", lambda p: p["stack"]["aiter"].update(said))


def machine(**said):
    return lambda out: edit(
        out / "capture/manifest.json", lambda m: m["aiter"]["dependency_check"].update(said)
    )


def served(**said):
    return lambda out: edit(out / "capture/manifest.json", lambda m: m["aiter"].update(said))


def no_machine_check(out):
    edit(out / "capture/manifest.json", lambda m: m["aiter"].pop("dependency_check"))


def planned_image(out):
    edit(out / "plan.json", lambda p: p.update(aiter_stack="image"))


# one record changed at a time, whichever AITER served
ONE_RECORD = [
    (preflight(commit=OTHER), "different: .*commit: preflight.json 999"),
    (preflight(version="0.0.1"), "different: .*version: .*preflight.json 0.0.1"),
    (preflight(commit=None), "cannot be verified: .*preflight.json names no AITER commit"),
    (preflight(version=None), "cannot be verified: .*preflight.json names no AITER version"),
    (machine(commit=OTHER), "different: .*commit"),
    (machine(commit=None), "cannot be verified: .*machine's dependency check names no AITER commit"),
    (machine(version="0.0.1"), "different: .*version"),
    (machine(version=None), "cannot be verified: .*machine's dependency check names no AITER version"),
    (served(commit=OTHER), "different: .*commit"),
    (served(version="0.0.1"), "different: .*version"),
    (served(version=None), "cannot be verified: .*manifest.aiter names no AITER version"),
    (served(path=None), "cannot be verified: .*imported from"),
    (no_machine_check, "cannot be verified"),
    (no_aiter_block, "no aiter.source"),
]


def every_record(commit):
    """The manifest and both dependency checks name ``commit``: only the tree's stack.json can tell."""

    def change(out):
        preflight(commit=commit)(out)
        machine(commit=commit)(out)
        served(commit=commit, stack_commit=commit)(out)

    return change


STACK_ONLY = [
    (planned_image, "different: .*plan.aiter_stack image"),
    (served(commit=None), "cannot be verified: .*the served AITER names no commit"),
    (served(stack_commit=None), "cannot be verified: .*stack_commit names no commit"),
    (served(stack_commit=OTHER), "different: .*stack_commit is commit 999.*stack.json"),
    (served(commit=OTHER, stack_commit=OTHER), "different: .*the served AITER is commit 999.*stack.json"),
    (every_record(OTHER), "different: the served AITER is commit 999.*stack.json"),
]


@needs_parts
@pytest.mark.parametrize("change, why", ONE_RECORD)
@pytest.mark.parametrize("source", ["image", "stack"])
def test_an_aiter_that_is_not_accounted_for_is_refused(sample, source, change, why):
    if source == "image":
        of_the_image(sample)
    change(sample)
    said, _ = one_check(admission.capture_check, sample)
    assert said is not None and re.search(why, said), said


@needs_parts
@pytest.mark.parametrize("change, why", STACK_ONLY)
def test_a_stack_aiter_has_to_be_stack_jsons(either, change, why):
    _, out = either
    change(out)
    said, _ = one_check(admission.capture_check, out)
    assert said is not None and re.search(why, said), said


def test_without_a_plan_that_settles_the_sample_nothing_is_judged(tmp_path):
    write_json(tmp_path / "plan.json", {"workload": "a/b/c/d", "framework": {"name": "sglang"}})
    arguments_ = [
        str(tmp_path / "plan.json"),
        str(tmp_path),
        str(tmp_path / "admission.json"),
        "--tree",
        str(REPOSITORY),
    ]
    assert admission.main(arguments_) == 2
    assert not (tmp_path / "admission.json").exists()


def record_files(out):
    return sorted(
        out.glob("capture/processes/process.*.json"), key=lambda path: json.loads(path.read_text())["rank"]
    )


def records(*changes):
    """Each change to the own record of the process of its rank."""

    def apply(out):
        for path, change in zip(record_files(out), changes):
            if change:
                edit(path, change)

    return apply


def says(**values):
    return lambda record: record.update(values)


def listing(change):
    def apply(out):
        def on(manifest):
            change(out / "capture", manifest)

        edit(out / "capture/manifest.json", on)

    return apply


def first_listing(manifest):
    """The traces of one phase and kind of window."""
    if "traces" in manifest:
        phase = manifest["traces"][0]["phase"]
        return manifest["traces"], [t for t in manifest["traces"] if t["phase"] == phase]
    return manifest["windows"][0]["traces"], manifest["windows"][0]["traces"]


def a_trace_not_listed(folder, manifest):
    listed, group = first_listing(manifest)
    listed.remove(group[-1])


def one_file_listed_twice(folder, manifest):
    _, group = first_listing(manifest)
    group[-1].update(file=group[0]["file"], bytes=group[0]["bytes"])


def one_cards_trace_copied_as_anothers(folder, manifest):
    _, group = first_listing(manifest)
    (folder / group[-1]["file"]).write_bytes((folder / group[0]["file"]).read_bytes())
    group[-1]["bytes"] = group[0]["bytes"]


def one_cards_trace_passed_off_as_anothers(folder, manifest):
    """The copy says the other's rank; its events are still under the first's pid."""
    _, group = first_listing(manifest)
    path = folder / group[-1]["file"]
    rank = json.loads(gzip.decompress(path.read_bytes()))["distributedInfo"]["rank"]
    path.write_bytes((folder / group[0]["file"]).read_bytes())
    group[-1]["bytes"] = trace_edit(path, lambda document: document["distributedInfo"].update(rank=rank))


def ranks_swapped_in_the_listing(folder, manifest):
    """The files stay as written. A listing without ranks gives them in the files' names, which are swapped instead."""
    _, group = first_listing(manifest)
    one, other = group[:2]
    if "rank" in one:
        one["rank"], other["rank"] = other["rank"], one["rank"]
        return
    paths = [folder / trace["file"] for trace in (one, other)]
    held = [path.read_bytes() for path in paths]
    for path, content in zip(paths, reversed(held)):
        path.write_bytes(content)
    one["bytes"], other["bytes"] = other["bytes"], one["bytes"]


def a_trace_of_an_unknown_process(folder, manifest):
    listed, group = first_listing(manifest)
    source = folder / group[0]["file"]
    other = source.with_name(f"extra_{source.name}")
    other.write_bytes(source.read_bytes())
    size = trace_edit(other, lambda document: of_process(document, 999))
    listed.append(group[0] | {"file": str(other.relative_to(folder)), "bytes": size})


def in_two_traces(change):
    """``change(one document, the other's)`` to the first two traces of one phase and kind of window."""

    def apply(folder, manifest):
        _, group = first_listing(manifest)
        paths = [folder / trace["file"] for trace in group[:2]]
        documents = [json.loads(gzip.decompress(path.read_bytes())) for path in paths]
        change(*documents)
        for trace, path, document in zip(group, paths, documents):
            path.write_bytes(gzip.compress(json.dumps(document).encode(), mtime=0))
            trace["bytes"] = path.stat().st_size

    return apply


def ranks_swapped_in_the_files(first, second):
    one, other = first["distributedInfo"], second["distributedInfo"]
    one["rank"], other["rank"] = other["rank"], one["rank"]


def no_distributed_info(first, second):
    del first["distributedInfo"]


def another_record_of_a_model_process(out):
    said = json.loads(record_files(out)[0].read_text())
    write_json(out / "capture/processes/process.999.json", said | {"pid": 999, "cards": ["uuid-other"]})


def route_ranks_swapped(out):
    one, other = sorted(out.glob("capture/route_attrs/route_attrs.*.json"))[-2:]
    ranks = [json.loads(path.read_text())["rank"] for path in (one, other)]
    for path, rank in zip((one, other), reversed(ranks)):
        edit(path, says(rank=rank))


def two_worlds_joined(out):
    """Two worlds of half the cards, under a server that says it was given no data parallel size."""
    paths = record_files(out)
    half = len(paths) // 2
    for number, path in enumerate(paths):
        edit(path, says(world_size=half, rank=number % half))


def records_gone(out):
    shutil.rmtree(out / "capture/processes")


NOT_ONE_PROCESS_A_CARD = [
    (lambda out: record_files(out)[-1].unlink(), "capture_check", "left no record of its own"),
    (records_gone, "capture_check", "left no record of its own"),
    (another_record_of_a_model_process, "capture_check", "processes have a record"),
    (records(None, says(rank=0)), "capture_check", "say the ranks"),
    (records(None, says(rank=None)), "capture_check", "says no rank"),
    (records(None, says(rank="1")), "capture_check", "says no rank"),
    (records(None, says(rank=True)), "capture_check", "says no rank"),
    (records(None, says(world_size=1)), "capture_check", "say world sizes"),
    (records(None, lambda r: r.pop("world_size")), "capture_check", "says no world size"),
    (two_worlds_joined, "capture_check", "data parallel size"),
    (records(says(cards=None)), "capture_check", "does not say which card"),
    (records(says(cards=[])), "capture_check", "does not say which card"),
    (records(says(cards=["uuid-0", "uuid-other"])), "capture_check", "held 2 cards"),
    (records(None, says(cards=["uuid-0"])), "capture_check", "ran on one card"),
    (listing(a_trace_not_listed), "capture_check", "files for"),
    (listing(one_file_listed_twice), "capture_check", "files for"),
    (listing(one_cards_trace_copied_as_anothers), "capture_check", "says rank 0"),
    (listing(one_cards_trace_passed_off_as_anothers), "capture_check", "(pid, rank)"),
    (listing(a_trace_of_an_unknown_process), "capture_check", "files for"),
    (listing(in_two_traces(ranks_swapped_in_the_files)), "capture_check", "rank"),
    (listing(in_two_traces(no_distributed_info)), "capture_check", "does not say its rank"),
    (listing(ranks_swapped_in_the_listing), "capture_check", "is listed as rank"),
    (route_ranks_swapped, "route_record", "and the process's record"),
]


@needs_parts
@pytest.mark.parametrize("framework", ["sglang", "vllm"])
@pytest.mark.parametrize("change, failing, why", NOT_ONE_PROCESS_A_CARD)
def test_of_several_cards_every_record_is_one_process_a_card(
    request, tmp_path, framework, change, failing, why
):
    built = request.getfixturevalue("complete" if framework == "sglang" else "complete_vllm")
    out = Path(shutil.copytree(built, tmp_path / "out", symlinks=True))
    change(out)
    code, _, failed, rows = admit(out)
    assert code == 3 and failing in failed and why in rows[failing]["why"], rows.get(failing)


@needs_parts
def test_of_several_cards_every_graph_is_captured_once_by_each(complete, tmp_path):
    out = Path(shutil.copytree(complete, tmp_path / "out", symlinks=True))
    edit(out / "capture/manifest.json", lambda m: m["graph_captures"].pop())
    code, _, failed, rows = admit(out)
    assert code == 3 and failed == {"capture_check"} and "captures of" in rows["capture_check"]["why"]


def one_card(out):
    edit(out / "plan.json", says(gpus=1))


def no_card_and_no_rank(out):
    for path in record_files(out):
        edit(path, says(cards=None, rank=None, world_size=None))


def only_the_preflights_records(out):
    records_gone(out)


def with_processes_that_ran_no_model(out):
    for number in (1, 2):
        said = {"pid": 900 + number, "model_process": False}
        write_json(out / f"capture/processes/process.{900 + number}.json", said)


@needs_parts
@pytest.mark.parametrize("framework", ["sglang", "vllm"])
@pytest.mark.parametrize(
    "change", [no_card_and_no_rank, only_the_preflights_records, with_processes_that_ran_no_model]
)
def test_of_one_card_no_record_has_to_say_its_card_or_rank(request, tmp_path, framework, change):
    built = request.getfixturevalue("complete" if framework == "sglang" else "complete_vllm")
    out = Path(shutil.copytree(built, tmp_path / "out", symlinks=True))
    one_card(out)
    change(out)
    code, _, failed, rows = admit(out)
    assert code == 0 and not failed, {name: rows[name]["why"] for name in failed}

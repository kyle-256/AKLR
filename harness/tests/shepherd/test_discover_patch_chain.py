"""One command from a sample to checked patches: every question ends at one level, only a taken and matching change
goes on to a kernel target, and a builder is asked only where the check could not call the function."""

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover.patch import baseline_check, calls, chain, handoff, verify, write  # noqa: E402

CHECKED = {
    "served": {"verdict": "taken", "kernel_state": ["served"]},
    "wired_kernel": {"verdict": "taken", "kernel_state": ["not_qualified"]},
    "wired_native": {"verdict": "taken", "kernel_state": ["no_workload"]},
    "wrong_numbers": {"verdict": "not_taken", "wiring": "taken", "numbers": {"status": "differ"}},
    "numbers_unchecked": {
        "verdict": "undecided",
        "wiring": "taken",
        "numbers": {"status": "unchecked"},
        "kernel_state": ["served"],
    },
    "not_taken": {"verdict": "not_taken"},
    "undecided": {"verdict": "undecided"},
}


@pytest.mark.parametrize("level", sorted(CHECKED))
def test_each_outcome_of_the_writer_has_its_own_level(level):
    outcome = write.outcome_of(b"patch", {"applied": True} | CHECKED[level])
    assert chain.LEVELS[outcome] == level


def test_only_a_route_without_a_usable_kernel_wants_a_kernel_target():
    wanted = {chain.LEVELS[write.outcome_of(b"p", {"applied": True} | c)] for c in CHECKED.values()}
    assert set(chain.WANTS_KERNEL) == {"wired_kernel", "wired_native"} <= wanted
    assert not set(chain.WANTS_KERNEL) & {"wrong_numbers", "numbers_unchecked", "served"}


@pytest.mark.parametrize(
    ("states", "level"), [(["no_workload"], "wired_native"), (["not_measured"], "wired_kernel")]
)
def test_a_missing_kernel_is_wanted_also_where_the_numbers_were_not_compared(states, level):
    checked = CHECKED["numbers_unchecked"] | {"applied": True, "kernel_state": states}
    assert chain.LEVELS[write.outcome_of(b"p", checked)] == level


def test_the_summary_keeps_every_question_and_says_why_one_was_not_handed_over():
    index = [
        {"id": "a-q1", "handed_over": True},
        {"id": "a-q2", "handed_over": False, "why": "the plugin rule: replaces_aiter"},
        {"id": "a-q3", "handed_over": True},
    ]
    rows = [{"id": "a-q1", "outcome": "wired_still_native"}]
    said = chain.summarize(index, rows, ["a-q1"])
    assert [(r["id"], r["level"]) for r in said] == [
        ("a-q1", "wired_native"),
        ("a-q2", "not_handed_over"),
        ("a-q3", "not_asked"),
    ]
    assert said[1]["why"] == "the plugin rule: replaces_aiter" and "--only" in said[2]["why"]
    assert all(r["why"] for r in said) and "a-q2" in chain.table(said)
    assert chain.totals(said) == "3 rows: not_asked 1, not_handed_over 1, wired_native 1"


def test_the_table_says_how_numbers_that_were_not_compared_can_be():
    rows = [
        {"id": "a", "level": "numbers_unchecked", "numbers": {"status": "unchecked", "cannot": "host"}},
        {"id": "b", "level": "served", "numbers": {"status": "match"}},
        {"id": "c", "level": "numbers_unchecked", "numbers": {"status": "unchecked", "cannot": "not a kind"}},
    ]
    said = chain.table(rows)
    assert "| unchecked (host) |" in said and "- `host`: " in said
    assert "not a kind" not in said and "- `other`" not in said and "- `no_reference`" not in said
    assert "Numbers not compared" not in chain.table(rows[1:2])


def test_the_builder_is_asked_only_where_the_function_could_not_be_called(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(
        chain.calls, "main", lambda options: asked.extend(options[options.index("--only") + 1 :])
    )
    rows = [
        {"id": "q1", "verdict": "undecided", "why": f"{chain.NEEDS_BUILDER} 'self' of Layer.forward"},
        {"id": "q2", "verdict": "undecided", "why": "AKLR takes the call and its numbers are not checked"},
        {"id": "q3", "verdict": "not_taken", "why": "no route hooks x"},
    ]
    args = chain.arguments(
        ["--pack", "p", "--capture", "c", "--tree", "t", "--engine-source", "e", "--image", "i", "--out", "o"]
    )
    assert chain.with_built_arguments(args, "base", tmp_path, rows) == {}
    assert asked == ["q1"]


def test_arguments_after_two_dashes_go_to_the_diagnosis():
    required = ["--pack", "p", "--capture", "c", "--tree", "t", "--engine-source", "e", "--image", "i"]
    args = chain.arguments([*required, "--out", "o", "--", "--parallel", "2"])
    assert args.rest == ["--parallel", "2"]


def test_a_tree_with_local_changes_is_not_read(tmp_path):
    git = ["git", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q"], check=True)
    (tmp_path / "a").write_text("1\n")
    subprocess.run([*git, "add", "a"], check=True)
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, *identity, "commit", "-qm", "a"], check=True)
    assert len(chain.head_of(tmp_path)) == 40
    (tmp_path / "a").write_text("2\n")
    with pytest.raises(SystemExit):
        chain.head_of(tmp_path)


def test_the_handoff_of_two_phases_is_one_directory_of_targets(tmp_path, monkeypatch):
    pack = tmp_path / "pack"
    for phase in ("decode", "prefill"):
        (pack / phase / "evidence").mkdir(parents=True)
        (pack / phase / "evidence/index.json").write_text("{}")
        (tmp_path / "ran" / phase).mkdir(parents=True)
    (tmp_path / "ran/decode/reviewed.json").write_text("{}")

    def handoff(options):
        out = Path(options[options.index("--out") + 1])
        (out / "decode-q1").mkdir(parents=True)
        rows = [
            {"id": "decode-q1", "handed_over": True},
            {"id": "decode-q2", "handed_over": False, "why": "no"},
        ]
        (out / "index.json").write_text(json.dumps(rows))

    monkeypatch.setattr(chain.handoff, "main", handoff)
    args = chain.arguments(
        [
            "--pack",
            str(pack),
            "--capture",
            "c",
            "--tree",
            "t",
            "--engine-source",
            "e",
            "--image",
            "i",
            "--out",
            "o",
        ]
    )
    (tmp_path / "out").mkdir()
    index = chain.hand_over(args, tmp_path / "ran", tmp_path / "out")
    assert [r["id"] for r in index] == ["decode-q1", "decode-q2", "prefill"]
    assert (tmp_path / "out/targets/decode-q1").is_dir()
    assert json.loads((tmp_path / "out/targets/index.json").read_text()) == index


def test_the_summary_says_what_a_person_put_in_and_what_each_step_used(tmp_path):
    args = chain.arguments(
        ["--capture", "c", "--tree", "t", "--engine-source", "e", "--image", "i", "--out", "o"]
    )
    assert chain.given_by_hand(args) == []
    args.run, args.only = "earlier", ["a-q1"]
    given = chain.given_by_hand(args)
    assert len(given) == 2 and "--run" in given[0] and "a-q1" in given[1]
    (tmp_path / "write").mkdir()
    (tmp_path / "write/rows.json").write_text(json.dumps({"model_use": {"used": {"input_tokens": 5}}}))
    assert chain.model_use(tmp_path, tmp_path) == {"writing": {"input_tokens": 5}}
    steps = chain.Steps()
    with pytest.raises(SystemExit), steps("diagnosis"):
        raise SystemExit("stopped")
    record = {"steps": steps.rows, "model_use": {}, "given_by_a_person": given}
    assert "| diagnosis |" in chain.steps_table(record) and "--only" in chain.steps_table(record)


def asked(tmp_path, identifier, line=2, params=None, shapes="hidden [48, 8]"):
    takeover = {"contract": "gemm@1.0", "params": params or {"a": "hidden", "b": "weight"}}
    site = {"file": "engine/layers.py", "line": line, "function": "Head.forward"}
    here = tmp_path / identifier
    here.mkdir()
    (here / "case.json").write_text(json.dumps({"call_site": site, "takeover": takeover}))
    (here / "target.json").write_text(json.dumps({"hotspot": {"shapes": shapes, "dtypes": "hidden bf16"}}))


def test_questions_of_one_site_get_one_writer(tmp_path):
    asked(tmp_path, "decode-q1")
    asked(tmp_path, "decode-q2", line=9)
    asked(tmp_path, "decode-q3", params={"a": "hidden", "b": "other"})
    asked(tmp_path, "prefill-q1", shapes="hidden [4096, 8]")
    ids = ["decode-q1", "decode-q2", "decode-q3", "prefill-q1"]
    groups = write.same_change(tmp_path, ids)
    assert groups == {
        "decode-q1": ["decode-q1", "prefill-q1"],
        "decode-q2": ["decode-q2"],
        "decode-q3": ["decode-q3"],
    }
    assert "[4096, 8]" in write.prompt_of(tmp_path, groups["decode-q1"])
    assert "other sampled calls" not in write.prompt_of(tmp_path, groups["decode-q2"])


def test_a_question_answered_by_anothers_change_keeps_its_own_verdict(tmp_path, monkeypatch):
    asked(tmp_path, "decode-q1")
    asked(tmp_path, "prefill-q1")
    said = {"applied": True} | CHECKED["not_taken"]
    monkeypatch.setattr(write.verify, "check", lambda *a, **k: said)
    args = argparse.Namespace(targets=tmp_path, repo="repo", base="base", image="image", aiter_repo=None)
    out = tmp_path / "out"
    out.mkdir()
    change = {"agent": {"output_tokens": 7}, "patch": b"patch", "stat": {"files": 1}, "tests": {"exit": 0}}
    first = write.checked_row(args, out, change, "decode-q1", "decode-q1")
    second = write.checked_row(args, out, change, "decode-q1", "prefill-q1")
    assert first["agent"] and "written_with" not in first
    assert second["written_with"] == "decode-q1" and "agent" not in second
    assert second["outcome"] == "not_taken" and second["tests"] == {"exit": 0}
    assert (out / "prefill-q1/plugin.patch").read_bytes() == b"patch"


def test_the_diagnosis_gets_the_sandbox_user_the_writers_get(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        chain.subprocess,
        "run",
        lambda command, **k: seen.append(command) or subprocess.CompletedProcess([], 0),
    )
    given = [
        "--pack",
        "p",
        "--capture",
        "c",
        "--tree",
        "t",
        "--engine-source",
        "e",
        "--image",
        "i",
        "--out",
        "o",
    ]
    chain.diagnose(chain.arguments([*given, "--sandbox-uid", "4000"]), tmp_path / "run")
    assert seen[0][seen[0].index("--sandbox-uid") + 1] == "4000"
    assert chain.run.arguments(
        ["--pack", "p", "--out", "o", "--tree", "t", "--sandbox-uid", "4000"]
    ).sandbox_uid
    chain.diagnose(chain.arguments(given), tmp_path / "run")
    assert "--sandbox-uid" not in seen[1]


def test_a_writer_that_reached_no_model_is_not_a_patch_that_was_not_written(tmp_path):
    record = {"exit": 1, "models": [], "seconds": 3, "outside": [], "answer": None}
    record["result"] = {"result": "API Error: Connection refused"}
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    out.mkdir()
    change = write.written_change(None, None, work, out, dict(record), "decode-q1")
    assert "reached no model" in change["refused"] and "Connection refused" in change["refused"]
    assert write.never_answered(record | {"exit": 0}) is None
    assert write.never_answered(record | {"models": ["m"]}) is None


def test_without_a_pack_one_is_built_from_the_sources_the_sample_carries(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(chain.job, "pack_sample", lambda entry, out: asked.append((entry, out)))
    (tmp_path / "sources/sglang").mkdir(parents=True)
    given = ["--capture", str(tmp_path), "--tree", "t", "--engine-source", "e", "--image", "i", "--out", "o"]
    args = chain.arguments([*given, "--aiter-stack", "image", "--regression"])
    chain.build_pack(args, tmp_path / "pack")
    entry, out = asked[0]
    assert entry["sglang"]["path"] == str(tmp_path / "sources/sglang")
    assert entry["aiter"]["path"] == str(tmp_path / "sources/aiter")
    assert entry["aiter_stack"] == "image" and entry["kind"] == "regression" and out == tmp_path / "pack"
    assert [w.split()[-1] for w in chain.given_by_hand(args)] == ["image)", "(--regression)"]

    def refuse(entry, out):
        raise chain.job.Failed("completeness gate", "the sample did not pass the completeness gate")

    monkeypatch.setattr(chain.job, "pack_sample", refuse)
    with pytest.raises(SystemExit, match="did not pass"):
        chain.build_pack(chain.arguments(given), tmp_path / "pack")


def test_the_writers_read_the_engine_the_sample_carries_unless_told_another(tmp_path):
    given = ["--capture", str(tmp_path), "--tree", "t", "--image", "i", "--out", "o"]
    (tmp_path / "sources/sglang").mkdir(parents=True)
    assert chain.arguments(given).engine_source == str(tmp_path / "sources/sglang/sglang")
    assert chain.arguments([*given, "--engine-source", "e"]).engine_source == "e"


def test_a_wrong_image_stops_the_run_before_anything_is_built_or_asked(tmp_path, monkeypatch):
    built = []
    monkeypatch.setattr(chain, "build_pack", lambda *a: built.append(a))
    monkeypatch.setattr(chain, "head_of", lambda tree: "0" * 40)
    (tmp_path / "image/rootfs").mkdir(parents=True)
    given = ["--capture", "c", "--tree", str(tmp_path), "--image", str(tmp_path / "image")]
    with pytest.raises(SystemExit, match="does not hold config.json"):
        chain.main([*given, "--out", str(tmp_path / "out")])
    assert not built and not (tmp_path / "out").exists()
    (tmp_path / "image/config.json").write_text("{}")
    assert chain.image_fault(tmp_path / "image") is None
    assert "rootfs/ and config.json" in chain.image_fault(tmp_path / "nowhere")


def test_a_stopped_diagnosis_says_why(tmp_path, monkeypatch):
    monkeypatch.setattr(chain.subprocess, "run", lambda command, **k: subprocess.CompletedProcess([], 1))
    args = chain.arguments(
        ["--pack", "p", "--capture", "c", "--tree", "t", "--engine-source", "e", "--image", "i", "--out", "o"]
    )
    (tmp_path / "run_record.json").write_text(json.dumps({"stopped": "no model: neither a socket nor a key"}))
    with pytest.raises(SystemExit) as stopped:
        chain.diagnose(args, tmp_path)
    assert "no model: neither" in str(stopped.value) and f"--resume {tmp_path}" in str(stopped.value)
    (tmp_path / "run_record.json").unlink()
    with pytest.raises(SystemExit, match="left no run_record.json"):
        chain.diagnose(args, tmp_path)


def test_one_switch_reaches_the_diagnosis_the_writers_and_the_builders(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        chain.subprocess,
        "run",
        lambda command, **k: seen.append(command) or subprocess.CompletedProcess([], 0),
    )
    args = chain.arguments(
        [
            *[
                "--pack",
                "p",
                "--capture",
                "c",
                "--tree",
                "t",
                "--engine-source",
                "e",
                "--image",
                "i",
                "--out",
                "o",
            ],
            "--parallel",
            "1",
        ]
    )
    chain.diagnose(args, tmp_path)
    for command in (seen[0], chain.agents_options(args)):
        assert command[command.index("--parallel") + 1] == "1"


class Asked(Exception):
    pass


@pytest.mark.parametrize("step", [write, calls])
def test_the_agents_of_a_step_run_as_many_at_once_as_it_is_told(tmp_path, monkeypatch, step):
    class Stage:
        root = tmp_path

        def add_tool(self, *a):
            pass

        def add_input(self, *a):
            pass

        def remove(self):
            pass

    class Budget:
        def keep(self, path):
            pass

    def run_agents(*args, **options):
        raise Asked(options["parallel"])

    monkeypatch.setattr(step.sandbox, "Stage", Stage)
    monkeypatch.setattr(step.agents, "startup_fault", lambda *a: None)
    monkeypatch.setattr(step.agents, "run_agents", run_agents)
    monkeypatch.setattr(step.endpoint, "credentials", lambda environment: ("u", "k", False))
    monkeypatch.setattr(step.endpoint.Budget, "of", Budget)
    monkeypatch.setattr(step.endpoint, "start_endpoint", lambda *a: argparse.Namespace(shutdown=lambda: None))
    if step is write:
        monkeypatch.setattr(write, "handed_over", lambda targets, only: ["q"])
        monkeypatch.setattr(write, "export", lambda *a: None)
        monkeypatch.setattr(write, "tar_of", lambda *a: b"")
        monkeypatch.setattr(write, "same_change", lambda *a: {"q": ["q"]})
        monkeypatch.setattr(write, "prompt_of", lambda *a: "")
    else:
        monkeypatch.setattr(calls, "asked", lambda case: {})
        (tmp_path / "q").mkdir()
        (tmp_path / "q/case.json").write_text("{}")
    given = ["--repo", "r", "--base", "b", "--engine-source", "e", "--image", "i", "--only", "q"]
    given += ["--targets", str(tmp_path), "--out", str(tmp_path / "out")]
    with pytest.raises(Asked, match="^1$"):
        step.main([*given, "--parallel", "1"])


def test_every_module_the_check_imports_inside_the_image_is_copied_there():
    here = Path(verify.__file__).parent
    found, todo = set(), ["verify_in_image"]
    while todo:
        name = todo.pop()
        found.add(f"{name}.py")
        for node in ast.walk(ast.parse((here / f"{name}.py").read_text())):
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = [a.name for a in node.names] + [getattr(node, "module", None)]
                todo += [n for n in names if n and (here / f"{n}.py").is_file() and f"{n}.py" not in found]
    assert found == set(verify.IN_IMAGE)
    assert baseline_check.VIEWS and callable(baseline_check.baseline_check)


def test_no_agent_is_started_where_the_check_cannot_import_the_routes(tmp_path, monkeypatch):
    (tmp_path / "targets/a-q1").mkdir(parents=True)
    (tmp_path / "targets/a-q1/case.json").write_text("{}")
    args = argparse.Namespace(only=None, tree="t", image="i", aiter_repo=None)
    index = [{"id": "a-q1", "handed_over": True}]
    failing = [
        {"verdict": "undecided", "why": "the tree's routes do not import in the image", "log": ["E: x"]},
        {
            "verdict": "undecided",
            "why": "the AITER of the check is not the sample's",
            "aiter": {"from": None},
        },
        {"verdict": "undecided", "why": "the check ended with exit 1", "aiter": {"from": "image"}},
    ]
    for said in failing:
        monkeypatch.setattr(chain.verify, "check", lambda *a, said=said, **k: said)
        with pytest.raises(SystemExit, match="no agent was started"):
            chain.check_environment(args, "base", tmp_path, index)
    # a question the check cannot put together is that question's own
    said = {"verdict": "undecided", "why": "no function 'f' in the image", "aiter": {"from": "image"}}
    monkeypatch.setattr(chain.verify, "check", lambda *a, **k: said)
    chain.check_environment(args, "base", tmp_path, index)
    assert json.loads((tmp_path / "environment.json").read_text()) == said


def test_the_writers_are_not_started_before_the_environment_is_checked(tmp_path, monkeypatch):
    wrote = []
    monkeypatch.setattr(chain, "image_fault", lambda image: None)
    monkeypatch.setattr(chain, "head_of", lambda tree: "0" * 40)
    monkeypatch.setattr(chain, "hand_over", lambda args, ran, out: [])

    def cannot(*a):
        raise SystemExit("the check cannot run here")

    monkeypatch.setattr(chain, "check_environment", cannot)
    monkeypatch.setattr(chain.write, "main", wrote.append)
    given = ["--capture", "c", "--tree", str(tmp_path), "--image", "i", "--engine-source", "e"]
    with pytest.raises(SystemExit, match="cannot run here"):
        chain.main([*given, "--pack", "p", "--run", "r", "--out", str(tmp_path / "out")])
    assert not wrote


def test_the_builders_get_what_the_writers_left_of_the_budget(tmp_path):
    weights = {"cache_read": 0.1}
    limits = {"requests": 10, "weighted_input_tokens": 100, "weights": weights}
    (tmp_path / "budget.json").write_text(json.dumps(limits))
    used = {"requests": 4, "weighted_input_tokens": 40}
    (tmp_path / "rows.json").write_text(json.dumps({"model_use": {"used": used}}))
    left = chain.budget_left(tmp_path / "budget.json", tmp_path / "rows.json")
    assert left == {"requests": 6, "weighted_input_tokens": 60, "weights": weights}
    (tmp_path / "rows.json").write_text(json.dumps({"model_use": {"used": {"requests": 10}}}))
    assert chain.budget_left(tmp_path / "budget.json", tmp_path / "rows.json") is None


def test_the_case_takes_the_start_command_that_the_sample_records(tmp_path):
    recipes = tmp_path / "benchmarks/e2e_perf/recipes/Any/mi355x/sglang"
    recipes.mkdir(parents=True)
    launch = {"command": ["serve", "--of-the-recipe"], "env": {"A": "1"}}
    (recipes / "serving.one.json").write_text(json.dumps({"launch": launch}))
    listed, unlisted = "one/mi355x/sglang/8k1k", "two/mi355x/sglang/8k1k"
    sampled = {"baseline": {"command": ["serve", "--as-sampled"]}}
    said = handoff.server_of(tmp_path, {"workload": listed, "launch": sampled})
    assert (said["command"], said["env"], said["command_of"]) == (
        ["serve", "--as-sampled"],
        {"A": "1"},
        "sample",
    )
    said = handoff.server_of(tmp_path, {"workload": listed})
    assert (said["command"], said["command_of"]) == (["serve", "--of-the-recipe"], "recipe")
    # a model that no recipe of the tree has is started as its sample was
    said = handoff.server_of(tmp_path, {"workload": unlisted, "launch": sampled})
    assert said == {"recipe": None, "command": ["serve", "--as-sampled"], "env": {}, "command_of": "sample"}
    assert handoff.server_of(tmp_path, {"workload": unlisted}) is None

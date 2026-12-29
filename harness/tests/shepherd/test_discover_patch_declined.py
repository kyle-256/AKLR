"""A call a route hands back on purpose: the writer gets the condition with what explains it, a patch counts only with
the reasons it may be opened, a removed condition is refused and a wider one left to a person, the check's call
has to meet it, a match does not settle
what the diagnosis holds on precision, and every question of the run ends in a row."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "automations/shepherd/scripts"))
sys.path.insert(0, str(HERE.parent))

from discover.patch import built_call, calls, chain, gates, handoff, verdict, write  # noqa: E402
from test_discover_patch_verdict import CASE, TOUCHED, facts  # noqa: E402

ROUTE = "aklr/plugins/engine/api.py"
SOURCE = '''def _falls_back(attn):
    """Whether the route hands back: more than one data copy is not replayed."""
    return (
        attn.rank is None
        # the gather across data copies is the engine's own step
        or attn.copies != 1
        or attn.extra
    )


def _route(attn):
    if _falls_back(attn):
        return FallbackReason.OUT_OF_CONTRACT
    out = attn.run()
    return out
'''
CONDITION_LINE = 6
CONDITION = "or attn.copies != 1"


def git(tree, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "-C", str(tree), *identity, *args], check=True, capture_output=True)


def tree_with_route(tmp_path):
    tree = tmp_path / "tree"
    (tree / ROUTE).parent.mkdir(parents=True)
    (tree / ROUTE).write_text(SOURCE)
    git(tree, "init", "-q")
    git(tree, "add", "-A")
    git(
        tree,
        "commit",
        "-qm",
        "feat: a route for one data copy",
        "-m",
        "More copies need a gather.\n\nReviewed-by: x",
    )
    return tree


def answer(**declines):
    said = {"file": ROUTE, "line": CONDITION_LINE, "source": CONDITION, "values": {"attn.copies": 4}}
    return {
        "call_site": {"file": "sglang/srt/layer.py", "line": 3, "function": "Layer.forward"},
        "takeover": {
            "contract": "gemm@1.0",
            "params": {},
            "route": {"file": ROUTE},
            "change": "let 4 copies in",
        },
        "args": [],
        "declines": said | declines,
    }


def question(identifier, verdict_, covers, entry=None, **more):
    said = {"id": identifier, "verdict": verdict_, "covers": covers, "share": 0.1, "originals": [entry or {}]}
    return said | {"review": {"stands": True}} | more


def put(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def handed(tmp_path, questions, items, sampled=None, repository=None, aiter=None):
    """The handoff's rows by id. ``repository`` adds files to the tree; ``aiter`` is the sampled AITER's sources."""
    tree = tree_with_route(tmp_path)
    put(tree, repository or {})
    capture, pack = tmp_path / "capture", tmp_path / "pack"
    capture.mkdir()
    (pack / "items").mkdir(parents=True)
    for item, record in (sampled or {}).items():
        (pack / "items" / f"{item}.json").write_text(json.dumps({"id": item} | record))
    (capture / "manifest.json").write_text(json.dumps({"workload": "m/mi355x/sglang/8k1k"}))
    (capture / "t.json").write_text('{"deviceProperties": [{"name": "AMD INSTINCT MI355X"}]}')
    index = {"inputs": {"traces": [{"path": str(capture / "t.json")}]}, "items": [{"id": i} for i in items]}
    if aiter is not None:
        put(tmp_path / "aiter_sources", aiter)
        index["inputs"]["sources"] = {"aiter": {"root": str(tmp_path / "aiter_sources")}}
    (pack / "index.json").write_text(json.dumps(index))
    (tmp_path / "reviewed.json").write_text(json.dumps({"questions": questions}))
    options = ["--reviewed", str(tmp_path / "reviewed.json"), "--pack", str(pack), "--capture", str(capture)]
    options += ["--tree", str(tree), "--out", str(tmp_path / "out"), "--arch", "gfx950", "--phase", "decode"]
    handoff.main(options)
    return {row["id"]: row for row in json.loads((tmp_path / "out/index.json").read_text())}


def test_a_declined_question_is_handed_over_with_the_condition_and_what_explains_it(tmp_path):
    index = handed(tmp_path, [question("Q1", "declined", ["h1"], answer())], ["h1"])
    assert index["decode-q1"]["handed_over"]
    target = json.loads((tmp_path / "out/decode-q1/target.json").read_text())
    said = target["findings"]
    assert target["declined"] and f"{ROUTE}:{CONDITION_LINE}: `{CONDITION}`" in said
    assert "more than one data copy is not replayed" in said and "the gather across data copies" in said
    assert "feat: a route for one data copy" in said and "More copies need a gather." in said
    assert "Reviewed-by" not in said and '"attn.copies": 4' in said and "not removed" in said
    case = json.loads((tmp_path / "out/decode-q1/case.json").read_text())
    assert case["declined"]["values"] == {"attn.copies": 4} and "held" not in case
    assert calls.asked(case)["values_at_this_call"] == {"attn.copies": 4}
    assert "aiter" not in case and "constants" not in case  # neither was recorded


def test_a_case_carries_the_aiter_of_the_sample_and_the_constants_read(tmp_path):
    read = entry("differ", {"1e-06": ["b.py:3"]}, {"1e-10": ["r.py:2"]})
    version = {"aiter/_version.py": "__version__ = '0.1.dev1+g0123456789'\n"}
    handed(tmp_path, [question("Q1", "declined", ["h1"], answer() | read)], ["h1"], aiter=version)
    case = json.loads((tmp_path / "out/decode-q1/case.json").read_text())
    assert case["aiter"]["commit"] == "0123456789" and case["aiter"]["from"] == "version_file"
    assert case["constants"] == {
        "status": "differ",
        "native": {"1e-06": ["b.py:3"]},
        "reference": {"1e-10": ["r.py:2"]},
    }


@pytest.mark.parametrize(
    "why, asked", [("source not read", True), ("sources not given", True), ("binary only", False)]
)
def test_a_case_asks_for_zero_rows_where_a_kernel_with_a_source_was_not_read(tmp_path, why, asked):
    read = entry("none_seen")
    read["constants"]["unread_kernels"] = {"a_kernel": why}
    handed(tmp_path, [question("Q1", "declined", ["h1"], answer() | read)], ["h1"])
    case = json.loads((tmp_path / "out/decode-q1/case.json").read_text())
    assert case["constants"]["unread_kernels"] == {"a_kernel": why}
    assert ("rows near zero and all zero" in case.get("card_inputs", "")) is asked


@pytest.mark.parametrize(
    "declines, why",
    [
        ({"line": CONDITION_LINE + 1}, "does not read as the answer quotes it"),
        ({"file": "aklr/plugins/engine/none.py"}, "has no"),
        ({"file": "../capture/manifest.json"}, "has no"),
        ({"values": {}}, "names no sampled value"),
    ],
    ids=["another line", "no such file", "outside the tree", "no value"],
)
def test_a_condition_that_cannot_be_read_is_not_handed_over(tmp_path, declines, why):
    index = handed(tmp_path, [question("Q1", "declined", ["h1"], answer(**declines))], ["h1"])
    assert not index["decode-q1"]["handed_over"] and why in index["decode-q1"]["why"]


def test_every_question_and_every_item_without_one_is_listed(tmp_path):
    asked = [
        question("Q1", "declined", ["h1"], answer()),
        question("Q2", "undecided", ["h2"], rejected_because="no sampled argument is a tensor"),
        question("Q3", "waiting", ["h3"]),
        question("Q4", "declined", ["h4"], answer(), review={"stands": False}),
    ]
    index = handed(tmp_path, asked, ["h1", "h2", "h3", "h4", "h5"])
    assert list(index) == ["decode-q1", "decode-q2", "decode-q3", "decode-q4", "decode-uncovered"]
    assert "undecided" in index["decode-q2"]["why"] and "no sampled argument" in index["decode-q2"]["why"]
    assert "waiting" in index["decode-q3"]["why"] and "review" in index["decode-q4"]["why"]
    assert index["decode-uncovered"]["items"] == ["h5"]


@pytest.mark.parametrize(
    "dispatch, held",
    [
        ({"holds": ["constants"], "said": ["epsilons differ"]}, "epsilons differ"),
        ({"holds": [], "kinds": ["accuracy"], "said": ["compare both errors"]}, "compare both errors"),
        (
            {
                "holds": [],
                "settle_first": [{"kind": "gain", "review_kind": "accuracy", "said": "read by name"}],
            },
            "read by name",
        ),
        ({"holds": [], "kinds": ["gain"], "said": ["small"]}, None),
        ({"holds": ["replaces_aiter"]}, None),
    ],
)
def test_what_the_diagnosis_holds_on_precision_goes_with_the_case(dispatch, held):
    assert handoff.precision_held({"dispatch": dispatch}) == held


ONLY_DIFFERS = {"to": "hold", "holds": ["numeric_difference"], "said": []}
BY_REVIEW = {"kind": "gain", "review_kind": "accuracy", "said": "read by name"}


def differing(dispatch=ONLY_DIFFERS, after_wiring="ready", said="one side rounds once more"):
    entry = answer() | ({"numeric_difference": said} if said else {})
    return question("Q1", "declined", ["h1"], entry, after_wiring=after_wiring, dispatch=dispatch)


def test_a_difference_of_numbers_alone_goes_with_the_case_to_the_comparison_in_service(tmp_path):
    handed(tmp_path, [differing()], ["h1"])
    case = json.loads((tmp_path / "out/decode-q1/case.json").read_text())
    assert case["numeric_difference"] == ["one side rounds once more"] and "held" not in case
    # so a match without a card stands, and the card is what compares
    said = verdict.judge(CASE | {"numeric_difference": case["numeric_difference"]}, facts(), TOUCHED)
    assert said["verdict"] == "taken"


@pytest.mark.parametrize(
    "more",
    [
        {"after_wiring": "needs_points"},
        {"after_wiring": None},
        {"said": None},  # a hold that says nothing is not one that can be carried to whoever merges
        {"dispatch": ONLY_DIFFERS | {"holds": ["numeric_difference", "constants"]}},
        {"dispatch": ONLY_DIFFERS | {"holds": ["numeric_difference", "does_not_bind"]}},
        {"dispatch": ONLY_DIFFERS | {"holds": ["numeric_difference", "doubted"]}},
        {"dispatch": ONLY_DIFFERS | {"holds": ["numeric_difference", "incomplete"]}},
        {"dispatch": ONLY_DIFFERS | {"holds": ["constants"]}},
        {"dispatch": ONLY_DIFFERS | {"holds": []}},
        {"dispatch": ONLY_DIFFERS | {"kinds": ["accuracy"]}},
        {"dispatch": ONLY_DIFFERS | {"settle_first": [BY_REVIEW]}},
    ],
)
def test_anything_beside_the_difference_leaves_the_question_as_it_was(tmp_path, more):
    asked = differing(**more)
    assert handoff.left_to_the_comparison(asked) == []
    handed(tmp_path, [asked], ["h1"])
    case = json.loads((tmp_path / "out/decode-q1/case.json").read_text())
    assert "numeric_difference" not in case
    assert ("held" in case) == (handoff.precision_held(asked) is not None)


def test_a_match_does_not_settle_what_is_held_on_precision():
    assert verdict.judge(CASE, facts(), TOUCHED)["verdict"] == "taken"
    said = verdict.judge(CASE | {"held": "the native norm's precision was not read"}, facts(), TOUCHED)
    assert said["verdict"] == "undecided" and said["wiring"] == "taken"
    assert said["numbers"]["status"] == "unchecked" and said["numbers"]["cannot"] == "held"
    assert "precision was not read" in said["why"] and "held" in verdict.CANNOT


@pytest.mark.parametrize(
    "report, missing",
    [
        ({"why_handed_back": "a", "why_it_can_open": "b"}, None),
        ({"why_handed_back": "a"}, "why_it_can_open"),
        ({"why_handed_back": " ", "why_it_can_open": "b"}, "why_handed_back"),
        ({"reason_unknown": True, "why_handed_back": "a", "why_it_can_open": "b"}, "could not tell"),
        (None, "why_handed_back"),
    ],
)
def test_a_report_without_both_reasons_does_not_open_a_condition(report, missing):
    said = write.reasons_missing(report)
    assert said is None if missing is None else missing in said


def patch(removed, added, file=ROUTE):
    lines = [f"diff --git a/{file} b/{file}", f"--- a/{file}", f"+++ b/{file}", "@@ -1 +1 @@"]
    lines += [f"-        {one}" for one in removed] + [f"+        {one}" for one in added]
    return ("\n".join(lines) + "\n").encode()


def written(tmp_path, report, change_patch, repo="repo", base="base"):
    """checked_row of a declined question whose writer left ``change_patch`` and ``report``."""
    (tmp_path / "targets/q").mkdir(parents=True)
    route = {"file": ROUTE, "function": "_route", "line": SOURCE.count("\n") - 4}
    declined = {"route": route, "file": ROUTE, "line": CONDITION_LINE, "source": CONDITION}
    declined["values"] = {"attn.copies": 4}
    (tmp_path / "targets/q/case.json").write_text(json.dumps({"declined": declined}))
    (tmp_path / "out/q").mkdir(parents=True)
    (tmp_path / "out/q/report.json").write_text(json.dumps(report))
    args = argparse.Namespace(
        targets=tmp_path / "targets", repo=str(repo), base=base, image="image", aiter_repo=None
    )
    change = {"agent": {}, "patch": change_patch, "stat": {}, "tests": {"exit": 0}, "report": report}
    return write.checked_row(args, tmp_path / "out", change, "q", "q")


def changed(tmp_path, *edits):
    """A tree with the route, and the patch that makes ``edits``, (old, new) pairs, to it."""
    tree = tree_with_route(tmp_path)
    text = SOURCE
    for old, new in edits:
        assert old in text
        text = text.replace(old, new)
    (tree / ROUTE).write_text(text)
    diff = subprocess.run(["git", "-C", str(tree), "diff"], check=True, capture_output=True).stdout
    git(tree, "checkout", "-q", "--", ".")
    return tree, diff


REASONS = {"why_handed_back": "the gather is the engine's", "why_it_can_open": "the route does it now"}


@pytest.mark.parametrize(
    "report, change_patch",
    [({}, patch([CONDITION], ["or attn.copies not in (1, 4)"])), ({"reason_unknown": True}, b"")],
    ids=["no reasons", "says it cannot tell"],
)
def test_a_change_without_its_reasons_is_not_checked(tmp_path, monkeypatch, report, change_patch):
    monkeypatch.setattr(write.verify, "check", lambda *a, **k: pytest.fail("checked"))
    row = written(tmp_path, report, change_patch)
    assert (
        row["outcome"] == "reason_unknown" and chain.LEVELS[row["outcome"]] == "reason_unknown" and row["why"]
    )
    assert not (tmp_path / "out/q/plugin.patch").exists()
    assert (tmp_path / "out/q/refused.patch").read_bytes() == change_patch


TAKEN_HERE = {"verdict": "taken", "wiring": "taken", "applied": True, "kernel_state": ["served"]}
HANDED_BACK = {"verdict": "not_taken", "why": "handed back with it", "handed_back": True}
SERVED = {"verdict": "undecided", "why": "AKLR serves the call with it", "probe_served": True}
NO_ANSWER = {"verdict": "undecided", "why": "the route gave no answer"}


def checking(patched=None, unpatched=None, probe=None, probe_unpatched=None):
    """A stand-in for verify.check: what it says with and without the patch, at the sampled and at other values."""
    asked = []

    def check(repo, base, case, change, image):
        other = case.get("probe")
        asked.append((None if other is None else dict(other), change is not None))
        if other is None:
            return dict(patched or TAKEN_HERE) if change else dict(unpatched or {"verdict": "not_taken"})
        said = probe if change else probe_unpatched
        return dict(said(other) if callable(said) else said or HANDED_BACK)

    return check, asked


CHANGE = patch([CONDITION], ["or attn.copies not in (1, 4)"])


def test_a_condition_is_open_only_as_far_as_the_call_shows(tmp_path, monkeypatch):
    check, asked = checking()
    monkeypatch.setattr(write.verify, "check", check)
    row = written(tmp_path, REASONS, CHANGE)
    assert row["outcome"] == "wired_and_served" and row["verdict"] == "taken"
    # one call without the patch, then every value the sample (4) does not show
    assert asked[:2] == [(None, True), (None, False)]
    assert [probe["attn.copies"] for probe, _ in asked[2:]] == [2, 3, 5, 8]
    assert (tmp_path / "out/q/plugin.patch").exists()


NARROWED = (CONDITION, "or (attn.copies != 1 and not attn.gathers)")
GONE = (f"        {CONDITION}\n", "")


@pytest.mark.parametrize(
    "edits, served_at",
    [
        ([NARROWED], (2, 3, 5, 8)),
        ([NARROWED], (5,)),
        (
            [
                (CONDITION, "or _blocked(attn)"),
                (
                    "def _route",
                    "def _blocked(attn):\n    return attn.copies != 1 and not attn.gathers\n\n\ndef _route",
                ),
            ],
            (2, 8),
        ),
        ([(CONDITION, "or attn.copies > 4")], (2, 3)),
    ],
    ids=["narrowed by another term", "one value only", "moved into a helper the test calls", "a range"],
)
def test_a_wider_condition_that_is_still_asked_goes_to_a_person(tmp_path, monkeypatch, edits, served_at):
    tree, diff = changed(tmp_path, *edits)
    check, _ = checking(
        probe=lambda probe: SERVED if probe["attn.copies"] in served_at else HANDED_BACK,
        probe_unpatched=HANDED_BACK,
    )
    monkeypatch.setattr(write.verify, "check", check)
    row = written(tmp_path, REASONS, diff, tree, "HEAD")
    assert row["outcome"] == "widened_for_a_person" and chain.LEVELS[row["outcome"]] == "for_a_person"
    assert row["beyond_the_sample"] == [{"attn.copies": value} for value in served_at]
    assert row["writer_says"] == REASONS["why_it_can_open"] and "a person decides" in row["why"]
    assert (tmp_path / "out/q/plugin.patch").exists()


@pytest.mark.parametrize(
    "edits",
    [
        [GONE],
        [GONE, ("    return (\n", '    log.info(f"{attn.copies} is not tested")\n    return (\n')],
        [GONE, ("    return (\n", "    _unused = (attn.copies, 1)\n    return (\n")],
        [
            GONE,
            (
                "    out = attn.run()\n",
                "    out = attn.run()\n    if attn.copies > 1:\n        out = attn.gather(out)\n",
            ),
        ],
        [GONE, ("def _route", "def _kept(attn):\n    return attn.copies != 1\n\n\ndef _route")],
    ],
    ids=["removed", "written to a log", "set aside", "read where nothing is handed back", "asked nowhere"],
)
def test_a_condition_no_hand_back_asks_any_more_is_not_taken(tmp_path, monkeypatch, edits):
    tree, diff = changed(tmp_path, *edits)
    check, _ = checking(probe=SERVED, probe_unpatched=HANDED_BACK)
    monkeypatch.setattr(write.verify, "check", check)
    row = written(tmp_path, REASONS, diff, tree, "HEAD")
    assert row["outcome"] == "condition_removed" and chain.LEVELS[row["outcome"]] == "no_patch"
    assert row["verdict"] == "not_taken" and "no hand-back reads attn.copies any more" in row["why"]
    assert not (tmp_path / "out/q/plugin.patch").exists() and (tmp_path / "out/q/refused.patch").exists()


def test_wrong_numbers_are_not_left_to_a_person(tmp_path, monkeypatch):
    tree, diff = changed(tmp_path, NARROWED)
    wrong = TAKEN_HERE | {"numbers": {"status": "differ"}}
    check, _ = checking(patched=wrong, probe=SERVED, probe_unpatched=HANDED_BACK)
    monkeypatch.setattr(write.verify, "check", check)
    assert written(tmp_path, REASONS, diff, tree, "HEAD")["outcome"] == "wired_numbers_differ"


DIRECT = """
def _route(attn):
    if attn.copies != 1:
        return FallbackReason.OUT_OF_CONTRACT
    return attn.run()
"""
NAMED = """
def _why(attn):
    if attn.copies != 1:
        return FallbackReason.OUT_OF_CONTRACT


def _route(attn):
    reason = _why(attn)
    if reason is not None:
        return reason
    return attn.run()
"""
CHOSEN = """
def _route(attn):
    return attn.run() if attn.copies == 1 else FallbackReason.OUT_OF_CONTRACT
"""
CALLED_ON = """
def _inner(attn):
    if attn.copies != 1:
        return FallbackReason.OUT_OF_CONTRACT
    return attn.run()


def _route(attn):
    return _inner(attn)
"""
IMPORTED = """
from .limits import blocked
from aklr.core.runtime.dispatch import FallbackReason


def _route(attn):
    if blocked(attn):
        return FallbackReason.OUT_OF_CONTRACT
    return attn.run()
"""
LIMITS = "def blocked(attn):\n    return getattr(attn, 'copies', 1) != 1\n"
ENGINES = """
from sglang import runtime


def _route(attn):
    if runtime.replicated(attn):
        return FallbackReason.OUT_OF_CONTRACT
    return attn.run()
"""


@pytest.mark.parametrize(
    "source, limits, told",
    [
        (DIRECT, None, True),
        (NAMED, None, True),
        (CHOSEN, None, True),
        (CALLED_ON, None, True),
        (IMPORTED, LIMITS, True),
        (IMPORTED, None, None),
        (IMPORTED, "def other():\n    return 1\n", None),
        (ENGINES, None, False),
        ("def _other(attn):\n    return 1\n", None, None),
        ("def _route(:\n", None, None),
    ],
    ids=[
        "in the route",
        "through a name",
        "in a conditional expression",
        "in what the route returns by calling",
        "in another module of AKLR",
        "that module is not there",
        "that function is not there",
        "asked of the engine only",
        "no such route",
        "no source",
    ],
)
def test_what_a_hand_back_asks(source, limits, told):
    folder = ROUTE.rsplit("/", 1)[0]
    files = {ROUTE: source, f"{folder}/limits.py": limits}
    assert gates.asks(files.get, ROUTE, "_route", "attn.copies") is told


def test_the_sources_of_a_patched_tree_are_not_read_through_a_link(tmp_path):
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside/x.py").write_text("secret = 1\n")
    (tmp_path / "tree/a").mkdir(parents=True)
    (tmp_path / "tree/a/x.py").symlink_to(tmp_path / "outside/x.py")
    (tmp_path / "tree/b").symlink_to(tmp_path / "outside")
    (tmp_path / "tree/a/y.py").write_text("y = 1\n")
    read = write.text_below(tmp_path / "tree")
    assert [read(rel) for rel in ("a/x.py", "b/x.py", "../outside/x.py", "a/none.py")] == [None] * 4
    assert read("a/y.py") == "y = 1\n"


def test_a_value_the_route_took_before_is_no_widening(tmp_path, monkeypatch):
    check, _ = checking(
        probe=lambda probe: SERVED if probe["attn.copies"] == 2 else HANDED_BACK,
        probe_unpatched=lambda probe: SERVED if probe["attn.copies"] == 2 else HANDED_BACK,
    )
    monkeypatch.setattr(write.verify, "check", check)
    assert written(tmp_path, REASONS, CHANGE)["outcome"] == "wired_and_served"


@pytest.mark.parametrize(
    "said, needs_builder",
    [
        ({"unpatched": {"verdict": "taken"}}, False),
        ({"unpatched": {"verdict": "undecided", "why": "what a model's build sets is not here"}}, True),
        ({"probe": NO_ANSWER}, True),
    ],
    ids=["the condition is not met", "the check without the patch did not run", "a probe did not run"],
)
def test_what_the_calls_do_not_show_stays_undecided(tmp_path, monkeypatch, said, needs_builder):
    check, _ = checking(**said)
    monkeypatch.setattr(write.verify, "check", check)
    row = written(tmp_path, REASONS, CHANGE)
    assert row["outcome"] == "undecided" and row["wiring"] is None and row["why"]
    # only a check that did not run is tried again with a builder
    assert bool(row["needs_builder"]) is needs_builder


@pytest.mark.parametrize(
    "values, probes",
    [
        ({"a.x": 4}, [{"a.x": 2}, {"a.x": 3}, {"a.x": 5}, {"a.x": 8}]),
        ({"a.x": 0}, [{"a.x": 1}]),
        ({"a.on": True}, [{"a.on": False}]),
        ({"a.kind": "fp8"}, [{"a.kind": "fp8_unseen"}]),
        ({"a.x": 1, "a.on": False}, [{"a.x": 0}, {"a.x": 2}, {"a.on": True}]),
        ({"a.x": None}, None),
        ({"a.x": [1]}, None),
        ({"a.x": 4, "a.y": None}, None),
    ],
)
def test_the_values_a_condition_is_tried_with(values, probes):
    assert write.probes_of(values) == probes


class Attn:
    copies = 4

    @property
    def fixed(self):
        return 1


@pytest.mark.parametrize(
    "name, holds",
    [
        ("attn.copies", True),
        ("self.copies", True),
        ("copies", True),
        ("attn.other", False),
        ("attn.fixed", False),
        ("x.shape[0]", False),
    ],
    ids=[
        "on an object",
        "under the name of the method's self",
        "an argument",
        "no such",
        "read only",
        "a shape",
    ],
)
def test_a_value_is_put_where_the_call_holds_it(name, holds):
    attn, unset = Attn(), []
    args, kwargs = built_call.probed({name: 8}, (attn,), {"copies": 4} if name == "copies" else {}, unset)
    assert unset == ([] if holds else [name])
    if holds:
        assert (kwargs["copies"] if name == "copies" else args[0].copies) == 8


@pytest.mark.parametrize(
    "dispatches, returns, unset, verdict_, mark",
    [
        ([], [{"fallback": "not_supported"}], [], "not_taken", "handed_back"),
        ([{"contract": "c", "result": "served"}], [{"fallback": None}], [], "undecided", "probe_served"),
        # another op of the engine's own function served beside a call handed back
        ([{"contract": "other", "result": "served"}], [{"fallback": "x"}], [], "not_taken", "handed_back"),
        ([], [], [], "undecided", None),
        ([], [{"fallback": None}], [], "undecided", None),
        ([], [{"fallback": "x"}], ["attn.copies"], "undecided", None),
    ],
    ids=[
        "handed back",
        "served",
        "another contract",
        "never ran",
        "returned without asking",
        "value not set",
    ],
)
def test_what_a_run_at_another_value_shows(dispatches, returns, unset, verdict_, mark):
    said = built_call.probe_answer({"attn.copies": 8}, "c", dispatches, returns, unset, "ValueError")
    assert said["verdict"] == verdict_ and "attn.copies" in said["why"]
    assert [key for key in ("handed_back", "probe_served") if said.get(key)] == ([mark] if mark else [])


def test_the_writer_of_a_declined_call_is_told_to_give_the_reasons_first(tmp_path):
    for name, more in (("a", {"declined": True}), ("b", {})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "target.json").write_text(json.dumps({"hotspot": {}} | more))
    assert "why_handed_back" in write.prompt_of(tmp_path, ["a"])
    assert "why_handed_back" not in write.prompt_of(tmp_path, ["b"])


def test_asking_for_a_question_that_was_not_handed_over_stops_the_run(tmp_path):
    index = [{"id": "a-q1", "handed_over": True}, {"id": "a-q2", "handed_over": False, "why": "declined"}]
    (tmp_path / "index.json").write_text(json.dumps(index))
    assert write.handed_over(tmp_path, ["a-q1"]) == ["a-q1"]
    with pytest.raises(SystemExit, match="a-q2: declined; a-q9: the handoff has no such question"):
        write.handed_over(tmp_path, ["a-q1", "a-q2", "a-q9"])


def test_a_question_handed_over_and_asked_for_cannot_end_without_a_row():
    index = [{"id": "a-q1", "handed_over": True}, {"id": "a-q2", "handed_over": True}]
    rows = [{"id": "a-q1", "outcome": "nothing_written", "why": "nothing"}]
    assert [r["level"] for r in chain.summarize(index, rows, ["a-q1"])] == ["no_patch", "not_asked"]
    with pytest.raises(SystemExit, match="a-q2"):
        chain.summarize(index, rows)
    with pytest.raises(SystemExit, match="a-q7"):
        chain.summarize(index, [*rows, {"id": "a-q7"}], ["a-q1"])


@pytest.mark.parametrize("questions", [["Q1"], ["Q1", "Q2", "Q3"], ["Q1", "Q3"]])
def test_the_rows_and_the_questions_of_a_phase_have_to_add_up(tmp_path, questions):
    (tmp_path / "pack/decode/evidence").mkdir(parents=True)
    (tmp_path / "pack/decode/evidence/index.json").write_text("{}")
    (tmp_path / "ran/decode").mkdir(parents=True)
    said = {"questions": [{"id": q} for q in questions]}
    (tmp_path / "ran/decode/reviewed.json").write_text(json.dumps(said))
    args = argparse.Namespace(pack=str(tmp_path / "pack"))
    rows = [{"id": f"decode-q{n}", "question": f"Q{n}"} for n in (1, 2)]
    with pytest.raises(SystemExit, match="diagnosis left"):
        chain.accounted(args, tmp_path / "ran", rows)
    (tmp_path / "ran/decode/reviewed.json").write_text(
        json.dumps({"questions": [{"id": "Q1"}, {"id": "Q2"}]})
    )
    chain.accounted(args, tmp_path / "ran", rows)


def test_a_long_build_error_keeps_its_end():
    long = "RuntimeError: build failed " + "x" * 5000 + " error: undefined symbol"
    said = built_call.kept(long)
    assert len(said) < 2000 and said.startswith("RuntimeError") and said.endswith("undefined symbol")
    assert built_call.kept("short") == "short"


FUNCTION = "def gemm_a16w16(a, b):\n    return a @ b\n"
UNMARKED = {"aiter/ops/gemm.py": FUNCTION}


def frame(rel, function):
    return {"rel": rel, "line": 3, "function": function}


SITE = frame("sglang/srt/layer.py", "forward")
AITER_GEMM = frame("aiter/ops/gemm.py", "gemm_a16w16")
PLUGIN = frame("aiter/plugin/__init__.py", "routed")
WRAPPER = frame("aiter/jit/core.py", "wrapper")
TORCH = frame("torch/nn/modules/linear.py", "forward")


def item(*stacks, ops=()):
    said = [{"frames": [*inner, SITE]} for inner in stacks]
    return {"stacks": said, "native_args": [{"op": op} for op in ops]}


@pytest.mark.parametrize(
    "sampled, outlet",
    [
        # one AITER function, whatever only passes the call on around it
        ({"h1": item([WRAPPER, AITER_GEMM, PLUGIN])}, "aiter_provider"),
        ({"h1": item([WRAPPER, AITER_GEMM]), "h2": item([AITER_GEMM])}, "aiter_interface"),
        ({"h1": item([AITER_GEMM], ops=["aiter_routed::gemm_a16w16"])}, "aiter_provider"),
        # what torch or the engine computes itself
        ({"h1": item([TORCH]), "h2": item([])}, None),
        # both: route the engine's own part
        ({"h1": item([AITER_GEMM]), "h2": item([TORCH])}, None),
        # two AITER functions one kernel would fuse
        ({"h1": item([AITER_GEMM]), "h2": item([frame("aiter/ops/norm.py", "rmsnorm")])}, None),
        # AITER's frames only pass the call on: what runs below them is not the engine's
        ({"h1": item([WRAPPER, PLUGIN])}, "native_unclear"),
        ({"h1": item([AITER_GEMM, PLUGIN]), "h2": item([PLUGIN])}, "native_unclear"),
        # AITER's operator with no frame of AITER's
        ({"h1": item([TORCH], ops=["aiter::gemm_a16w16"])}, "native_unclear"),
        ({"h1": item([AITER_GEMM], [TORCH], ops=["aiter::gemm_a16w16"])}, "aiter_interface"),
        ({"h1": item([TORCH], ops=["aten::mm", "kernel_shapes::k"])}, None),
    ],
    ids=[
        "routed",
        "not seen routed",
        "routed by its op",
        "engine and torch",
        "both",
        "two fused",
        "only pass-through frames",
        "one item shows the function, one does not",
        "an AITER operator, no frame",
        "an AITER operator shown once",
        "torch's operator",
    ],
)
def test_a_route_is_not_written_over_one_aiter_function(tmp_path, sampled, outlet):
    entry = {"call_site": {"file": SITE["rel"], "line": 3, "function": "Layer.forward"}, "args": []}
    entry["takeover"] = {"contract": "gemm@1.0"}
    asked = [question("Q1", "route_missing", list(sampled), entry)]
    row = handed(tmp_path, asked, list(sampled), sampled, aiter=UNMARKED)["decode-q1"]
    assert row.get("outlet") == outlet and row["handed_over"] is (outlet is None)
    if outlet:
        assert row["contract"] == "gemm@1.0"
        assert ("h1" if outlet == "native_unclear" else "gemm_a16w16") in row["why"] or "h2" in row["why"]
        return
    findings = json.loads((tmp_path / "out/decode-q1/target.json").read_text())["findings"]
    mixed = {"h1", "h2"} == set(sampled) and sampled["h1"]["stacks"][0]["frames"][0] == AITER_GEMM
    part = "Part of what is sampled here runs in AITER's own function (aiter/ops/gemm.py:gemm_a16w16)"
    assert (part in findings) is (mixed and sampled["h2"]["stacks"][0]["frames"][0] == TORCH)


def test_only_the_stacks_that_pass_the_call_site_tell_the_side(tmp_path):
    entry = {"call_site": {"file": SITE["rel"], "line": 3, "function": "Layer.forward"}, "args": []}
    entry["takeover"] = {"contract": "gemm@1.0"}
    elsewhere = {"frames": [TORCH, frame("sglang/srt/other.py", "forward")]}
    sampled = {"h1": {"stacks": [elsewhere, {"frames": [AITER_GEMM, SITE]}]}}
    asked = [question("Q1", "route_missing", ["h1"], entry)]
    row = handed(tmp_path, asked, ["h1"], sampled, aiter=UNMARKED)["decode-q1"]
    assert row["outlet"] == "aiter_interface"


@pytest.mark.parametrize("asks", [{}, {"needs_builder": True}], ids=["no object", "a run without an answer"])
def test_a_row_the_builder_could_not_serve_says_why(tmp_path, monkeypatch, asks):
    def builder(options):
        out = Path(options[options.index("--out") + 1])
        out.mkdir()
        tries = [{"why": "first"}, {"why": "the run does not reproduce the record"}]
        (out / "builds.json").write_text(json.dumps({"rows": [{"id": "q", "built": False, "tries": tries}]}))

    monkeypatch.setattr(chain.calls, "main", builder)
    why = "the check without the patch did not run" if asks else f"{chain.NEEDS_BUILDER} 'self' of L.f"
    rows = [{"id": "q", "verdict": "undecided", "why": why} | asks]
    args = argparse.Namespace(
        tree="t", engine_source="e", image="i", parallel=1, sandbox_uid=None, aiter_repo=None, budget=None
    )
    assert chain.with_built_arguments(args, "base", tmp_path, rows) == {}
    assert rows[0]["why"].endswith("2 tries, the last: the run does not reproduce the record")


ROUTED_BEFORE = "aklr/plugins/sglang/aiter_gemm.py"
FUNCTION = "def gemm_a16w16(a, b):\n    return a @ b\n"
DECORATED = 'from aiter.plugin import route as _route\n\n\n@_route(op="gemm")\n' + FUNCTION
WRAPPED = "from aiter.plugin import route\n\n\n" + FUNCTION + 'gemm_a16w16 = route(op="gemm")(gemm_a16w16)\n'
REPOSITORY = {
    ROUTED_BEFORE: "from aklr.plugins.aiter.provider.gemm.api import gemm_a8w8\n",
    "aklr/plugins/aiter/provider/gemm/selector.py": "SELECTS = True\n",
    "aklr/plugins/aiter/provider/gemm/baseline.py": "def run():\n    from aiter.ops.gemm import gemm_a16w16\n",
}
MARKS = {"aiter/plugin/__init__.py": "def route(**named):\n    return lambda f: f\n"}
# a route that only switches the provider on and off took over no call
SWITCHES = {ROUTED_BEFORE: "from aklr.plugins.aiter.provider import disable, enable\n"}


def without(files, name):
    return {k: v for k, v in files.items() if k != name}


@pytest.mark.parametrize(
    "repository, aiter, outlet",
    [
        (REPOSITORY, UNMARKED, "precedent"),
        # an AITER with the interface, which this function does not carry
        (REPOSITORY, MARKS | UNMARKED, "precedent"),
        (REPOSITORY, MARKS | {"aiter/ops/gemm.py": DECORATED}, "aiter_provider"),
        (REPOSITORY, {"aiter/plugin.py": "", "aiter/ops/gemm.py": DECORATED}, "aiter_provider"),
        (REPOSITORY, {"aiter/ops/other.py": FUNCTION}, "native_unclear"),
        (REPOSITORY, None, "native_unclear"),
        (without(REPOSITORY, ROUTED_BEFORE), UNMARKED, "aiter_interface"),
        (REPOSITORY | SWITCHES, UNMARKED, "aiter_interface"),
        (without(REPOSITORY, "aklr/plugins/aiter/provider/gemm/selector.py"), UNMARKED, "aiter_interface"),
        (
            REPOSITORY
            | {"aklr/plugins/aiter/provider/gemm/baseline.py": "from aiter.ops.gemm import other\n"},
            UNMARKED,
            "aiter_interface",
        ),
    ],
    ids=[
        "all three",
        "function not marked",
        "marked, the interface a package",
        "marked, the interface one file",
        "source not carried",
        "no sources",
        "no route before",
        "only switches",
        "no selector",
        "provider holds another",
    ],
)
def test_a_precedent_is_left_to_a_person_only_when_all_three_hold(tmp_path, repository, aiter, outlet):
    entry = {"call_site": {"file": SITE["rel"], "line": 3, "function": "Layer.forward"}, "args": []}
    entry["takeover"] = {"contract": "gemm@1.0"}
    asked = [question("Q1", "route_missing", ["h1"], entry)]
    sampled = {"h1": item([WRAPPER, AITER_GEMM])}
    row = handed(tmp_path, asked, ["h1"], sampled, repository, aiter)["decode-q1"]
    assert row["outlet"] == outlet and not row["handed_over"]
    named = ROUTED_BEFORE in row["why"] and "a person's call" in row["why"]
    assert named is (outlet == "precedent")


def test_a_call_aiter_already_asks_about_is_not_a_precedent(tmp_path):
    entry = {"call_site": {"file": SITE["rel"], "line": 3, "function": "Layer.forward"}, "args": []}
    entry["takeover"] = {"contract": "gemm@1.0"}
    asked = [question("Q1", "route_missing", ["h1"], entry)]
    sampled = {"h1": item([AITER_GEMM, PLUGIN])}
    row = handed(tmp_path, asked, ["h1"], sampled, REPOSITORY, UNMARKED)["decode-q1"]
    assert row["outlet"] == "aiter_provider"


@pytest.mark.parametrize(
    "source, marked",
    [
        (FUNCTION, False),
        (DECORATED, True),
        (
            "from aiter.plugin import route\n" + FUNCTION + 'gemm_a16w16 = route(op="gemm")(gemm_a16w16)\n',
            True,
        ),
        ("from aiter.plugin import route\n" + FUNCTION + "route(gemm_a16w16)\n", True),
        ("from ..plugin import route\n\n\n@route\n" + FUNCTION, True),
        ("from aiter import plugin\n\n\n@plugin.route(op=1)\n" + FUNCTION, True),
        ("import aiter.plugin\n\n\n@aiter.plugin.route\n" + FUNCTION, True),
        # the interface is imported, and put on another function
        ("from aiter.plugin import route\n\n\n@route\ndef other():\n    pass\n\n\n" + FUNCTION, False),
        ("import functools\n\n\n@functools.lru_cache\n" + FUNCTION, False),
        # something named like it that this does not know
        ("from aiter.hooks import route_op\n\n\n@route_op\n" + FUNCTION, None),
        ("from aiter import registry\n" + FUNCTION + "registry.plugin(gemm_a16w16)\n", None),
        ("def another(a):\n    return a\n", None),
        ("def gemm_a16w16(:\n", None),
    ],
    ids=[
        "none",
        "decorated",
        "assigned",
        "called",
        "a relative import",
        "through the module",
        "through the package",
        "on another function",
        "an unrelated decorator",
        "a decorator like it",
        "a call like it",
        "not defined here",
        "not Python",
    ],
)
def test_whether_the_sampled_aiter_marks_a_function(tmp_path, source, marked):
    put(tmp_path, {"aiter/ops/gemm.py": source})
    assert handoff.marked_for_routing(tmp_path, "aiter/ops/gemm.py", "gemm_a16w16") is marked


def entry(status, native=(), reference=()):
    sides = {"native": dict(native), "reference": dict(reference)}
    return {"constants": {"status": status, "not_run": []} | sides}


@pytest.mark.parametrize(
    "originals, told",
    [
        ([], None),
        ([{"why": "w"}], None),
        ([entry("none")], {"status": "none", "native": {}, "reference": {}}),
        (
            [
                entry("same", {"1e-10": ["a.py:1"]}, {"1e-10": ["r.py:2"]}),
                entry("differ", {"1e-06": ["b.py:3"], "1e-10": ["a.py:9"]}),
                entry("unchecked"),
            ],
            {
                "status": "differ",
                "native": {"1e-06": ["b.py:3"], "1e-10": ["a.py:1", "a.py:9"]},
                "reference": {"1e-10": ["r.py:2"]},
            },
        ),
        ([entry("same"), entry("a status of a later checker")], {"status": "a status of a later checker"}),
        ([entry("none"), entry("none_seen")], {"status": "none_seen"}),
        ([entry("none_seen"), entry("same")], {"status": "same"}),
    ],
    ids=[
        "no entry",
        "not read",
        "none found",
        "all of them, the most open status",
        "a status not known here",
        "not every kernel read",
        "constants found beside kernels not read",
    ],
)
def test_the_constants_of_a_question_go_with_its_case(originals, told):
    said = handoff.constants_of({"originals": originals})
    assert said == told if told is None or "native" in told else said["status"] == told["status"]


@pytest.mark.parametrize(
    "manifest, version, told",
    [
        (
            {"aiter": {"commit": "a" * 40, "version": "1.2"}},
            "__version__ = '0.9+g123456789'",
            {"commit": "a" * 40, "version": "1.2", "from": "manifest"},
        ),
        (
            {},
            "__version__ = version = '0.1.dev156+g581579ab5.d20260101'",
            {"commit": "581579ab5", "version": "0.1.dev156+g581579ab5.d20260101", "from": "version_file"},
        ),
        (
            {"aiter": "stack"},
            "__version__ = '0.1.30'",
            {"commit": None, "version": "0.1.30", "from": "version_file"},
        ),
        ({}, None, None),
    ],
    ids=["the record names it", "only the version file does", "a release names no commit", "neither"],
)
def test_the_aiter_a_sample_ran_goes_with_its_case(tmp_path, manifest, version, told):
    if version:
        put(tmp_path, {"aiter/_version.py": version + "\n"})
    assert handoff.aiter_of(manifest, str(tmp_path)) == told

"""① stops a new sample that its machine would refuse over a licence: a record the rule cannot take, or a tree whose
look for the weights does not say what admits them. The look here is the repository's own `preflight.py weights`."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "harness/automations/shepherd/scripts"))

from discover.flow.interface import Stop  # noqa: E402
from discover.flow.stages import preflight  # noqa: E402

REPO, COMMIT, SHA = "owner/model", "a" * 40, "b" * 64
RECORD = {"repo": REPO, "revision": COMMIT, "license_sha256": SHA}
ROW = {"repo": REPO, "revision": None}


@pytest.mark.parametrize(
    ("accepted", "said"),
    [
        ([], None),
        ([RECORD], None),
        ([RECORD | {"license_sha256": None}], None),
        (["other/model", {"repo": "other/model"}], None),
        ([REPO], "its name alone accepts nothing"),
        ([REPO, RECORD], "its name alone accepts nothing"),
        ([RECORD, RECORD], "2 records, keep one"),
        ([RECORD | {"revision": "main"}], "not a commit"),
        ([RECORD | {"revision": None}], "not a commit"),
        ([RECORD | {"license_sha256": "b" * 63}], "neither null nor a sha256"),
        ([{"repo": REPO, "revision": COMMIT}], "neither null nor a sha256"),
    ],
)
def test_the_records_of_this_runs_repositories(accepted, said):
    faults = preflight.record_faults([ROW], accepted)
    assert not faults if said is None else said in "; ".join(faults)


def test_a_record_of_another_revision_than_the_run_takes():
    assert preflight.record_faults([ROW | {"revision": "c" * 40}], [RECORD])
    assert not preflight.record_faults([ROW | {"revision": COMMIT}], [RECORD])
    assert not preflight.record_faults([ROW | {"revision": "main"}], [RECORD])


def run(tmp_path, rows, accepted=(), look=None):
    """The check as ① asks it, of ``rows``, with the repository's own look or ``look`` in its place."""
    tree, work = tmp_path / "tree", tmp_path / "new"
    tree.mkdir(exist_ok=True)
    work.mkdir(exist_ok=True)
    (tree / "recipe.json").write_text(json.dumps({"launch": {"command": []}}))
    weights = {"repo": rows[0]["repo"]} | ({"revision": rows[0]["revision"]} if rows[0]["revision"] else {})
    (work / "preflight_request.json").write_text(
        json.dumps({"aklr": str(tree), "recipe": "recipe.json", "weights": weights})
    )
    (work / "preflight.json").write_text(json.dumps({"weights": {"status": "deferred", "repos": rows}}))
    own = str(REPOSITORY / "benchmarks/workload/preflight.py")
    command = look or ["{python}", "-B", own, "weights", "--request", "{preflight_request}"]
    runner = {"programs": {"weights": command}, "preflight_request": {"accepted_licenses": list(accepted)}}
    values = {"out": work, "preflight": work / "preflight.json"}
    preflight.hold_the_licence_rule(runner, values | {"preflight_request": work / "preflight_request.json"})
    return work


@pytest.mark.parametrize("revision", [None, COMMIT, "v1"])
def test_a_tree_of_the_rule_passes(tmp_path, revision):
    work = run(tmp_path, [ROW | {"revision": revision}])
    assert ", admitted: " in (work / "licence_probe/look.log").read_text()


def test_the_runners_records_are_not_held_against_the_made_up_cache(tmp_path):
    work = run(tmp_path, [ROW], [RECORD])
    assert json.loads((work / "licence_probe/request.json").read_text())["accepted_licenses"] == []


def said(*lines):
    return ["{python}", "-c", f"print({chr(10).join(lines)!r})"]


@pytest.mark.parametrize(
    "look",
    [
        said("weights: present", f"  present    {REPO}: snapshot 000000000000, the cache names no license"),
        said("weights: present", f"  present    {REPO}: snapshot 000000000000, license apache-2.0"),
        said("nothing of any repository"),
        ["/no/such/program"],
    ],
)
def test_a_tree_older_than_the_rule_or_a_look_that_fails_stops(tmp_path, look):
    with pytest.raises(Stop) as stopped:
        run(tmp_path, [ROW], look=look)
    assert "the machine would refuse" in str(vars(stopped.value))


def test_a_bare_name_stops_before_any_look(tmp_path):
    with pytest.raises(Stop) as stopped:
        run(tmp_path, [ROW], [REPO], look=["/no/such/program"])
    assert "its name alone" in str(vars(stopped.value))
    assert not (tmp_path / "new/licence_probe").exists()


def test_a_directory_the_request_names_is_not_made_up(tmp_path):
    run(tmp_path, [{"repo": "/models/here", "revision": None}], look=["/no/such/program"])
    assert not (tmp_path / "new/licence_probe").exists()


@pytest.mark.parametrize("look", [True, False])
def test_the_stage_asks_where_the_machine_is_to_look_for_the_weights(tmp_path, monkeypatch, look):
    """① asks of a new sample whose weights it could not see, with the files the sample's preparation wrote."""
    asked = []
    for name in ("connected", "hold_the_guard_list", "agents_at_hand"):
        monkeypatch.setattr(preflight, name, lambda _: None)
    monkeypatch.setattr(preflight, "hold_the_machine_to", lambda *_: None)
    monkeypatch.setattr(preflight.checkimage, "hold", lambda *_: {})
    monkeypatch.setattr(preflight, "hold_the_licence_rule", lambda *said: asked.append(said))
    plan = {"limits_s": {"capture": 1}, "gpus": 1, "image": "i@sha256:0", "aiter_stack": "image"}
    prepared = {"plan": plan, "found": None, "weights": "deferred", "look": look, "values": {"out": "o"}}
    monkeypatch.setattr(preflight.new_sample, "prepare", lambda *_: prepared)
    runner = {"check": {}, "programs": {}}
    context = SimpleNamespace(
        rehearsal=False, runner=runner, config={"sample": "new"}, runner_file="r", samples=None
    )
    context.target = lambda: {}
    preflight.Preflight().run(context, tmp_path)
    assert asked == ([(runner, {"out": "o"})] if look else [])

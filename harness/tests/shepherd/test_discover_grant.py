"""One authorization for the machines of one run (discover.grant): what it binds, what it lets through and how what was
asked for is counted. Every way past it that is known is one case here."""

import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover import fake_machine, grant, provider  # noqa: E402

LIMITS = {
    "machine_starts": 3,
    "card_hours": 4,
    "gpus": 1,
    "job_s": 3600,
    "queue_s": 30,
    "model": dict.fromkeys(grant.MODEL, 5),
}


def put(path, said):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(said if isinstance(said, str) else json.dumps(said))
    return path


class Run:
    """A run's files and its authorization, taken by the run "one"."""

    def __init__(self, root, mode="ok", **limits):
        self.root, self.out = root, root / "run"
        self.out.mkdir(parents=True)
        self.gate = put(root / "gate.py", "pass\n")
        self.config = put(root / "flow.json", {"workload": "w"})
        settings = {"state": str(root / "machine"), "name_prefix": "ours", "mode": mode}
        runner = {
            "provider": "fake",
            "provider_settings": settings,
            "check": {"gate": ["py", str(self.gate)]},
        }
        self.runner = put(root / "runner.json", runner)
        asked = grant.request(self.out, self.config, self.runner)
        until = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        self.path = root / "grant.json"
        grant.sign(asked | LIMITS | {"not_after": until} | limits, self.path, "a person")
        grant.take(self.path, "one")
        self.jobs = 0

    def job(self, run_id="one", **more):
        self.jobs += 1
        out = self.out / f"job-{self.jobs}"
        out.mkdir()
        plan = put(out / "plan.json", {"gpus": 1})
        said = {
            "path": str(self.path),
            "run_id": run_id,
            "config": str(self.config),
            "runner": str(self.runner),
            "run": str(self.out),
        }
        job = {"name": f"j{self.jobs}", "out": str(out), "plan": str(plan), "run_s": 3600, "gpus": 1}
        return job | {"grant": said} | more

    def account(self):
        with grant.accounted(self.path) as said:
            return said

    def ran(self, end, held_s=None, **more):
        job = self.job(**more)
        grant.admit(job)
        grant.settle(self.path, job["grant"]["entry"], end, held_s)


def test_what_is_signed_says_the_run_and_is_not_written_over(tmp_path):
    run = Run(tmp_path)
    said = json.loads(run.path.read_text())
    assert set(said) == grant.KEYS and said["run"] == str(run.out) and said["name_prefix"] == "ours"
    assert said["provider"] == grant.of_provider("fake") != grant.state.digest(fake_machine.__file__)
    assert run.account() == {"authorization": grant.state.digest(run.path), "run_id": "one", "asked": []}
    with pytest.raises(grant.Refused, match="not written over"):
        grant.sign(said, run.path, "another")


@pytest.mark.parametrize(
    "changed, said",
    [
        ({"not_after": "2000-01-01T00:00:00+00:00"}, "was good until"),
        ({"not_after": "2999-01-01T00:00:00"}, "no offset from UTC"),
        ({"machine_starts": 0}, "machine_starts"),
        ({"card_hours": True}, "card_hours"),
        ({"model": {"requests": 1}}, "model"),
        ({"more": 1}, "nothing else"),
    ],
)
def test_an_authorization_that_is_not_whole_is_refused_and_leaves_nothing(tmp_path, changed, said):
    with pytest.raises(grant.Refused, match=said):
        Run(tmp_path, **changed)
    assert not (tmp_path / "grant.json").exists() and not (tmp_path / "grant.json.account").exists()


def test_it_holds_for_the_run_that_takes_it_first(tmp_path):
    run = Run(tmp_path)
    grant.take(run.path, "one")  # going on with it
    with pytest.raises(grant.Refused, match="taken by another run"):
        grant.take(run.path, "two")  # the same directory, emptied and started again, is another run
    with pytest.raises(grant.Refused, match="another run, or by none"):
        grant.admit(run.job(run_id="two"))


@pytest.mark.parametrize("fault", ["gone", "not json", "of another"])
def test_an_account_that_cannot_say_what_was_used_admits_nothing(tmp_path, fault):
    run = Run(tmp_path)
    account = Path(f"{run.path}.account")
    if fault == "gone":
        account.unlink()
    elif fault == "not json":
        account.write_text("{")
    else:
        account.write_text(json.dumps({"authorization": "0" * 64, "run_id": "one", "asked": []}))
    with pytest.raises(grant.Refused):
        grant.admit(run.job())
    with pytest.raises(grant.Refused):
        grant.take(run.path, "one")


def test_an_authorization_changed_after_it_was_signed_admits_nothing(tmp_path):
    run = Run(tmp_path)
    put(run.path, json.loads(run.path.read_text()) | {"machine_starts": 99})
    with pytest.raises(grant.Refused, match="not the one the account was opened for"):
        grant.admit(run.job())


@pytest.mark.parametrize("name", ["config", "runner", "gate", "programs", "head", "provider"])
def test_each_thing_it_binds_is_held(tmp_path, monkeypatch, name):
    run = Run(tmp_path)
    job = run.job()
    if name in ("config", "gate"):
        path = run.config if name == "config" else run.gate
        path.write_text(path.read_text() + " ")
    elif name == "runner":
        run.runner.write_text(run.runner.read_text() + " ")
    elif name == "programs":
        monkeypatch.setattr(grant.state, "programs_digest", lambda: "other")
    elif name == "head":
        monkeypatch.setattr(grant, "head", lambda: "0" * 40)
    else:
        monkeypatch.setattr(grant, "provider_file", lambda _: run.gate)
    with pytest.raises(grant.Refused, match=f"not what was authorized: {name}"):
        grant.admit(job)
    assert run.account()["asked"] == []


@pytest.mark.parametrize(
    "more, said",
    [
        ({"run_s": 3601}, "s for one job"),
        ({"gpus": 2}, "cards for one job"),
        ({"gpus": 0}, "cards for one job"),
        ({"out": "/tmp"}, "outside the authorized run"),
    ],
)
def test_a_job_beyond_what_one_may_be_is_refused(tmp_path, more, said):
    run = Run(tmp_path)
    with pytest.raises(grant.Refused, match=said):
        grant.admit(run.job(**more))
    assert run.account()["asked"] == []


def test_the_name_prefix_of_the_machines_is_held(tmp_path):
    run = Run(tmp_path, name_prefix="theirs")
    with pytest.raises(grant.Refused, match="name prefix"):
        grant.admit(run.job())


def test_a_dry_look_writes_nothing(tmp_path):
    run = Run(tmp_path)
    job = run.job()
    assert grant.admit(job, dry=True) is None and "entry" not in job["grant"]
    assert run.account()["asked"] == []


def test_one_machine_at_a_time(tmp_path):
    run = Run(tmp_path)
    grant.admit(run.job())
    with pytest.raises(grant.Refused, match="not accounted for yet"):
        grant.admit(run.job())


def test_starts_and_card_hours_are_held(tmp_path):
    run = Run(tmp_path)
    run.ran("succeeded", 1800)  # half a card hour
    run.ran("never_ran")  # a start, and no card hours
    assert grant.used(run.account()) == (2, 0.5)
    run.ran("not_made")  # no start at all
    run.ran("succeeded", 1800)
    assert grant.used(run.account()) == (3, 1.0)
    with pytest.raises(grant.Refused, match="3 of 3 machine starts used"):
        grant.admit(run.job())
    other = Run(tmp_path / "hours", card_hours=1.5)
    other.ran("succeeded", 3600)
    with pytest.raises(grant.Refused, match="1.00 of 1.5 card hours used, this may take 1.00"):
        grant.admit(other.job())


def test_what_is_not_seen_gone_keeps_what_was_reserved(tmp_path):
    run = Run(tmp_path)
    run.ran("succeeded", None)
    assert grant.used(run.account()) == (1, 1.0)


def test_nothing_more_after_a_job_that_ran_and_did_not_end_well(tmp_path):
    run = Run(tmp_path)
    run.ran("failed", 60)
    with pytest.raises(grant.Refused, match="takes another authorization"):
        grant.admit(run.job())


def test_an_entry_is_settled_once(tmp_path):
    run = Run(tmp_path)
    job = run.job()
    entry = grant.admit(job)
    grant.settle(run.path, entry, "not_made")
    with pytest.raises(grant.Refused, match="no open entry"):
        grant.settle(run.path, entry, "succeeded", 1)
    with pytest.raises(ValueError):
        grant.settle(run.path, entry, "taken_back")


def followed(run, mode, **more):
    """The job run by the stand-in machine in ``mode``, as run_on follows it; the record it wrote."""
    machines = fake_machine.Provider(run.root / "machine", mode)
    command = [sys.executable, "-c", "pass"]
    job, record = run.job(command=command, **more), {}
    path = Path(job["out"]) / "machine.json"
    try:
        provider.run_on(machines, job, record, path, queue_s=1, poll=0.1, between=0.1)
    except provider.MachineError as error:
        record["raised"] = str(error)
    return record, path


@pytest.mark.parametrize(
    "mode, end, again",
    [
        ("ok", "succeeded", False),
        ("fails", "failed", False),
        ("hangs", "failed", False),
        ("never-ready", "never_ran", True),
        ("no-start", "not_made", False),
    ],
)
def test_a_followed_job_is_settled_by_how_it_ended(tmp_path, mode, end, again):
    run = Run(tmp_path)
    started = time.time()
    record, path = followed(run, mode, run_s=2)
    assert [one["end"] for one in run.account()["asked"]] == [end], record
    assert provider.never_ran(path) is again
    assert time.time() - started < 60


def test_a_machine_not_seen_gone_admits_nothing_more(tmp_path):
    run = Run(tmp_path)
    _, path = followed(run, "not-verified", run_s=30)
    # it ran and ended well, and what it held stays reserved
    assert [one["end"] for one in run.account()["asked"]] == ["succeeded"]
    assert grant.used(run.account()) == (1, 30 / 3600)


def test_a_provider_that_knows_no_authorization_is_given_no_job_of_one(tmp_path):
    run = Run(tmp_path)

    class Old(fake_machine.Provider):
        admits = False

        def start(self, job):
            raise AssertionError("asked")

    job, record = run.job(command=["true"]), {}
    with pytest.raises(provider.MachineError, match="does not hold a job to an authorization"):
        provider.run_on(Old(run.root / "machine"), job, record, Path(job["out"]) / "machine.json", 1)
    assert record["state"] == "not made" and run.account()["asked"] == []


def test_a_refusal_at_the_machine_is_no_start(tmp_path):
    run = Run(tmp_path)
    record, _ = followed(run, "ok", run_s=999999)
    assert "s for one job" in record["raised"] and record["state"] == "not made"
    assert run.account()["asked"] == []


def listed(*ago_s):
    """Machines as a cluster lists them, each made so many seconds ago."""
    now = datetime.now(UTC)
    said = [(now - timedelta(seconds=s)).strftime("%Y-%m-%dT%H:%M:%SZ") for s in ago_s]
    return [{"name": f"ours-{n}", "phase": "Succeeded", "created": at} for n, at in enumerate(said)]


def test_machines_the_cluster_lists_since_it_was_signed_count_where_the_account_has_fewer(tmp_path):
    run = Run(tmp_path, machine_starts=2)
    later = listed(-5, -5)  # made after the signing, whatever second it was
    with pytest.raises(grant.Refused, match="2 of 2 machine starts used"):
        grant.admit(run.job(), machines=later)
    assert run.account()["asked"] == []
    grant.admit(run.job(), dry=True, machines=listed(3600, 3600, -5))  # those of before are not this run's
    run.ran("succeeded")
    grant.admit(run.job(), machines=listed(-5))  # the one the account holds already: not counted twice


@pytest.mark.parametrize(
    "machines", [[{"name": "ours-1"}], [{"created": "yesterday"}], [None], [{"created": 5}]]
)
def test_a_list_of_machines_that_cannot_be_read_admits_nothing(tmp_path, machines):
    run = Run(tmp_path)
    with pytest.raises(grant.Refused, match="list of machines cannot be read"):
        grant.admit(run.job(), machines=machines)
    assert run.account()["asked"] == []


def test_a_program_sent_beside_the_provider_is_part_of_what_is_authorized(tmp_path):
    run = Run(tmp_path / "a")
    own = put(tmp_path / "its/provider.py", "pass\n")
    sent = put(tmp_path / "its/pod_run.sh", "true\n")
    put(tmp_path / "its/notes.md", "one")
    before = grant.of_provider(str(own))
    put(tmp_path / "its/notes.md", "two")
    assert grant.of_provider(str(own)) == before  # not a program
    put(sent, "false\n")
    assert grant.of_provider(str(own)) != before
    assert run.account()["asked"] == []


def test_a_runner_that_names_no_prefix_for_its_machines_cannot_be_authorized(tmp_path):
    run = Run(tmp_path)
    put(run.runner, {"provider": "fake", "provider_settings": {"state": str(tmp_path / "m")}})
    with pytest.raises(grant.Refused, match="name no name_prefix"):
        grant.request(run.out, run.config, run.runner)

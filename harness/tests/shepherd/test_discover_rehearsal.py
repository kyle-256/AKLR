"""The synthetic rehearsal of a discovery run on a real issue: who may start it, that it cannot be taken for a real run
and the workflow that runs it. Nothing here needs more than pytest and PyYAML."""

import json
import re
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2]
SCRIPTS = HARNESS / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from common.github import BOT
from discover import publish, rehearsal, reply

WORKFLOWS = HARNESS / "automations/shepherd/workflows"
REAL_COMMAND = "/aklr-discover"
COMMAND = "/aklr-rehearsal"
RUN = "https://example.invalid/run/1"


class GitHub:
    def __init__(self, permission="write"):
        self.permission, self.comments, self.sent = permission, [], []

    def get(self, path):
        assert path.startswith("collaborators/")
        return {"permission": self.permission}

    def list(self, path, key=None):
        return [dict(c) for c in self.comments]

    def send(self, method, path, body):
        self.sent.append((method, path))
        if method == "PATCH":
            self.comments[int(path.rsplit("/", 1)[1])]["body"] = body["body"]
        else:
            self.comments.append({"id": len(self.comments), "user": {"login": BOT}, "body": body["body"]})

    def bodies(self, marker):
        return [c["body"] for c in self.comments if c["body"].startswith(marker)]


def event(body=COMMAND, sender="Someone", kind="User", pull_request=False):
    issue = {"number": 7, "body": "anything", "user": {"login": "author"}}
    if pull_request:
        issue["pull_request"] = {"url": "x"}
    return {"sender": {"login": sender, "type": kind}, "issue": issue, "comment": {"id": 9, "body": body}}


def question(name):
    return {
        "id": name,
        "priority": "P1",
        "call_site": {"function": "f"},
        "contract": "c",
        "gain_bound_of_step": 0.1,
        "gain_bound_of_request": 0.1,
    }


def replied(directory, ok=True, phases=("decode",)):
    part = {
        "about": {
            "load": "made up",
            "run": "1",
            "manual actions": "1",
            "what people did": "ran a local simulation",
        },
        "lists": {"reuse": [question("q1")], "kernel": [], "check": []},
        "hold": 0,
        "low": 0,
        "report": "## Questions\n\nA report.\n",
    }
    said = {"schema": reply.SCHEMA, "ok": ok, "stage": "rank", "why": "because", "problems": [], "unread": []}
    said["phases"] = {phase: part for phase in phases} if ok else {}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / reply.NAME).write_text(json.dumps(said))
    return directory


def test_the_command_and_the_real_one_cannot_be_taken_for_each_other():
    # startsWith in a workflow expression ignores case
    def starts(name):
        text = (WORKFLOWS / name).read_text()
        found = re.findall(r"startsWith\(github\.event\.(?:comment|issue)\.body, '([^']+)'\)", text)
        assert found
        return [prefix.lower() for prefix in found]

    assert all(not COMMAND.startswith(prefix) for prefix in starts("discover-campaign.yml"))
    assert all(not REAL_COMMAND.startswith(prefix) for prefix in starts("discover-rehearsal.yml"))
    assert not rehearsal.asked(REAL_COMMAND)


@pytest.mark.parametrize(
    "body, asked",
    [
        (COMMAND, True),
        (f"{COMMAND}\r\nanything after it is not read", True),
        (f"{COMMAND} now", False),
        (f"{COMMAND}x", False),
        (f" {COMMAND}", False),
        (f"please\n{COMMAND}", False),
        ("/AKLR-REHEARSAL", False),
        ("", False),
        (None, False),
    ],
)
def test_the_command_is_the_first_line_alone(body, asked):
    assert rehearsal.asked(body) is asked


@pytest.mark.parametrize(
    "users, permission, said, goes",
    [
        ("someone", "write", {}, True),
        ("other, SOMEONE\nthird", "admin", {}, True),
        ("someone", "read", {}, False),
        ("someone", "none", {}, False),
        ("other", "admin", {}, False),
        ("some one", "admin", {}, False),
        ("", "admin", {}, False),
        (None, "admin", {}, False),
        ("someone", "admin", {"pull_request": True}, False),
        ("someone", "admin", {"kind": "Bot"}, False),
        ("someone", "admin", {"body": REAL_COMMAND}, False),
    ],
)
def test_only_a_listed_user_who_can_write_starts_a_rehearsal(users, permission, said, goes):
    github = GitHub(permission)
    assert rehearsal.gate(github, event(**said), users) is goes
    assert len(github.comments) == int(goes)
    if goes:
        body = github.comments[0]["body"]
        assert body.startswith(f"<!-- aklr-rehearsal -->\n{rehearsal.BANNER}\n")
        assert "(synthetic rehearsal)" in body and "Taken up" in body


def test_the_step_of_the_gate_reports_whether_to_go_on(tmp_path, monkeypatch):
    (tmp_path / "event.json").write_text(json.dumps(event()))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(tmp_path / "event.json"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.delenv(rehearsal.USERS, raising=False)
    assert rehearsal.main(["gate"], GitHub()) == 0
    monkeypatch.setenv(rehearsal.USERS, "someone")
    assert rehearsal.main(["gate"], GitHub()) == 0
    assert (tmp_path / "output").read_text() == "go=false\ngo=true\n"


def test_a_rehearsal_and_a_real_run_leave_each_other_alone(tmp_path):
    github = GitHub()
    real = replied(tmp_path / "real", phases=("decode", "prefill"))
    assert publish.publish(github, 7, real, "success", RUN)
    of_real = [dict(c) for c in github.comments]
    assert len(of_real) == 3

    made_up = replied(tmp_path / "made_up", phases=("decode", "prefill"))
    assert rehearsal.post(github, 7, made_up, "success", RUN)
    assert github.comments[:3] == of_real and len(github.comments) == 6
    # asked again, it rewrites its own three
    assert rehearsal.post(github, 7, made_up, "success", f"{RUN}2")
    assert github.comments[:3] == of_real and len(github.comments) == 6
    assert all(f"{RUN}2" in c["body"] for c in github.comments[3:])

    # a rehearsal that fails withdraws its own reports only
    assert not rehearsal.post(github, 7, tmp_path / "nothing", "failure", f"{RUN}3")
    assert github.comments[:3] == of_real and len(github.comments) == 6
    assert sum(publish.WITHDRAWN in c["body"] for c in github.comments[3:]) == 2
    patched = len(github.sent)
    assert not rehearsal.post(github, 7, tmp_path / "nothing", "failure", f"{RUN}3")
    assert len(github.sent) == patched + 1, "a withdrawn report is not rewritten again"

    # and a real run that follows does not touch a comment of the rehearsal
    ours = [dict(c) for c in github.comments[3:]]
    assert not publish.publish(github, 7, tmp_path / "nothing", "failure", f"{RUN}4")
    assert github.comments[3:] == ours


@pytest.mark.parametrize("ok, outcome", [(True, "success"), (False, "failure"), (True, "cancelled")])
def test_every_comment_of_a_rehearsal_says_that_it_is_synthetic(tmp_path, ok, outcome):
    github = GitHub()
    rehearsal.post(github, 7, replied(tmp_path, ok=ok), outcome, RUN)
    assert github.comments
    for comment in github.comments:
        head, banner = comment["body"].split("\n")[:2]
        assert head.startswith("<!-- aklr-rehearsal") and banner == rehearsal.BANNER
        assert "<!-- aklr-discover" not in comment["body"]
    assert "## AKLR framework opportunities (synthetic rehearsal)" in github.comments[0]["body"]


def test_a_rehearsal_writes_nothing_but_its_own_comments(tmp_path):
    github = GitHub()
    publish.publish(github, 7, replied(tmp_path), "success", RUN)
    marked = rehearsal.Marked(github)
    assert marked.list("issues/7/comments") == []
    body = {"body": f"{publish.MARKER}\nover a real run"}
    for method, path, sent in (
        ("PATCH", "issues/comments/0", body),
        ("POST", "actions/workflows/discover-campaign.yml/dispatches", {"inputs": {}}),
        ("POST", "actions/workflows/discover-campaign.yml/dispatches", body),
        ("POST", "issues/7/comments", {"body": "without a marker"}),
    ):
        before = len(github.sent)
        with pytest.raises(ValueError):
            marked.send(method, path, sent)
        assert len(github.sent) == before


def test_the_reply_file_is_labelled(tmp_path):
    replied(tmp_path, phases=("decode", "prefill"))
    out = tmp_path / "upload/reply.json"
    assert rehearsal.main(["mark", "--reply", str(tmp_path / reply.NAME), "--out", str(out)]) == 0
    said = json.loads(out.read_text())
    assert said["synthetic"] == rehearsal.BANNER and said["schema"] == reply.SCHEMA
    for part in said["phases"].values():
        assert part["about"] == {"load": "made up", "nature": rehearsal.NATURE}
        assert part["report"].startswith("**Synthetic example.**\n")
    github = GitHub()
    assert rehearsal.post(github, 7, out.parent, "success", RUN)
    assert rehearsal.NATURE in github.comments[0]["body"]


@pytest.mark.parametrize("held", [None, "not json", "[]", '{"schema": "another"}'])
def test_what_is_not_a_reply_is_not_uploaded(tmp_path, held):
    if held is not None:
        (tmp_path / reply.NAME).write_text(held)
    out = tmp_path / "upload/reply.json"
    assert rehearsal.main(["mark", "--reply", str(tmp_path / reply.NAME), "--out", str(out)]) == 1
    assert not out.exists()


def workflow():
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load((WORKFLOWS / "discover-rehearsal.yml").read_text())


def test_only_a_new_comment_starts_the_workflow_and_it_is_off_by_default():
    said = workflow()
    # YAML reads the key `on` as true
    assert said[True] == {"issue_comment": {"types": ["created"]}}
    jobs = said["jobs"]
    assert set(jobs) == {"gate", "rehearse", "publish"}
    for name, job in jobs.items():
        assert "github.run_attempt == 1" in job["if"], name
    assert "vars.DISCOVER_REHEARSAL_ENABLED == 'true'" in jobs["gate"]["if"]
    assert jobs["rehearse"]["needs"] == "gate" and "needs.gate.outputs.go == 'true'" in jobs["rehearse"]["if"]
    assert "needs.gate.outputs.go == 'true'" in jobs["publish"]["if"]


def test_the_workflow_holds_no_secret_and_runs_the_commit_of_the_run():
    said = workflow()
    assert "secrets." not in json.dumps(said["jobs"]) and said["permissions"] == {}
    assert said["jobs"]["rehearse"]["permissions"] == {"contents": "read"}
    for job in said["jobs"].values():
        assert job["runs-on"] == "ubuntu-latest"
        for step in job["steps"]:
            assert not re.search(r"\$\{\{\s*(inputs|github\.event)\b", step.get("run", ""))
            if "uses" in step:
                assert re.fullmatch(r"actions/[\w-]+@[0-9a-f]{40}", step["uses"])
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["ref"] == "${{ github.sha }}"
                assert step["with"]["persist-credentials"] is False
    uploads = [
        step["with"]["path"]
        for step in said["jobs"]["rehearse"]["steps"]
        if "upload-artifact" in step.get("uses", "")
    ]
    assert uploads == ["${{ runner.temp }}/synthetic/reply.json"]
    ran = next(
        step["run"] for step in said["jobs"]["rehearse"]["steps"] if "discover.demo" in step.get("run", "")
    )
    assert "--models" not in ran

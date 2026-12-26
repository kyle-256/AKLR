"""A synthetic rehearsal on a real issue: the demo's path, and its reply posted on the issue that asked.

    /aklr-rehearsal

The command is the first line of a comment, alone. Nothing else of the issue or the comment is read: the workload, the
sample, the load and the answers are the demo's (discover/demo), made up on the spot; no model is asked, no GPU is used
and no key is needed. Only a user who can write to the repository and whose login is in DISCOVER_REHEARSAL_USERS may
ask, and an empty list admits nobody. The workflow is discover-rehearsal.yml; its steps are

    python3 -m discover.rehearsal gate                               # on the event: may this run go on?
    python3 -m discover.demo --out <new directory>                   # the path, on the made-up sample
    python3 -m discover.rehearsal mark --reply FILE --out FILE       # label its reply as synthetic
    python3 -m discover.rehearsal publish --issue N --results DIR --outcome success --run-url URL

Its comments carry their own markers, so they and the comments of a real run on the same issue never replace or withdraw
one another. Every comment and the file that leaves the job say that they are synthetic. Nothing here is registered as a
sample or counted as a result.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from common.github import Repository
from discover import intake, publish, reply

COMMAND = "/aklr-rehearsal"
USERS = "DISCOVER_REHEARSAL_USERS"
# The markers of a real run and of a rehearsal differ in this word.
REAL, OURS = "<!-- aklr-discover", "<!-- aklr-rehearsal"
BANNER = (
    "> **Synthetic example, not a real result.** The sample, the load and the answers are made up: nothing was "
    "measured and no model was asked."
)
NATURE = "synthetic rehearsal: a made-up sample and stand-in answers, not counted as a result"
TITLE = f"{publish.TITLE} (synthetic rehearsal)"
# What the demo says of its own run on a stand-in for GitHub, which is not true of the run on the issue.
OF_THE_DEMO = ("run", "manual actions", "what people did")


class Marked:
    """The issue's comments as a rehearsal sees them. publish.py writes and finds its comments through this: each gets the
    rehearsal's marker and the banner, and no comment of a real run can be seen or changed."""

    def __init__(self, repository):
        self.repository = repository
        self.ours = set()

    def list(self, path, key=None):
        found = []
        for comment in self.repository.list(path, key):
            if comment["body"].startswith(OURS):
                self.ours.add(f"issues/comments/{comment['id']}")
                head, _, rest = comment["body"].partition("\n")
                rest = rest.removeprefix(BANNER + "\n\n")
                found.append(comment | {"body": f"{REAL}{head.removeprefix(OURS)}\n{rest}"})
        return found

    def send(self, method, path, body):
        head, _, rest = body.get("body", "").partition("\n")
        allowed = path in self.ours if method == "PATCH" else re.fullmatch(r"issues/\d+/comments", path)
        if not head.startswith(REAL) or not allowed:
            raise ValueError(f"a rehearsal writes only its own comments, not {method} {path}")
        rest = rest.replace(publish.TITLE, TITLE, 1)
        marked = f"{OURS}{head.removeprefix(REAL)}\n{BANNER}\n\n{rest}"
        return self.repository.send(method, path, {"body": marked})


def asked(body):
    """Whether the comment's first line is the command and nothing else."""
    return (body or "").split("\n", 1)[0].rstrip() == COMMAND


def logins(text):
    return {name.lower() for name in re.split(r"[\s,]+", text or "") if name}


def gate(repository, event, users):
    """Whether the run goes on. If so, the issue is told."""
    user, issue = event["sender"]["login"], event["issue"]
    comment = event.get("comment") or {}
    if issue.get("pull_request") or event["sender"].get("type") != "User" or not asked(comment.get("body")):
        print(f"not a request for a rehearsal ({COMMAND} alone on the first line): nothing was done")
        return False
    if user.lower() not in logins(users):
        print(f"{user} is not in {USERS}: nothing was done")
        return False
    if not intake.permitted(repository, user):
        print(f"{user} cannot write to the repository: nothing was done")
        return False
    said = (
        f"{publish.TITLE}\n\nTaken up: a rehearsal of the path from a request to its reply. This comment is replaced "
        "by the result.\n"
    )
    publish.upsert(Marked(repository), issue["number"], publish.MARKER, said)
    return True


def mark(said):
    """The reply of the demo's run, labelled wherever a reader can meet a part of it."""
    phases = {}
    for name, part in said["phases"].items():
        report = part["report"] and f"**Synthetic example.**\n\n{part['report']}"
        about = {key: value for key, value in part["about"].items() if key not in OF_THE_DEMO}
        phases[name] = part | {"about": about | {"nature": NATURE}, "report": report}
    return {"synthetic": BANNER} | said | {"phases": phases}


def post(repository, issue, results, outcome, run_url):
    """publish.py's reply, under the rehearsal's markers. Returns whether the run produced its lists."""
    return publish.publish(Marked(repository), issue, results, outcome, run_url)


def main(argv=None, repository=None):
    """``repository`` stands in for GitHub in tests."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("gate", help="on the event in GITHUB_EVENT_PATH: may this run go on?")
    marking = steps.add_parser("mark", help="label a reply.json as synthetic")
    marking.add_argument("--reply", required=True, type=Path)
    marking.add_argument("--out", required=True, type=Path)
    posting = steps.add_parser("publish", help="write the reply on the issue")
    posting.add_argument("--issue", required=True, type=int)
    posting.add_argument("--results", required=True)
    posting.add_argument("--outcome", required=True, help="the result of the job that ran the demo")
    posting.add_argument("--run-url", required=True)
    args = parser.parse_args(argv)
    if args.step == "mark":
        said = reply.read(args.reply)
        if not said or said.get("schema") != reply.SCHEMA:
            print(f"no reply of this program's form at {args.reply}: nothing was written")
            return 1
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(mark(said), ensure_ascii=False, indent=1))
        return 0
    repository = repository or Repository(os.environ["GITHUB_REPOSITORY"])
    if args.step == "gate":
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        go = gate(repository, event, os.environ.get(USERS))
        if output := os.environ.get("GITHUB_OUTPUT"):
            with open(output, "a") as handle:
                handle.write(f"go={'true' if go else 'false'}\n")
        return 0
    if not post(repository, args.issue, args.results, args.outcome, args.run_url):
        print("the run produced no list")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

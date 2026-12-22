"""One comment per issue or pull request that shows its Worker runs.

Every refresh draws the whole comment from what GitHub holds: the runs, and the progress their jobs published. A lost or
repeated notification therefore does no harm, and no model runs. The comment is only a view: the conclusion of a run is a
comment of its own.
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from common.delegations import BOT, Delegations
from common.github_api import GitHubApi
from common.text import as_code

MARKER = "<!-- aklr-shepherd-dashboard -->"
SHOWN_RUNS = 10
PROGRESS = re.compile(r"progress-(\d+)-(\d+)-(\d+)")


class Dashboard:
    def __init__(self, github, delegations):
        self.github = github
        self.delegations = delegations

    def refresh(self, issue):
        runs = [delegation for delegation in self.delegations.all if delegation.issue == issue][-SHOWN_RUNS:]
        body = "\n\n".join([MARKER, "### Shepherd", *(self._section(run) for run in reversed(runs))])
        comments = self.github.list(f"issues/{issue}/comments?per_page=100")
        prior = [c for c in comments if c["user"]["login"] == BOT and c["body"].startswith(MARKER)]
        if prior:
            self.github.send("PATCH", f"issues/comments/{prior[0]['id']}", {"body": body})
        else:
            self.github.send("POST", f"issues/{issue}/comments", {"body": body})

    def _section(self, run):
        url = f"https://github.com/{self.github.repository}/actions/runs/{run.id}"
        lines = [f"**[Run {run.id}]({url})**, attempt {run.attempt}: {self.delegations.status(run)}"]
        targets = self._progress(run)
        if targets:
            lines += ["", "| Target | Now | Resume from | Reported (UTC) |", "| --- | --- | --- | --- |"]
            for name, facts in sorted(targets.items()):
                cells = [as_code(facts.get(key)) for key in ("stage", "checkpoint", "at")]
                lines.append(f"| {as_code(name)} | {' | '.join(cells)} |")
        return "\n".join(lines)

    def _progress(self, run):
        """What each target last reported in the run's current attempt."""
        latest = {}
        for artifact in self.github.list(f"actions/runs/{run.id}/artifacts?per_page=100", "artifacts"):
            name = PROGRESS.fullmatch(artifact["name"])
            if name and not artifact["expired"] and int(name[1]) == run.attempt:
                latest[name[2]] = max(latest.get(name[2], 0), int(name[3]))
        targets = {}
        for group, version in latest.items():
            # A snapshot that is gone or damaged hides its own targets only.
            try:
                snapshot = self._download(run, f"progress-{run.attempt}-{group}-{version}")
                events = [json.loads(line) for line in snapshot.splitlines()]
                for event in events:
                    targets.setdefault(event.pop("target"), {}).update(event)
            except (subprocess.CalledProcessError, OSError, ValueError, KeyError, AttributeError) as error:
                print(f"::warning::progress of run {run.id}, group {group}: {error}")
        return targets

    def _download(self, run, artifact):
        with tempfile.TemporaryDirectory() as directory:
            command = ["gh", "run", "download", str(run.id), "--repo", self.github.repository]
            subprocess.run([*command, "--name", artifact, "--dir", directory], check=True)
            return (Path(directory) / "events.jsonl").read_text()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True, type=int)
    arguments = parser.parse_args()
    github = GitHubApi(os.environ["GITHUB_REPOSITORY"])
    Dashboard(github, Delegations(github)).refresh(arguments.issue)


if __name__ == "__main__":
    main()

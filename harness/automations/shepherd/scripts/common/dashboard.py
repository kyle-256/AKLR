"""One comment per issue or pull request that shows its Worker runs while they run.

Each run draws its own section from the progress its jobs published, without a model. The comment is only a view: the
conclusion of a run is a comment of its own.
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from common.github_api import GitHubApi

BOT = "github-actions[bot]"
MARKER = "<!-- aklr-shepherd-dashboard -->"
SECTION = re.compile(r"<!-- run (\d+) -->\n(.*?)\n<!-- end -->", re.S)
KEPT_RUNS = 10
PROGRESS = re.compile(r"progress-(\d+)-(\d+)-(\d+)")
# The Worker's job wrote these texts and the comment shows them as code in a table, so nothing may end either.
TEXT = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._:/@%+,()-]{0,79}")


class Dashboard:
    def __init__(self, github, issue, run_id, attempt):
        self.github = github
        self.issue = issue
        self.run_id = run_id
        self.attempt = attempt

    def follow(self, interval=60):
        """Refresh until every Worker job of this run has ended."""
        while not self._workers_ended():
            self.refresh("running")
            time.sleep(interval)

    def refresh(self, status):
        url = f"https://github.com/{self.github.repository}/actions/runs/{self.run_id}"
        lines = [f"**[Run {self.run_id}]({url})**, attempt {self.attempt}: {status}", ""]
        targets = self.progress()
        if targets:
            lines += ["| Target | Now | Resume from | Reported (UTC) |", "| --- | --- | --- | --- |"]
            for name, facts in sorted(targets.items()):
                cells = [f"`{facts[key]}`" if key in facts else "-" for key in ("stage", "checkpoint")]
                lines.append(f"| {name} | {' | '.join(cells)} | {facts['at']} |")
        self._replace_section("\n".join(lines))

    def progress(self):
        """What each target last reported in this attempt."""
        latest = {}
        for artifact in self.github.list(f"actions/runs/{self.run_id}/artifacts", "artifacts"):
            name = PROGRESS.fullmatch(artifact["name"])
            if name and name[1] == self.attempt:
                latest[name[2]] = max(latest.get(name[2], 0), int(name[3]))
        targets = {}
        for group, version in latest.items():
            for line in self._download(f"progress-{self.attempt}-{group}-{version}").splitlines():
                event = json.loads(line)
                if all(isinstance(text, str) and TEXT.fullmatch(text) for text in event.values()):
                    targets.setdefault(event.pop("target"), {}).update(event)
        return targets

    def _workers_ended(self):
        jobs = self.github.list(f"actions/runs/{self.run_id}/jobs", "jobs")
        workers = [job for job in jobs if job["name"].startswith("worker")]
        return bool(workers) and all(job["status"] == "completed" for job in workers)

    def _download(self, artifact):
        with tempfile.TemporaryDirectory() as directory:
            command = ["gh", "run", "download", self.run_id, "--repo", self.github.repository]
            subprocess.run([*command, "--name", artifact, "--dir", directory], check=True)
            return (Path(directory) / "events.jsonl").read_text()

    def _replace_section(self, text):
        comments = self.github.list(f"issues/{self.issue}/comments")
        prior = [c for c in comments if c["user"]["login"] == BOT and c["body"].startswith(MARKER)]
        sections = dict(SECTION.findall(prior[0]["body"])) if prior else {}
        sections[self.run_id] = text
        recent = sorted(sections.items(), key=lambda section: int(section[0]))[-KEPT_RUNS:]
        drawn = [f"<!-- run {run} -->\n{section}\n<!-- end -->" for run, section in reversed(recent)]
        body = {"body": "\n\n".join([MARKER, "### Shepherd", *drawn])}
        if prior:
            self.github.send("PATCH", f"issues/comments/{prior[0]['id']}", body)
        else:
            self.github.send("POST", f"issues/{self.issue}/comments", body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--status", help="draw this status once instead of following the run")
    arguments = parser.parse_args()
    run = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    dashboard = Dashboard(GitHubApi(os.environ["GITHUB_REPOSITORY"]), arguments.issue, *run)
    if arguments.status:
        dashboard.refresh(arguments.status)
    else:
        dashboard.follow()


if __name__ == "__main__":
    main()

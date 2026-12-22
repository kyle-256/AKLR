"""GitHub from Python, through the `gh` command every hosted runner has."""

import json
import subprocess


class GitHubApi:
    """One repository. Paths are relative to it, like `commits/main`."""

    def __init__(self, repository):
        self.repository = repository

    def get(self, path):
        return self._call(path)

    def list(self, path, key=None):
        """Every item of a paginated list; `key` names the list in an object page, like `workflow_runs`."""
        pages = self._call("--paginate", "--slurp", path)
        return [item for page in pages for item in (page[key] if key else page)]

    def send(self, method, path, body):
        return self._call("--method", method, "--input", "-", path, body=body)

    def _call(self, *arguments, body=None):
        *options, path = arguments
        command = ["gh", "api", *options, f"repos/{self.repository}/{path}"]
        done = subprocess.run(command, input=json.dumps(body), capture_output=True, text=True, check=True)
        return json.loads(done.stdout or "null")

"""One GitHub repository, through the `gh` command every hosted runner has."""

import json
import subprocess


class GitHubRepository:
    """Paths are relative to the repository, like `commits/main`."""

    def __init__(self, name):
        self.name = name

    def get(self, path):
        return self._call(path)

    def list(self, path, key=None):
        """Every item of a paginated list. `key` names the list in an object page, like `workflow_runs`."""
        pages = self._call("--paginate", "--slurp", path)
        return [item for page in pages for item in (page[key] if key else page)]

    def send(self, method, path, body):
        return self._call("--method", method, "--input", "-", path, body=body)

    def download_artifact(self, run_id, name, directory):
        """Extract the artifact into the directory, which must not hold files of the same names."""
        command = ["gh", "run", "download", str(run_id), "--repo", self.name, "--name", name]
        subprocess.run([*command, "--dir", str(directory)], capture_output=True, text=True, check=True)

    def _call(self, *arguments, body=None):
        *options, path = arguments
        command = ["gh", "api", *options, f"repos/{self.name}/{path}"]
        done = subprocess.run(command, input=json.dumps(body), capture_output=True, text=True, check=True)
        return json.loads(done.stdout or "null")

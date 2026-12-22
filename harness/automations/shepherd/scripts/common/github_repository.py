"""One GitHub repository, through the `gh` command every hosted runner has."""

import io
import json
import subprocess
import time
import zipfile

DOWNLOAD_ATTEMPTS = 3
RETRY_SECONDS = 5


class DownloadError(Exception):
    """An artifact that could not be downloaded, with GitHub's reason."""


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

    def list_artifacts(self, run_id):
        """The artifacts of every attempt of the run."""
        return self.list(f"actions/runs/{run_id}/artifacts?per_page=100", "artifacts")

    def download_artifact(self, artifact, directory):
        """Extract an artifact that `list_artifacts` returned into the directory. Raises DownloadError."""
        command = ["gh", "api", f"repos/{self.name}/actions/artifacts/{artifact['id']}/zip"]
        for attempt in range(DOWNLOAD_ATTEMPTS):
            if attempt:
                time.sleep(RETRY_SECONDS)
            done = subprocess.run(command, capture_output=True)
            is_gone = b"HTTP 404" in done.stderr or b"HTTP 410" in done.stderr
            if done.returncode == 0 or is_gone:
                break
        if done.returncode != 0:
            raise DownloadError(f"{artifact['name']}: {done.stderr.decode().strip()}")
        try:
            with zipfile.ZipFile(io.BytesIO(done.stdout)) as archive:
                archive.extractall(directory)
        except zipfile.BadZipFile as error:
            raise DownloadError(f"{artifact['name']}: {error}") from error

    def _call(self, *arguments, body=None):
        *options, path = arguments
        command = ["gh", "api", *options, f"repos/{self.name}/{path}"]
        done = subprocess.run(command, input=json.dumps(body), capture_output=True, text=True, check=True)
        return json.loads(done.stdout or "null")

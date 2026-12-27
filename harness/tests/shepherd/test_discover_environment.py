"""What git is told through the environment of the programs the job runs outside the sandbox (run.quiet_environment):
the checkouts it may read, and nothing else the job configures that way."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover import run

# what a checkout step sets for its own requests
HEADER = "http.https://example.invalid/.extraheader"


@pytest.fixture
def job_environment(monkeypatch, tmp_path):
    """The job's environment with no git settings but the ones a test sets."""
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    (tmp_path / "gitconfig").write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.chdir(tmp_path)  # outside any repository: git lists only what it is told

    def says(count, *settings):
        monkeypatch.setenv("GIT_CONFIG_COUNT", count)
        for number, (key, value) in enumerate(settings):
            monkeypatch.setenv(f"GIT_CONFIG_KEY_{number}", key)
            monkeypatch.setenv(f"GIT_CONFIG_VALUE_{number}", value)

    return says


def seen():
    """``(environment, what git says it is told)`` of a program started as the job starts one; git has to run."""
    code = "import json, os, subprocess\n"
    code += "told = subprocess.run(['git', 'config', '--list'], capture_output=True, text=True)\n"
    code += "assert told.returncode == 0, told.stderr\n"
    code += "print(json.dumps([dict(os.environ), told.stdout.splitlines()]))"
    done = subprocess.run(
        [sys.executable, "-I", "-c", code],
        env=run.quiet_environment(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_git_is_told_which_checkouts_it_may_read(job_environment):
    job_environment("1", ("safe.directory", "/a/checkout"))
    environment, told = seen()
    assert told == ["safe.directory=/a/checkout"]
    assert environment["GIT_CONFIG_COUNT"] == "1"


def test_a_header_with_a_token_reaches_no_program(job_environment, monkeypatch):
    job_environment(
        "3",
        (HEADER, "Authorization: basic not-a-real-token-1"),
        ("safe.directory", "/a/checkout"),
        ("Safe.Directory", "*"),
    )
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'http.extraheader=Authorization: not-a-real-token-2'")
    environment, told = seen()
    assert told == ["safe.directory=/a/checkout", "safe.directory=*"]
    assert "not-a-real-token" not in json.dumps([environment, told])


def test_with_no_checkout_named_git_is_told_nothing(job_environment):
    job_environment("1", (HEADER, "Authorization: basic not-a-real-token-1"))
    environment, told = seen()
    assert told == [] and not any(
        name.startswith(("GIT_CONFIG_KEY", "GIT_CONFIG_VALUE")) for name in environment
    )
    assert "GIT_CONFIG_COUNT" not in environment


@pytest.mark.parametrize("count", ["5", "0", "", "-1", "two", "1000000000000"])
def test_a_count_that_does_not_fit_the_settings_leaves_git_able_to_run(job_environment, count):
    job_environment(count, ("safe.directory", "/a/checkout"))
    _, told = seen()
    assert told == (["safe.directory=/a/checkout"] if count in ("5", "1000000000000") else [])

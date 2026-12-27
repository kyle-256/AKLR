"""What the programs the job runs outside the sandbox get of its environment (run.quiet_environment): no key and no
way to sign in, and of what git is told only the checkouts it may read."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover import new_sample, run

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


@pytest.mark.parametrize("name", ["api_key", "password", "npm_config__authToken", "Client_Secret"])
def test_a_secret_is_dropped_whatever_the_case_of_its_name(monkeypatch, name):
    monkeypatch.setenv(name, "not-a-real-value")
    assert name not in run.quiet_environment()


@pytest.mark.parametrize(
    "name",
    [
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "SSH_AUTH_SOCK",
        "DOCKER_AUTH_CONFIG",
        "GIT_SSH_COMMAND",
        "npm_config__auth",
        "COMPOSER_AUTH",
        "MYSQL_PWD",
    ],
)
def test_a_way_to_sign_in_is_dropped(monkeypatch, name):
    monkeypatch.setenv(name, "not-a-real-value")
    assert name not in run.quiet_environment()


@pytest.mark.parametrize(
    "name, value, kept",
    [
        ("HTTPS_PROXY", "http://user:not-real@proxy.example:3128", "http://proxy.example:3128"),
        ("http_proxy", "user:not@real@proxy.example:3128", "proxy.example:3128"),
        ("ALL_PROXY", "socks5h://not-real@proxy.example:1080/", "socks5h://proxy.example:1080/"),
        ("NO_PROXY", "localhost,127.0.0.1,.example", "localhost,127.0.0.1,.example"),
        (
            "PIP_INDEX_URL",
            "https://u:not-real@index.example/simple?a=b#c",
            "https://index.example/simple?a=b#c",
        ),
        (
            "UV_EXTRA_INDEX_URL",
            "https://u:not-real@one.example/simple https://two.example/simple",
            "https://one.example/simple https://two.example/simple",
        ),
        ("A_SOURCE", "git+https://not-real@host.example/org/repo@v1", "git+https://host.example/org/repo@v1"),
        ("A_CONTACT", "someone@example.com", "someone@example.com"),
    ],
)
def test_an_address_loses_its_user_name_and_password_and_nothing_else(monkeypatch, name, value, kept):
    monkeypatch.setenv(name, value)
    assert run.quiet_environment()[name] == kept


def test_an_ordinary_name_that_only_looks_like_a_secret_stays(monkeypatch):
    ordinary = [
        "TOKENIZERS_PARALLELISM",
        "XKB_DEFAULT_KEYMAP",
        "KEYBOARD_LAYOUT",
        "KEYTIMEOUT",
        "monkey_patch",
    ]
    ordinary += ["SERVER_MAX_TOTAL_TOKENS", "max_tokens"]  # counts
    ordinary += ["OLDPWD", "GIT_AUTHOR_NAME", "AUTHORS_FILE"]  # near the names of MYSQL_PWD and of *_AUTH
    for name in ordinary:
        monkeypatch.setenv(name, "1")
    secrets = ["MONKEY_API_KEY", "SERVICE_TOKENS", "MAX_TOKENS_API_KEY"]
    for name in secrets:
        monkeypatch.setenv(name, "not-a-real-value")
    kept = run.quiet_environment()
    assert set(ordinary) <= set(kept) and not set(secrets) & set(kept)


# a provider of machines that writes down what it can sign in with, and makes none
ASKING = """
import json, os
from pathlib import Path

class Provider:
    def start(self, job):
        Path(job["out"], "provider_saw.json").write_text(json.dumps(dict(os.environ)))
        raise RuntimeError("no machine here")

def provider(settings):
    return Provider()
"""


def test_how_to_sign_in_reaches_the_provider_of_machines_and_no_program(tmp_path, monkeypatch):
    signing_in = {
        "SSH_AUTH_SOCK": "/nowhere/agent.sock",
        "GIT_SSH_COMMAND": "ssh -i /nowhere/key",
        "HTTPS_PROXY": "http://user:not-real@proxy.example:3128",
    }
    for name, value in signing_in.items():
        monkeypatch.setenv(name, value)
    (tmp_path / "machines.py").write_text(ASKING)
    says = [sys.executable, "-I", "-c", "import json, os; print(json.dumps(dict(os.environ)))"]
    settings = {
        "provider": str(tmp_path / "machines.py"),
        "programs": {"capture": says, "admission": says},
        "preflight_request": {},
    }
    plan = {"request": "comment-1", "stand_in": False, "limits_s": {"capture": 60, "start": 60}}

    with pytest.raises(new_sample.Stop):
        new_sample.sample_on_a_machine(settings, plan, tmp_path, time.time() + 60, {}, look=False)
    asked = json.loads((tmp_path / "provider_saw.json").read_text())
    assert {name: asked.get(name) for name in signing_in} == signing_in

    new_sample.run_program(settings, "admission", {}, tmp_path / "admission.log", 60)
    got = json.loads((tmp_path / "admission.log").read_text())
    assert "SSH_AUTH_SOCK" not in got and "GIT_SSH_COMMAND" not in got
    assert got["HTTPS_PROXY"] == "http://proxy.example:3128"

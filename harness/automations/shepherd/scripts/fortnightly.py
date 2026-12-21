"""The fortnightly schedule and the GitHub API, shared by release_gate.py and stack_candidates.py.

Release Fridays are 2026-12-11 and every second Friday after it, in Beijing time; the stack check
runs on the Sunday of the same week.
"""

import json
import subprocess
from datetime import date, datetime, timedelta, timezone

BEIJING = timezone(timedelta(hours=8))
ANCHOR_FRIDAY = date(2026, 12, 11)


def beijing_today():
    return datetime.now(BEIJING).date()


def is_fortnightly_week(day):
    return (day - ANCHOR_FRIDAY).days // 7 % 2 == 0


def gh_api(*arguments):
    return json.loads(
        subprocess.run(["gh", "api", *arguments], capture_output=True, text=True, check=True).stdout
    )


def github_api(path):
    return gh_api(path)


def github_list(path, key=None):
    """Every item of a paginated list; key names the list in an object page, like workflow_runs."""
    pages = gh_api("--paginate", "--slurp", path)
    return [item for page in pages for item in (page[key] if key else page)]

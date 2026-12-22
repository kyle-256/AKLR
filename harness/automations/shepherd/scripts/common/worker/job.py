"""How a script exchanges values with its GitHub Actions job."""

import json
import os

from common.worker.contract import ContractError


def read_json_variable(name):
    try:
        return json.loads(os.environ[name])
    except ValueError as error:
        raise ContractError(f"{name} is not JSON: {error}") from error


def set_outputs(values):
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for name, value in values.items():
            text = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))
            output.write(f"{name}={text}\n")


def add_summary(markdown):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        summary.write(markdown)

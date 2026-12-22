"""What every Worker workflow shares: who asked, what was planned, how each target ended.

A plan is `plan.json`: the request header and the targets. A result is one JSON file per target: the planned
target, its outcome, the request, run and attempt it belongs to, and optionally `details`, an object only the
scenario reads. The outcome says how the execution ended; a successful result also says in `goal_met` whether the
target reached its goal, which the scenario judges. Artifacts are `plan-<run_id>-<attempt>`,
`result-<run_id>-<attempt>-<group>` and `report-<run_id>-<attempt>`, the last with the suffix `-unmet` when a
finished target missed its goal or stopped short of it. A scenario adds its own target fields and checks them; it does not repeat what is
checked here.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from progress import ProgressReporter

MAX_TARGETS = 64
TARGET_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
REQUEST = re.compile(r"(?:comment|run)-[1-9][0-9]{0,18}")
ISSUE = re.compile(r"|[1-9][0-9]{0,9}")
RUN_ID = re.compile(r"[1-9][0-9]*")
OUTCOMES = ("success", "failure", "interrupted", "stopped")
FINISHED_OUTCOMES = ("success", "stopped")
PLAN_FIELDS = {"request", "planned_by", "continues", "issue", "deliver", "head", "targets"}
PLAN_ARTIFACT = re.compile(r"plan-([1-9][0-9]*)-([1-9][0-9]*)")
RESULT_ARTIFACT = re.compile(r"result-([1-9][0-9]*)-([1-9][0-9]*)-(0|[1-9][0-9]*)")
NEXT_STEP = {
    "success": "done",
    "unmet": "finished without meeting its goal, needs a decision",
    "stopped": "stopped on purpose, not retried, needs a decision",
    "failure": "failed, rerun with the command below",
    "interrupted": "interrupted, rerun with the command below",
    "missing": "no result uploaded, rerun with the command below",
}
MISSING = {"outcome": "missing", "attempt": "-"}


class Rejected(Exception):
    """Evidence that does not belong to this run or does not match its plan."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def load_json_env(name):
    try:
        return json.loads(os.environ[name])
    except ValueError as error:
        raise ValueError(f"{name} is not JSON: {error}") from error


def checked_request(request):
    if not isinstance(request, str) or not REQUEST.fullmatch(request):
        raise ValueError(f"REQUEST must be comment-<id> or run-<id>: {request!r}")
    return request


def checked_targets(targets, keys, defaults):
    """The targets with defaults filled in, each with exactly these keys and an id of its own."""
    if not isinstance(targets, list) or not 1 <= len(targets) <= MAX_TARGETS:
        raise ValueError(f"targets must be a JSON array of 1 to {MAX_TARGETS} targets")
    checked = []
    for target in targets:
        if not isinstance(target, dict):
            raise ValueError(f"each target must be an object: {target!r}")
        target = {**defaults, **target}
        if set(target) != keys:
            raise ValueError(f"each target must have exactly the keys {sorted(keys)}: {target!r}")
        if not isinstance(target["id"], str) or not TARGET_ID.fullmatch(target["id"]):
            raise ValueError(f"target id must be a lowercase slug of at most 64 characters: {target['id']!r}")
        checked.append(target)
    ids = [target["id"] for target in checked]
    if len(set(ids)) != len(ids):
        raise ValueError(f"target ids must be unique, found a duplicate in {ids}")
    return checked


def planning_run():
    """The Shepherd run in the context gh-aw passes; empty when a person dispatched the Worker."""
    if not os.environ["AW_CONTEXT"]:
        return ""
    context = load_json_env("AW_CONTEXT")
    run_id = context.get("run_id") if isinstance(context, dict) else None
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        raise ValueError(f"AW_CONTEXT must name the calling run: {context!r}")
    return run_id


def save_plan(targets):
    """Write plan.json from the workflow's common inputs and these targets, and output the request."""
    issue = os.environ["ISSUE"]
    if not ISSUE.fullmatch(issue):
        raise ValueError(f"ISSUE must be empty or an issue number: {issue!r}")
    continues = os.environ["CONTINUES"]
    if continues and not RUN_ID.fullmatch(continues):
        raise ValueError(f"CONTINUES must be empty or a run id: {continues!r}")
    deliver = os.environ["DELIVER"]
    if deliver not in ("true", "false"):
        raise ValueError(f"DELIVER must be 'true' or 'false': {deliver!r}")
    head = os.environ["GITHUB_SHA"]
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError(f"GITHUB_SHA must be a full commit SHA: {head!r}")
    plan = {
        "request": checked_request(os.environ["REQUEST"]),
        "planned_by": planning_run(),
        "continues": continues,
        "issue": issue,
        "deliver": deliver == "true",
        "head": head,
        "targets": targets,
    }
    Path("plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"request={plan['request']}\n")


def current_attempt():
    """The request, run and attempt that every result of this job carries."""
    run_id, attempt = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    if not RUN_ID.fullmatch(run_id) or not RUN_ID.fullmatch(attempt):
        raise ValueError(f"GITHUB_RUN_ID and GITHUB_RUN_ATTEMPT must be numbers: {run_id!r}, {attempt!r}")
    return {"request": checked_request(os.environ["REQUEST"]), "run_id": run_id, "attempt": int(attempt)}


def save_result(target, outcome, attempt, goal_met=None, details=None):
    """Write a target's result. `goal_met` is a boolean for a success and is left out for every other outcome."""
    if (type(goal_met) is bool) != (outcome == "success"):
        raise ValueError(f"goal_met must be a boolean exactly for a success: {outcome}, {goal_met!r}")
    result = {**target, "outcome": outcome, **attempt}
    if goal_met is not None:
        result["goal_met"] = goal_met
    if details is not None:
        result["details"] = details
    results = Path("results")
    results.mkdir(exist_ok=True)
    (results / f"{target['id']}.json").write_text(json.dumps(result, indent=2) + "\n")
    ProgressReporter().report(target["id"], target_status(result))


def matches(result, target, attempt):
    """Whether a result is this planned target's, from this request, run and attempt, with a known outcome."""
    if not isinstance(result, dict) or result.get("outcome") not in OUTCOMES:
        return False
    if not isinstance(result.get("details", {}), dict):
        return False
    found = {key: value for key, value in result.items() if key != "details"}
    expected = {**target, "outcome": result["outcome"], **attempt}
    if result["outcome"] == "success":
        if type(result.get("goal_met")) is not bool:
            return False
        expected["goal_met"] = result["goal_met"]
    return json.dumps(found, sort_keys=True) == json.dumps(expected, sort_keys=True)


def finished_before(target, attempt):
    """Whether an earlier attempt of this run finished the target, so that a rerun skips it."""
    for path in sorted(Path("artifacts").glob(f"result-{attempt['run_id']}-*-*/{target['id']}.json")):
        artifact = RESULT_ARTIFACT.fullmatch(path.parent.name)
        if not artifact or int(artifact[2]) >= attempt["attempt"]:
            continue
        try:
            result = json.loads(path.read_text())
        except ValueError:
            continue
        if matches(result, target, {**attempt, "attempt": int(artifact[2])}):
            if result["outcome"] in FINISHED_OUTCOMES:
                return True
    return False


def read_json(path):
    require(path.is_file() and not path.is_symlink(), f"{path.parent.name}/{path.name} is not a regular file")
    try:
        return json.loads(path.read_text())
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise Rejected(f"{path.parent.name}/{path.name} is not JSON") from None


def read_artifacts(root, run_id, run_attempt):
    require(root.is_dir(), f"no artifact directory {root}")
    entries = sorted(root.iterdir())
    if entries == [root / "plan.json"]:
        # download-artifact v8 flattens the plan when no Worker returned any evidence.
        return read_json(entries[0]), {}
    plans, results = {}, {}
    for entry in entries:
        plan = PLAN_ARTIFACT.fullmatch(entry.name)
        artifact = plan or RESULT_ARTIFACT.fullmatch(entry.name)
        require(artifact and entry.is_dir() and not entry.is_symlink(), f"unexpected artifact {entry.name!r}")
        require(artifact[1] == run_id, f"{entry.name} is not from run {run_id}")
        require(int(artifact[2]) <= run_attempt, f"{entry.name} is from an attempt after {run_attempt}")
        if plan:
            require(
                [path.name for path in entry.iterdir()] == ["plan.json"],
                f"{entry.name} holds more than plan.json",
            )
            plans[int(plan[2])] = read_json(entry / "plan.json")
        else:
            results[int(artifact[2]), int(artifact[3])] = entry
    require(plans, f"no plan artifact for run {run_id}")
    latest = plans[max(plans)]
    require(all(plan == latest for plan in plans.values()), f"the plan artifacts of run {run_id} differ")
    return latest, results


def check_plan(plan, head, check_targets):
    require(
        isinstance(plan, dict) and set(plan) == PLAN_FIELDS,
        f"plan.json must hold exactly {sorted(PLAN_FIELDS)}",
    )
    require(
        isinstance(plan["issue"], str) and ISSUE.fullmatch(plan["issue"]),
        "plan issue is not empty or a number",
    )
    for name in ("planned_by", "continues"):
        require(
            isinstance(plan[name], str) and (not plan[name] or RUN_ID.fullmatch(plan[name])),
            f"plan {name} is not empty or a run id",
        )
    require(type(plan["deliver"]) is bool, "plan deliver is not a boolean")
    require(plan["head"] == head, f"plan head is not this run's commit {head}")
    try:
        checked_request(plan["request"])
        check_targets(plan["targets"])
    except ValueError as error:
        raise Rejected(str(error)) from error
    for target in plan["targets"]:
        require(
            type(target.get("group")) is int and target["group"] >= 0,
            f"target {target['id']} has no valid group",
        )


def latest_results(artifacts, plan, run_id):
    """Each target's result from the latest attempt that uploaded one, checked against the plan."""
    planned = {target["id"]: target for target in plan["targets"]}
    results = {}
    for (attempt, group), directory in sorted(artifacts.items()):
        for path in sorted(directory.iterdir()):
            where = f"{directory.name}/{path.name}"
            target = planned.get(path.stem) if path.suffix == ".json" else None
            require(target, f"{where} is not a planned target")
            require(group == target["group"], f"{where} is not in planned group {target['group']}")
            result = read_json(path)
            target = {key: value for key, value in target.items() if key != "group"}
            expected = {"request": plan["request"], "run_id": run_id, "attempt": attempt}
            require(matches(result, target, expected), f"{where} does not match its artifact and plan")
            results[target["id"]] = result
    return results


def target_status(result):
    """The outcome, except that a success which missed its goal is `unmet`."""
    return "unmet" if result.get("goal_met") is False else result["outcome"]


def overall_status(statuses):
    order = ("failure", "interrupted", "missing", "unmet", "stopped", "success")
    return next(status for status in order if status in statuses)


def render(plan, results, run_id, run_attempt, summary, scenario):
    issue = f"#{plan['issue']}" if plan["issue"] else "none"
    inputs = [{key: target[key] for key in scenario["target_inputs"]} for target in plan["targets"]]
    headings = ["Target", "Status", "Attempt", "Group", *scenario["columns"], "Next step"]
    lines = [
        f"# {scenario['title']}",
        "",
        scenario["notice"],
        "",
        f"- Request: {plan['request']}",
        f"- Planned by run: {plan['planned_by'] or 'none, dispatched directly'}",
        f"- Continues run: {plan['continues'] or 'none'}",
        f"- Head: `{plan['head']}`",
        f"- Run: {run_id}, attempt {run_attempt}",
        f"- Issue: {issue}",
        f"- Status: {summary['status']}",
        f"- Complete: {str(summary['complete']).lower()}",
        f"- Deliver: {str(summary['deliver']).lower()}",
        "",
        f"| {' | '.join(headings)} |",
        f"|{' --- |' * len(headings)}",
    ]
    for target in plan["targets"]:
        result = results.get(target["id"], MISSING)
        cells = [target["id"], target_status(result), result["attempt"], target["group"]]
        cells += [column(target, result) for column in scenario["columns"].values()]
        cells.append(NEXT_STEP[target_status(result)])
        lines.append(f"| {' | '.join(map(str, cells))} |")
    lines += [
        "",
        "## Rerun",
        "",
        "Each target shows its result from the latest attempt that uploaded one.",
        "",
        f"- Resume unfinished groups: `gh run rerun {run_id} --failed`",
        f"- Start a new run of the same plan: `gh workflow run {scenario['workflow']}.yml "
        f"-f issue={plan['issue']} -f targets='{json.dumps(inputs, separators=(',', ':'))}' "
        f"-f deliver={str(plan['deliver']).lower()}`",
    ]
    return "\n".join(lines) + "\n"


def summarize(artifacts, run_id, run_attempt, head, scenario):
    plan, result_artifacts = read_artifacts(artifacts, run_id, run_attempt)
    check_plan(plan, head, scenario["check_targets"])
    results = latest_results(result_artifacts, plan, run_id)
    planned_results = [results.get(target["id"], MISSING) for target in plan["targets"]]
    statuses = [target_status(result) for result in planned_results]
    status = overall_status(statuses)
    unmet = "-unmet" if {"unmet", "stopped"} & set(statuses) else ""
    summary = {
        "issue": plan["issue"],
        "deliver": plan["deliver"] and status == "success",
        "complete": all(result["outcome"] in FINISHED_OUTCOMES for result in planned_results),
        "status": status,
        "artifact": f"report-{run_id}-{run_attempt}{unmet}",
    }
    return render(plan, results, run_id, run_attempt, summary, scenario), summary


def report_main(scenario):
    """Write report.md, the step summary and the outputs issue, deliver, complete, status and artifact.

    `scenario` gives `title`, `notice`, `workflow`, `target_inputs` (the target fields a person dispatches),
    `check_targets(targets)`, which raises ValueError, and `columns`, a dict of heading to `f(target, result)`.
    Evidence that does not check out gives status=rejected and exit code 1.
    """
    parser = argparse.ArgumentParser(description="Report a Worker run from its artifacts.")
    parser.add_argument("--artifacts", default="artifacts", help="directory the artifacts were downloaded to")
    parser.add_argument("--report", default="report.md", help="report file to write")
    args = parser.parse_args()
    run_id, run_attempt = os.environ["GITHUB_RUN_ID"], int(os.environ["GITHUB_RUN_ATTEMPT"])
    exit_code = 0
    try:
        report, outputs = summarize(
            Path(args.artifacts), run_id, run_attempt, os.environ["GITHUB_SHA"], scenario
        )
    except Rejected as rejection:
        print(f"rejected: {rejection}", file=sys.stderr)
        report = f"# {scenario['title']}\n\nRejected: {rejection}\n"
        outputs = {"issue": "", "deliver": False, "complete": False, "status": "rejected", "artifact": ""}
        exit_code = 1
    Path(args.report).write_text(report)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as step_summary:
        step_summary.write(report)
    with open(os.environ["GITHUB_OUTPUT"], "a") as github_output:
        for name, value in outputs.items():
            github_output.write(f"{name}={json.dumps(value) if type(value) is bool else value}\n")
    return exit_code

"""A rehearsal of the whole flow without a GPU and without a model: the stages' own programs run for real where they can,
and what needs a model or a card is stood in for. discover/standins/flow.py holds the programs a rehearsed runner names.

A rehearsal's set-up directory holds runner.json, flow.json and fault.json. The first two are what a run is started on;
fault.json is read as the run goes and says what to break, so a run can be stopped by a fault and gone on with once it
is taken away. Two candidates are walked to the card: one that gains, and one that does not and is rolled back.

A set-up made with the records of a card job that really ran (--records) walks one candidate, which carries that job's
patch, and the stand-in for the card's machine returns what that machine returned: from ⑧ on the flow reads real
records. The stages before it are stood in for as ever.
"""

import contextlib
import json
import subprocess
from pathlib import Path

from discover import endpoint, job
from discover.demo import answers
from discover.flow import state
from discover.flow.engine import LEDGER, Refused
from discover.flow.interface import JUDGED, PASSED, Outcome, Stop

SCRIPTS = Path(__file__).resolve().parents[2]
STAND_INS = SCRIPTS / "discover/standins/flow.py"
# what the synthetic sample stands in for
WORKLOAD, CONCURRENCY = "glm52-fp8/mi355x/sglang/8k1k", 48
# STAGE:FAULT, at least one for each of the ten stages of the acceptance rules, with the reason the records of that
# stage then have to give. A fault asked for that does not show makes the rehearsal worth nothing.
FAULTS = {
    "preflight": {"image": "preflight"},
    "sample": {"admission": "admission", "machine": "machine"},
    "baseline": {"noisy": "noisy_baseline"},
    "discover": {"analysis": "analysis_failed"},
    "triage": {"unknown": "unknown_contract"},
    "patch": {"core": "out_of_scope"},
    "verify": {"guard": "guard_changed", "tests": "tests_failed"},
    "review": {"refuse": "not_allowed"},
    "card": {"precision": "precision", "memory": "memory", "isolation": "isolation"},
    "compare": {"noise": "no_gain"},
    "decide": {"restore": "machine_not_seen_gone"},
}
WALKED = 2


def own_checkout(into, commit=None):
    """``commit`` of this repository, or the one it is at, checked out in ``into``. A run on a runner has its AKLR
    tree in a checkout beside the one its programs are in, and so does a rehearsal: a program that runs apart is
    given that tree and not the repository it is part of, and here it shows if it needs more of its own than it is
    given."""
    repository = SCRIPTS.parents[3]
    git = ["git", "-c", "safe.directory=*", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false"]

    def run(*argv):
        done = subprocess.run([*git, *argv], capture_output=True, text=True, umask=0o022, check=False)
        if done.returncode:
            raise Refused(f"no checkout for the rehearsal's tree: git: {done.stderr.strip()[-300:]}")
        return done.stdout.strip()

    commit = commit or run("-C", str(repository), "rev-parse", "HEAD")
    run("clone", "-q", "--shared", "--no-checkout", str(repository), str(into))
    run("-C", str(into), "checkout", "-q", "--detach", commit)
    return into


def card_job(records):
    """``(job.json, candidate, its patch, its comparison)`` of the card job kept at ``records``: job/ as it was sent to
    the machine and machine/ as it came back. It is of one candidate, which has a patch."""
    records = Path(records)
    try:
        job = json.loads((records / "job/job.json").read_text())
        ((name, files),) = job["candidates"].items()
        compared = json.loads((records / f"machine/compare/{name}.json").read_text())
        return job, name, records / "job" / files["patch"], compared
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Refused(f"no card job of one patched candidate at {records}: {error}") from error


def recorded(setup):
    """What a set-up says of the card job it replays, {"records", "as_written"}; None where it replays none."""
    path = Path(setup) / "records.json"
    return json.loads(path.read_text()) if path.is_file() else None


def set_up(directory, tree, faults, records=None, as_written=False):
    """Write the files of a rehearsal and return the path of its flow.json. A set-up that is there is kept as it is,
    but for the faults. ``tree``: the AKLR tree it runs on; None: a checkout of its own (own_checkout). ``records``:
    a card job that really ran (card_job), whose records the card's stand-in returns; ``as_written``: without judging
    its memory again."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    state.write_json(directory / "fault.json", faults)
    config = directory / "flow.json"
    replay = {"records": str(Path(records).resolve()), "as_written": as_written} if records else None
    if config.exists():
        if replay and replay != recorded(directory):
            raise Refused(f"the set-up at {directory} was not made with these records: give another")
        return config
    commit, goal = None, None
    if replay:
        job, _, _, compared = card_job(replay["records"])
        commit, goal = compared["versions"]["A"]["aklr_sha"], job["goal"]
        state.write_json(directory / "records.json", replay)
    tree = own_checkout(directory / "tree", commit) if tree is None else Path(tree).resolve()
    program = ["{python}", "-B", "-m", "discover.standins.flow", str(directory)]
    runner = {
        "rehearsal": True,
        "tree": str(tree),
        "uncommitted_tree": True,  # on whatever checkout this is
        "keep": str(directory / "kept"),
        "provider": str(STAND_INS),
        "provider_settings": {"state": str(directory / "machine"), "setup": str(directory)},
        "programs": {
            "preflight": [*program, "preflight", "{preflight_request}", "{preflight}"],
            "capture": [*program, "capture", "{plan}", "{out}", "--tree", "{tree}"],
            "admission": [*program, "admission", "{plan}", "{out}", "{admission}"],
            "card": [*program, "card", "{job}", "{out}"],
        },
        "limits_s": {
            "total": 1800,
            "preflight": 300,
            "start": 30,
            "capture": 600,
            "admission": 300,
            "card": 600,
        },
        "poll_s": 0.2,
    }
    state.write_json(directory / "runner.json", runner)
    said = {"runner": "runner.json", "samples": "samples.json", "workload": WORKLOAD}
    model = state.read_json(endpoint.LIMITS)
    del model["weights"]
    limits = {"machine_starts": 8, "card_hours": 100, "candidates": 8, "rounds": 3, "model": model}
    said |= {"concurrency": CONCURRENCY, "limits": limits}
    if goal:
        said["goal"] = goal
    state.write_json(config, said)
    return config


@contextlib.contextmanager
def answered(context, out):
    """Around the analysis job: the arguments of a replay, with stand-in answers written from the pack once it is
    built (discover.demo.answers), as the demonstration of a new sample does."""
    real = job.pack_sample

    def pack_and_answer(entry, where):
        real(entry, where)
        answers.write(where, Path(context.runner["tree"]), out / "answers")
        if context.fault.get("discover") == "analysis":
            next((out / "answers").glob("*/logs/analysis/g1.answer")).unlink()

    job.pack_sample = pack_and_answer
    try:
        yield ["--new-samples", context.runner_file, "--replay", str(out / "answers")]
    finally:
        job.pack_sample = real


def _candidates(context):
    return state.read_json(context.output("discover", "candidates"))


def triage(context, out, items):
    found = _candidates(context)
    walked = 1 if recorded(context.runner["provider_settings"]["setup"]) else WALKED
    walked = sorted(context.record("discover")[0]["candidates"])[:walked]
    outcomes = {}
    for item in items:
        section = found[item]["section"]
        state.write_json(out / f"{item}.json", {"class": section, "why": "stand-in", "stand_in": True})
        left = {"triage": f"{item}.json"}  # every candidate has one, as of the program it stands for
        if context.fault.get("triage") == "unknown" and item == walked[0]:
            said = "its contract is not in the tree's list"
            outcomes[item] = Outcome(JUDGED, "unknown_contract", "triage", said, "cannot_judge", outputs=left)
        elif item in walked:
            outcomes[item] = Outcome(PASSED, outputs=left)
        else:
            where = {"kernel": "kernel_target", "hold": "waits_for_person"}.get(section, "cannot_judge")
            outcomes[item] = Outcome(JUDGED, section, "triage", "", where, outputs=left)
    return outcomes


def patch(context, out, items):
    outcomes = {}
    replay = recorded(context.runner["provider_settings"]["setup"])
    for index, item in enumerate(sorted(items)):
        if replay:  # the recorded job's own, byte for byte: its records are of this patch
            (out / f"{item}.patch").write_bytes(card_job(replay["records"])[2].read_bytes())
            outcomes[item] = Outcome(PASSED, outputs={"patch": f"{item}.patch"})
            continue
        below = "aklr/core" if context.fault.get("patch") == "core" and index == 0 else "aklr/plugins"
        name = f"{below}/rehearsal_{item.replace('-', '_').lower()}.py"
        lines = [f"diff --git a/{name} b/{name}", "new file mode 100644", "--- /dev/null", f"+++ b/{name}"]
        lines += [
            "@@ -0,0 +1,2 @@",
            f"+# a rehearsal's stand-in for the change of {item}",
            f'+REHEARSED = "{item}"',
        ]
        state.provider.put(out / f"{item}.patch", "\n".join(lines) + "\n")
        outcomes[item] = Outcome(PASSED, outputs={"patch": f"{item}.patch"})
    return outcomes


def verify(context, out, items):
    if context.fault.get("verify") == "guard":
        said = "a guard file is not the reviewed one"
        raise Stop("guard_changed", "checking the guard list", said)
    outcomes = {}
    for index, item in enumerate(sorted(items)):
        if context.fault.get("verify") == "tests" and index == 0:
            said = "the patch's own test fails"
            outcomes[item] = Outcome(JUDGED, "tests_failed", "running its tests", said, "cannot_judge")
            continue
        said = {"wiring": "taken", "numbers": "match", "cause": "", "stand_in": True}
        state.write_json(out / f"{item}.json", said)
        outputs = {"verdict": f"{item}.json", "chain": _chain_directory(out / f"{item}-chain", item)}
        outcomes[item] = Outcome(PASSED, outputs=outputs, facts=said)
    return outcomes


def _chain_directory(directory, item):
    """A stand-in for what patch/chain.py leaves: the two files a card check reads of it, beside what an agent was told
    and the ledger of one request, which stay here."""
    written = directory / "write" / item
    written.mkdir(parents=True)
    state.write_json(directory / "summary.json", {"rows": [], "stand_in": True})
    state.provider.put(written / "plugin.patch", "a stand-in\n")
    state.provider.put(written / "agent.log", "a stand-in's transcript\n")
    state.provider.put(written / LEDGER, json.dumps({"requests": 1}) + "\n")
    return directory.name


def shown_by(stage, record, reason):
    """Whether a stage's record gives ``reason``: as why it stopped, for one of its candidates or in a decision. For
    ⑨ for every candidate it judged: the stand-ins give one of them nothing to gain without any fault, and the fault
    takes the gain of all."""
    if not record:
        return False
    if stage == "compare" and record.get("items"):
        return all(entry.get("reason") == reason for entry in record["items"].values())
    decided = record.get("facts", {}).get("candidates", {})
    entries = [record, *record.get("items", {}).values(), *(decided.values() if decided else ())]
    return any(entry.get("reason") == reason for entry in entries)


def idle_faults(context, order, until):
    """The faults that were asked for and do not show, of the stages the run was to reach."""
    last = order.index(until) if until in order else len(order) - 1
    idle = []
    for stage, fault in context.fault.items():
        if order.index(stage) <= last and not shown_by(stage, context.record(stage)[0], FAULTS[stage][fault]):
            idle.append(f"{stage}:{fault}")
    return idle


def review_answers(context, asked):
    """The stand-in for the reviewing agent: it allows everything, or refuses the first (review:refuse)."""
    answers = {}
    for index, (item, (digest, _)) in enumerate(sorted(asked.items())):
        refuse = context.fault.get("review") == "refuse" and index == 0
        said = {"patch_sha256": digest, "conclusion": "refused" if refuse else "isolated_run_ok"}
        answers[item] = json.dumps(said | {"why": "stand-in"}).encode()
    return answers


def fault_of(setup):
    """What a set-up says to break. One that cannot be read is an error, never "nothing"."""
    return json.loads((Path(setup) / "fault.json").read_text())

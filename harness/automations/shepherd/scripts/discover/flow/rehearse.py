"""A rehearsal of the whole flow without a GPU and without a model: the stages' own programs run for real where they can,
and what needs a model or a card is stood in for. discover/standins/flow.py holds the programs a rehearsed runner names.

A rehearsal's set-up directory holds runner.json, flow.json and fault.json. The first two are what a run is started on;
fault.json is read as the run goes and says what to break, so a run can be stopped by a fault and gone on with once it
is taken away. Two candidates are walked to the card: one that gains, and one that does not and is rolled back.
"""

import contextlib
import json
from pathlib import Path

from discover import job
from discover.demo import answers
from discover.flow import state
from discover.flow.interface import JUDGED, PASSED, Outcome, Stop

SCRIPTS = Path(__file__).resolve().parents[2]
STAND_INS = SCRIPTS / "discover/standins/flow.py"
# what the synthetic sample stands in for
WORKLOAD, CONCURRENCY = "glm52-fp8/mi355x/sglang/8k1k", 48
# STAGE:FAULT, at least one for each of the ten stages of the acceptance rules
FAULTS = {
    "preflight": ("image",),
    "sample": ("admission", "machine"),
    "baseline": ("noisy",),
    "discover": ("analysis",),
    "triage": ("unknown",),
    "patch": ("core",),
    "verify": ("guard", "tests"),
    "review": ("refuse",),
    "card": ("precision", "memory", "isolation"),
    "compare": ("noise",),
    "decide": ("restore",),
}
WALKED = 2


def set_up(directory, tree, faults):
    """Write the files of a rehearsal and return the path of its flow.json. A set-up that is there is kept as it is,
    but for the faults."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    state.write_json(directory / "fault.json", faults)
    config = directory / "flow.json"
    if config.exists():
        return config
    program = ["{python}", "-B", "-m", "discover.standins.flow", str(directory)]
    runner = {
        "rehearsal": True,
        "tree": str(Path(tree).resolve()),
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
    said |= {"concurrency": CONCURRENCY, "limits": {"machine_starts": 8, "card_hours": 100}}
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
    walked = sorted(context.record("discover")[0]["candidates"])[:WALKED]
    outcomes = {}
    for item in items:
        section = found[item]["section"]
        if context.fault.get("triage") == "unknown" and item == walked[0]:
            said = "its contract is not in the tree's list"
            outcomes[item] = Outcome(JUDGED, "unknown_contract", "triage", said, "cannot_judge")
        elif item in walked:
            state.write_json(out / f"{item}.json", {"class": "route", "why": "stand-in", "stand_in": True})
            outcomes[item] = Outcome(PASSED, outputs={"triage": f"{item}.json"})
        else:
            where = {"kernel": "kernel_target", "hold": "waits_for_person"}.get(section, "cannot_judge")
            outcomes[item] = Outcome(JUDGED, section, "triage", "", where)
    return outcomes


def patch(context, out, items):
    outcomes = {}
    for index, item in enumerate(sorted(items)):
        below = "aklr/core" if context.fault.get("patch") == "core" and index == 0 else "aklr/plugins"
        name = f"{below}/rehearsal_{item.replace('-', '_').lower()}.py"
        lines = [f"diff --git a/{name} b/{name}", "new file mode 100644", "--- /dev/null", f"+++ b/{name}"]
        lines += ["@@ -0,0 +1 @@", f"+# a rehearsal's stand-in for the change of {item}"]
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
        outcomes[item] = Outcome(PASSED, outputs={"verdict": f"{item}.json"}, facts=said)
    return outcomes


def review(context, out, items):
    outcomes = {}
    for index, item in enumerate(sorted(items)):
        if context.fault.get("review") == "refuse" and index == 0:
            said = "the reviewer did not allow it"
            outcomes[item] = Outcome(JUDGED, "not_allowed", "the review", said, "waits_for_person")
            continue
        held = context.items("patch")[item]["outputs"].get("patch", {})
        record = {"patch_sha256": held.get("sha256", ""), "reviewer": "stand-in"}
        record |= {"conclusion": "isolated_run_ok", "why": "stand-in", "stand_in": True}
        state.write_json(out / f"{item}.json", record)
        outcomes[item] = Outcome(PASSED, outputs={"record": f"{item}.json"})
    return outcomes


def fault_of(setup):
    try:
        return json.loads((Path(setup) / "fault.json").read_text())
    except (OSError, ValueError):
        return {}

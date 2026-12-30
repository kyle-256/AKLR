"""① All of a sample that needs no machine: the plan from the tree's recipe, the kept sample that already is what is
asked for, and the dependency preflight (discover.new_sample.prepare). The number of cards of a run is its sample's:
it is what the later stages ask a machine for, and a configuration that says another stops here. So does a run that
could only fail later for want of something of the runner's: the image the checks run in (flow/checkimage.py), the
programs behind the guard list, the agents' client or a model to ask, and, where only the machine sees the weights, a
licence record or a tree that the machine's look for them would refuse."""

import os
import re
import shutil
import struct
import sys
from pathlib import Path

from discover import endpoint, intake, new_sample, provider, registry, weights_first
from discover.flow import checkimage, state
from discover.flow.interface import Done, Stage, Stop
from discover.flow.stages.card import AROUND_S, SECONDS
from discover.flow.stages.patch import check_faults, hold_the_guard_list


def kept_cards(entry):
    """The number of cards a kept sample was taken with, as the plan kept beside it says."""
    path = Path(entry["sha256"]).parent / "plan.json"
    try:
        cards = state.read_json(path)["gpus"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        why = f"{entry['id']}: {path.name}: {type(error).__name__}: {error}"
        raise Stop("no_card_count", "reading the kept sample's number of cards", why) from error
    return cards


def hold_the_machine_to(runner, image):
    """Stops where the provider of machines can say that what it was set up with is not there for ``image``, or that its
    platform would cut a job on a machine short of the runner's limits: ③ and ⑧ ask for machines with those, and ⑧ would
    hear of it hours later. One that cannot say is not asked."""
    try:
        machines = provider.load(runner["provider"], runner.get("provider_settings", {}))
        limits = new_sample.LIMITS | SECONDS | runner.get("limits_s", {})
        faults = machines.machine_check(image, limits_s=limits) if hasattr(machines, "machine_check") else []
    except provider.MachineError as error:
        faults = [str(error)]
    if faults:
        raise Stop("machine_not_ready", "checking the machine's set-up", "; ".join(faults)[:3000])


def cards_of_the_run(config, cards):
    """``cards`` if it is a number of cards and the configuration says no other."""
    if type(cards) is not int or cards < 1:
        raise Stop("no_card_count", "reading the sample's number of cards", f"it says {cards!r}")
    if "gpus" in config and config["gpus"] != cards:
        why = f"the configuration says {config['gpus']}, the sample was taken with {cards}"
        raise Stop("cards_differ", "holding the configuration's number of cards to the sample's", why)
    return cards


def served_commit(entry):
    """The commit of AITER a kept sample was served on; None for a stand-in's, which records none."""
    return (entry.get("aiter_served") or {}).get("commit")


def agents_at_hand(environ):
    """Stops where no agent could be asked: whether the client and the variables are there, and nothing of them."""
    missing = [] if shutil.which("claude") else ["the agents' client, claude, is not on PATH"]
    url, key, _ = endpoint.credentials(environ)
    if not (environ.get("DISCOVER_MODEL_SOCKET") or (url and key)):
        names = "ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY (or MODEL_BASE_URL and MODEL_API_KEY)"
        missing.append(f"no model: set {names}, or DISCOVER_MODEL_SOCKET")
    if missing:
        raise Stop("no_agents", "looking for the agents' client and a model", "; ".join(missing))


def connected(runner):
    """Stops where ⑥ or ⑧ would have nothing to run on: said before any model or machine is asked for."""
    if faults := check_faults(runner):
        raise Stop("check_not_configured", 'reading the runner\'s "check"', "; ".join(faults))
    if not runner["programs"].get("card"):
        why = "the runner's configuration names no card program"
        raise Stop("not_connected", "reading the runner's programs", why)
    if (seconds := (SECONDS | runner["limits_s"])["card"]) <= AROUND_S:
        why = f"limits_s.card is {seconds} s, and {AROUND_S} s of it are not the card program's"
        raise Stop("card_time_too_short", "reading the runner's limits", why)


# what preflight_license.py takes a record of accepted_licenses to be made of
COMMIT, SHA256 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")
# a licence the rule admits by the model card alone, and the commit of a made-up snapshot
PROBE_LICENCE, PROBE_COMMIT = "apache-2.0", "0" * 40
LOOK_S = 300


def record_faults(repos, accepted):
    """What is wrong with the entries of ``accepted``, the runner's accepted_licenses, for the repositories ``repos`` of
    this run (the rows of the preflight's weights.repos). Entries of other repositories are not this run's."""
    faults = []
    for row in repos:
        repo, pinned = row["repo"], row.get("revision")
        named = [one for one in accepted if one == repo or isinstance(one, dict) and one.get("repo") == repo]
        records = [one for one in named if isinstance(one, dict)]
        if len(records) < len(named):
            faults.append(
                f'{repo}: its name alone accepts nothing, give {{"repo", "revision", "license_sha256"}}'
            )
        if len(records) > 1:
            faults.append(f"{repo}: {len(records)} records, keep one")
        for record in records[:1]:
            revision, terms = record.get("revision"), record.get("license_sha256", "")
            if not COMMIT.fullmatch(str(revision)):
                faults.append(f"{repo}: the record's revision is not a commit of 40 hex digits")
            elif COMMIT.fullmatch(str(pinned)) and revision != pinned:
                faults.append(f"{repo}: the record is of another revision than the run takes")
            # null is what a record says of a snapshot with no license file
            if terms is not None and not SHA256.fullmatch(str(terms)):
                faults.append(f"{repo}: the record's license_sha256 is neither null nor a sha256")
    return faults


def made_up_cache(hub, repos):
    """A weight cache at ``hub`` that holds a snapshot of each of ``repos``, a few bytes under a standard licence: the
    one the run pins, which is the directory's name (benchmarks/utils/files.py), else the one refs/main names."""
    header = b'{"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    for row in repos:
        held = hub / ("models--" + row["repo"].replace("/", "--"))
        name = str(row.get("revision") or PROBE_COMMIT)
        if "/" in name or name in (".", ".."):  # not a directory's name: the look is left to say so
            continue
        snapshot = held / "snapshots" / name
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / "README.md").write_text(f"---\nlicense: {PROBE_LICENCE}\n---\n")
        (snapshot / "config.json").write_text("{}")
        (snapshot / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
        if not row.get("revision"):
            (held / "refs").mkdir(exist_ok=True)
            (held / "refs/main").write_text(name)


def hold_the_licence_rule(runner, values):
    """Stops a new sample that its machine would refuse for want of something that can be said here. Only the machine
    sees the weights: a record the rule cannot take, and a tree whose look for the weights does not say what admits
    them (one older than the licence rule), are otherwise found there. The second is asked of the runner's own look,
    over a made-up cache."""
    repos = state.read_json(values["preflight"])["weights"]["repos"]
    if faults := record_faults(repos, (runner.get("preflight_request") or {}).get("accepted_licenses") or []):
        raise Stop("licence_record", "reading the accepted licences", "; ".join(faults))
    # a directory the request names cannot be made up here
    if not (cached := [row for row in repos if not row["repo"].startswith("/")]):
        return
    probe = Path(values["out"]) / "licence_probe"
    made_up_cache(probe / "hub", cached)
    asked = state.read_json(values["preflight_request"]) | {
        "hub": str(probe / "hub"),
        "accepted_licenses": [],
    }
    state.write_json(probe / "request.json", asked)
    (probe / "look.log").write_text("")
    words = values | {"python": sys.executable, "preflight_request": probe / "request.json"}
    _, became, more = new_sample.run_program(runner, "weights", words, probe / "look.log", LOOK_S)
    printed = (probe / "look.log").read_text(errors="replace")
    refused = [repo for repo in weights_first.unlicensed(printed, []) if not repo.startswith("/")]
    if became or refused:
        why = f"the look for the weights {became or 'does not say what admits ' + ', '.join(refused)}"
        said = (more or printed).strip()[-600:]
        raise Stop(
            "licence_look",
            "looking at the weights as the machine will",
            f"{why}: the machine would refuse the sampling. Its tree may be older than the licence rule. {said}",
        )


def held_image(context, entry):
    """What holding the check's image to a kept sample says of it; nothing in a rehearsal, whose image is a stand-in."""
    if context.rehearsal:
        return {}
    return checkimage.hold(context.runner["check"], entry["image"], served_commit(entry))


class Preflight(Stage):
    name, label = "preflight", "①"

    def run(self, context, out):
        if not context.rehearsal:
            connected(context.runner)
            # ⑥ asks the guard list again before it starts anything: this only says it early
            hold_the_guard_list(context.runner["check"])
            agents_at_hand(os.environ)
        config = context.config
        try:
            if config["sample"] != "new":
                found, why = intake.choose(
                    registry.samples_of(context.samples),
                    config["workload"],
                    config["concurrency"],
                    config["sample"],
                )
                if why:
                    raise Stop("no_such_sample", "looking for the sample", why)
                cards = cards_of_the_run(config, kept_cards(found))
                if not context.rehearsal:
                    hold_the_machine_to(context.runner, found["image"])
                state.write_json(out / "chosen.json", {"sample": found["id"]})
                facts = {"reused": True, "sample": found["id"], "gpus": cards}
                facts |= held_image(context, found)
                return Done({"chosen": "chosen.json"}, facts)
            prepared = new_sample.prepare(context.target(), context.runner_file, out, context.samples)
        except new_sample.Stop as stop:
            raise Stop(stop.stage.removeprefix("new sample: "), "preflight", stop.why) from stop
        except registry.Refused as error:
            raise Stop("samples_unreadable", "looking for the sample", str(error)) from error
        plan = prepared["plan"]
        if not context.rehearsal:
            hold_the_machine_to(context.runner, plan["image"])
        if prepared["found"]:
            entry = prepared["found"][0]
            facts = {
                "reused": True,
                "sample": entry["id"],
                "gpus": cards_of_the_run(config, kept_cards(entry)),
            }
            facts |= held_image(context, entry)
        else:
            limits = plan["limits_s"]
            facts = {
                "reused": False,
                "weights": prepared["weights"],
                "gpus": cards_of_the_run(config, plan["gpus"]),
                "machine_seconds": limits["capture"],
            }
            if not context.rehearsal:
                if prepared["look"]:
                    hold_the_licence_rule(context.runner, prepared["values"])
                # the sample is not there yet: a recipe that asks for the tree's AITER says which, the image's
                # own does not
                stacked = plan["aiter_stack"] == "stack"
                commit = registry.stack_commit(context.runner["tree"]) if stacked else None
                facts |= checkimage.hold(context.runner["check"], plan["image"], commit)
        return Done({"plan": "new/plan.json"}, facts)

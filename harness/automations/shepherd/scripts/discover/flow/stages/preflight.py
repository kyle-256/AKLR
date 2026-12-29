"""① All of a sample that needs no machine: the plan from the tree's recipe, the kept sample that already is what is
asked for, and the dependency preflight (discover.new_sample.prepare). The number of cards of a run is its sample's:
it is what the later stages ask a machine for, and a configuration that says another stops here. So does a run that
could only fail later for want of something of the runner's: the image the checks run in (flow/checkimage.py), the
programs behind the guard list, the agents' client or a model to ask."""

import os
import shutil
from pathlib import Path

from discover import endpoint, intake, new_sample, provider, registry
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
    """Stops where the provider of machines can say that what it was set up with is not there for ``image``. One that
    cannot say is not asked."""
    try:
        machines = provider.load(runner["provider"], runner.get("provider_settings", {}))
        faults = machines.machine_check(image) if hasattr(machines, "machine_check") else []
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
                # the sample is not there yet: a recipe that asks for the tree's AITER says which, the image's
                # own does not
                stacked = plan["aiter_stack"] == "stack"
                commit = registry.stack_commit(context.runner["tree"]) if stacked else None
                facts |= checkimage.hold(context.runner["check"], plan["image"], commit)
        return Done({"plan": "new/plan.json"}, facts)

"""① All of a sample that needs no machine: the plan from the tree's recipe, the kept sample that already is what is
asked for, and the dependency preflight (discover.new_sample.prepare). The number of cards of a run is its sample's:
it is what the later stages ask a machine for, and a configuration that says another stops here."""

from pathlib import Path

from discover import intake, new_sample, provider, registry
from discover.flow import state
from discover.flow.interface import Done, Stage, Stop
from discover.flow.stages.card import AROUND_S, SECONDS
from discover.flow.stages.patch import check_faults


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


class Preflight(Stage):
    name, label = "preflight", "①"

    def run(self, context, out):
        if not context.rehearsal:
            connected(context.runner)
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
                return Done({"chosen": "chosen.json"}, {"reused": True, "sample": found["id"], "gpus": cards})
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
        else:
            limits = plan["limits_s"]
            facts = {
                "reused": False,
                "weights": prepared["weights"],
                "gpus": cards_of_the_run(config, plan["gpus"]),
                "machine_seconds": limits["capture"],
            }
        return Done({"plan": "new/plan.json"}, facts)

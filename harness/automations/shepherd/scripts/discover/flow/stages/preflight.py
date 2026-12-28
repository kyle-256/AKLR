"""① All of a sample that needs no machine: the plan from the tree's recipe, the kept sample that already is what is
asked for, and the dependency preflight (discover.new_sample.prepare)."""

from discover import intake, new_sample, registry
from discover.flow import state
from discover.flow.interface import Done, Stage, Stop


class Preflight(Stage):
    name, label = "preflight", "①"

    def run(self, context, out):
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
                state.write_json(out / "chosen.json", {"sample": found["id"]})
                return Done({"chosen": "chosen.json"}, {"reused": True, "sample": found["id"]})
            prepared = new_sample.prepare(context.target(), context.runner_file, out, context.samples)
        except new_sample.Stop as stop:
            raise Stop(stop.stage.removeprefix("new sample: "), "preflight", stop.why) from stop
        except registry.Refused as error:
            raise Stop("samples_unreadable", "looking for the sample", str(error)) from error
        plan = prepared["plan"]
        if prepared["found"]:
            facts = {"reused": True, "sample": prepared["found"][0]["id"]}
        else:
            limits = plan["limits_s"]
            facts = {
                "reused": False,
                "weights": prepared["weights"],
                "gpus": plan["gpus"],
                "machine_seconds": limits["start"] + limits["capture"],
            }
        return Done({"plan": "new/plan.json"}, facts)

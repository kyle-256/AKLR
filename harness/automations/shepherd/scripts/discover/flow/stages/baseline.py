"""② The sampled version's own measurements, which a change is later compared against: the two that were taken without
the profiler on the machine that sampled. Both whole, at every point of the goal, and their spread small enough to
tell a gain from noise. ② is also the first stage that has the sample whatever it was, so here the image the checks run
in is held to what the sample was served on: before anything is asked, not where ⑥ would come upon it."""

import json
import sys
from pathlib import Path

from discover import repository
from discover.capture import REPEATS
from discover.flow import state
from discover.flow.interface import Done, Stage, Stop
from discover.flow.stages.preflight import held_image

# ② only reads what ③ measured: asking ② again reads the same numbers
AGAIN = "this stage reads what the sample holds; to sample again, at the cost of a machine: --resume --redo sample"


class Baseline(Stage):
    name, label, needs = "baseline", "②", ("sample",)

    def run(self, context, out):
        sys.path.insert(0, str(repository.root() / "benchmarks"))
        from workload.measure import compare

        entry = state.read_json(context.output("sample", "entry"))
        held = held_image(context, entry)
        kept = Path(entry["sha256"]).parent / "baseline_results.json"
        if not kept.is_file() or kept.is_symlink():
            said = f"the kept sample holds no measurements to compare against. {AGAIN}"
            raise Stop("no_baseline", "reading the kept sample", said)
        data = kept.read_bytes()
        goal = context.config["goal"]
        try:
            whole = [
                r
                for r in json.loads(data)["repetitions"]
                if not r["error"] and not any(point["error"] for point in r["points"])
            ]
            measured = compare(whole)
            noise = {str(c): measured[str(c)][goal["metric"]]["noise"] for c in goal["points"]}
        except (ValueError, KeyError, TypeError) as error:
            said = f"{type(error).__name__}: {error}"
            raise Stop("baseline_incomplete", "reading the measurements", f"{said}. {AGAIN}") from error
        # the sample is measured REPEATS times; a goal that asks for more asks it of the comparison on the card
        needed = min(goal["repeats"], REPEATS)
        if len(whole) < needed or any(value is None for value in noise.values()):
            said = f"{len(whole)} whole repetitions, {needed} are needed"
            raise Stop("baseline_incomplete", "counting the repetitions", f"{said}. {AGAIN}")
        if loud := {point: value for point, value in noise.items() if value > goal["max_noise"]}:
            said = f"the two differ by {loud} of their mean, above {goal['max_noise']}"
            raise Stop("noisy_baseline", "comparing the repetitions", f"{said}. {AGAIN}")
        state.provider.put(out / "results.json", data)
        state.write_json(out / "baseline.json", measured)
        return Done({"results": "results.json", "baseline": "baseline.json"}, {"noise": noise} | held)

"""⑥ For each candidate that goes on: the plugin change and its tests, or the measurement plan of a point. A change may
touch aklr/plugins/ and tests/ alone; this is held here whoever wrote it.

Outputs of a candidate that passed: "patch" (plugin.patch) for a route, "measured" (a directory) for a measurement.
"""

import importlib.util
from pathlib import Path

from discover.flow import rehearse
from discover.flow.interface import JUDGED, PASSED, ItemStage, Outcome, Stop

CARD_PLAN = Path(__file__).resolve().parents[2] / "card/plan.py"


def scope_faults(tree, patch):
    """Why ``patch`` may not go on: card/plan.py's own rule for what gets a card."""
    spec = importlib.util.spec_from_file_location("card_plan", CARD_PLAN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.patch_faults(Path(tree), Path(patch))


class Patch(ItemStage):
    name, label, needs = "patch", "⑥", ("discover",)

    def run(self, context, out, items):
        if not context.rehearsal:
            raise Stop("not_connected", "patch", "this stage is not connected for real runs yet")
        outcomes = rehearse.patch(context, out, items)
        for item, outcome in outcomes.items():
            if outcome.status == PASSED and "patch" in outcome.outputs:
                if faults := scope_faults(context.runner["tree"], out / outcome.outputs["patch"]):
                    outcomes[item] = Outcome(
                        JUDGED,
                        "out_of_scope",
                        "holding the patch to what it may change",
                        "; ".join(faults),
                        destination="cannot_judge",
                    )
        return outcomes

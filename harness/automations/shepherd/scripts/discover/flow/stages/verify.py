"""⑦ The change checked without a card, confined (patch/verify.py), behind the guard list and with the sandbox's own
boundary check on record. A candidate the check could not decide goes on only where the reason is the environment's,
and then only with a record of the review stage.

Outputs of a candidate that passed: "verdict" (verify.json). Facts: {"wiring": "taken" or "undecided", "numbers": str,
"cause": "" or the check's own code of why it could not decide}.
"""

from discover.flow import rehearse
from discover.flow.interface import ItemStage, Stop


class Verify(ItemStage):
    name, label, needs = "verify", "⑦", ("discover",)

    def run(self, context, out, items):
        if context.rehearsal:
            return rehearse.verify(context, out, items)
        raise Stop("not_connected", "verify", "this stage is not connected for real runs yet")

"""⑦+ An independent agent reads the diff alone, confined, and answers one question: may this be run on the isolated
machine. It changes no verdict, and whatever it does not clearly allow is refused.

Outputs of a candidate that passed: "record" (review.json: {"patch_sha256", "reviewer", "conclusion":
"isolated_run_ok", "why"}).
"""

from discover.flow import rehearse
from discover.flow.interface import ItemStage, Stop

ALLOWED = "isolated_run_ok"


class Review(ItemStage):
    name, label, needs = "review", "⑦+", ()

    def run(self, context, out, items):
        if context.rehearsal:
            return rehearse.review(context, out, items)
        raise Stop("not_connected", "review", "the independent reviewer is not written yet")

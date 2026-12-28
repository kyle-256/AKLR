"""⑤ Each candidate to one of: a route to write, only a measurement lacking, a kernel to write, an AITER interface to
open, a precedent for a person, or cannot be told. The first two go on; the others are judged here, with where they go.

Outputs of a candidate that goes on: "triage" (triage.json: {"class": "route" or "measure", "why": str}).
"""

from discover.flow import rehearse
from discover.flow.interface import ItemStage, Stop


class Triage(ItemStage):
    name, label, needs = "triage", "⑤", ("discover",)

    def run(self, context, out, items):
        if context.rehearsal:
            return rehearse.triage(context, out, items)
        raise Stop("not_connected", "triage", "this stage is not connected for real runs yet")

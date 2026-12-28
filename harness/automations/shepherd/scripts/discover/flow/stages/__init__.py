"""The stages, in the order they run. The numbers are those of the acceptance rules: the sample is taken before the
baseline is judged, as both its measurements come from the machine that samples."""

from discover.flow.stages.analyse import Analyse
from discover.flow.stages.baseline import Baseline
from discover.flow.stages.card import Card
from discover.flow.stages.compare import Compare
from discover.flow.stages.decide import Decide
from discover.flow.stages.patch import Patch
from discover.flow.stages.preflight import Preflight
from discover.flow.stages.review import Review
from discover.flow.stages.sample import Sample
from discover.flow.stages.triage import Triage
from discover.flow.stages.verify import Verify


def stages():
    return [
        Preflight(),
        Sample(),
        Baseline(),
        Analyse(),
        Triage(),
        Patch(),
        Verify(),
        Review(),
        Card(),
        Compare(),
        Decide(),
    ]

"""What a stage of the flow is, for whoever writes one.

A stage is one module below stages/ with one class. The engine runs the stages in order, writes their records and
decides what a resumed run does again; a stage only does its work in the directory it is given and says how it ended.

A stage that concerns the whole run (``Stage``) returns ``Done`` or raises ``Stop``, which ends the run. A stage that
works candidate by candidate (``ItemStage``) returns one ``Outcome`` a candidate, and only the candidates that passed
go on to the next one. A candidate's outcome is one of:

  passed  it goes on
  judged  the stage came to a judgement against it: final, and ``destination`` says where it goes
  failed  the stage could not come to a judgement (a crash, a time limit, a machine): a resumed run does it again
"""

from dataclasses import dataclass, field

PASSED, JUDGED, FAILED = "passed", "judged", "failed"
# where a judged candidate goes; "kept" is the last stage's word for one that passed everything
DESTINATIONS = (
    "kept",
    "rolled_back",
    "cannot_judge",
    "waits_for_person",
    "kernel_target",  # no kernel does it: one has to be written
    "to_measure",  # a kernel does it and is not measured at this point, or never compared on two cores
    "not_tried",  # over the run's limit of candidates
)


class Stop(Exception):
    """The whole run stops here. ``reason`` is a short code, ``step`` what was being done, ``error`` what was said,
    in the words it was said in."""

    def __init__(self, reason, step, error=""):
        super().__init__(f"{step}: {reason}" + (f": {error}" if error else ""))
        self.reason, self.step, self.error = reason, step, error


@dataclass
class Done:
    """How a stage of the whole run ended. ``outputs``: {name: path below the attempt's directory}; the engine holds
    them to their digests from then on. ``items``: the candidates, from the stage that finds them. ``unconfirmed``:
    ``(reason, what)`` where the stage did its work and something it has to be sure of is not: it is recorded as
    failed, its outputs stand as what they are, and the run ends as one that leaves something to be confirmed."""

    outputs: dict = field(default_factory=dict)
    facts: dict = field(default_factory=dict)
    items: list | None = None
    unconfirmed: tuple | None = None


@dataclass
class Outcome:
    status: str
    reason: str = ""
    step: str = ""
    error: str = ""
    destination: str = ""
    outputs: dict = field(default_factory=dict)
    facts: dict = field(default_factory=dict)


class Stage:
    name = ""  # also the directory of its records
    label = ""  # its number in the acceptance rules
    needs = ()  # the stages of the whole run whose outputs it reads: a change of them runs it again
    format = 1  # raised when a later stage could no longer read what an earlier run of this one left
    per_item = False
    # doing it again asks no model and no machine and gives the same from the same: a run does it again where the
    # programs it was made with are no longer the ones there are
    free = False

    def run(self, context, out):
        raise NotImplementedError


class ItemStage(Stage):
    per_item = True

    def hold(self, context, items):
        """``{item: Outcome}`` for those of ``items``, all that reach this stage, that it does not take up at all. It
        is asked at every start, so that nothing held back once stays held back by its record."""
        return {}

    def stale(self, context, item, entry):
        """Why what an earlier attempt left of ``item``, its record ``entry``, no longer holds; "" where it does. It is
        asked only of what would be kept."""
        return ""

    def run(self, context, out, items):
        """``{item: Outcome}`` for every one of ``items``."""
        raise NotImplementedError

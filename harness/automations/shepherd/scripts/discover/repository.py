"""Where the repository the programs are part of lies. The card machine and a sandbox may hold a copy of scripts/ alone,
which is part of none, so no module asks while it is being imported."""

from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
LAYOUT = ("harness", "automations", "shepherd", "scripts")


class NoRepository(Exception):
    pass


def found():
    """The repository's top directory, or None where the programs are a copy of scripts/ alone."""
    return SCRIPTS.parents[3] if SCRIPTS.parts[-len(LAYOUT) :] == LAYOUT else None


def root():
    """The repository's top directory, or NoRepository saying what was looked at."""
    if top := found():
        return top
    raise NoRepository(f"{SCRIPTS} is not the {'/'.join(LAYOUT)} of a repository, and one is needed here")


def op_census():
    """harness/scripts/op_census, which the packer reads traces with."""
    return root() / "harness/scripts/op_census"

"""The card machine and a sandbox may hold a copy of scripts/ alone, a few directories from the root, with no repository
above it. What imports here has to import there."""

import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
# one module in an interpreter of its own, as a script of its directory would import it: two directories have modules of
# the same name
LOAD = (
    "import importlib, sys; from pathlib import Path; scripts, name = Path(sys.argv[1]), sys.argv[2]; "
    "sys.path[:0] = [str(scripts.joinpath(*name.split('.')[:-1])), str(scripts)]; sys.argv = [name]; "
    "importlib.import_module(name)"
)
# what a machine or a sandbox loads and needs no package of its own: these have to import, whatever else does not
NEEDED = (
    "discover.sandbox",
    "discover.netns",
    "discover.flow.state",
    "discover.flow.stages.card",
    "discover.flow.stages.compare",
    "discover.evidence.pack",
    "discover.evidence.capture",
    "discover.evidence.check",
    "discover.evidence.trace_count",
    "discover.card.plan",
    "discover.card.judge",
)


def modules():
    return sorted(
        ".".join(path.relative_to(SCRIPTS).with_suffix("").parts)
        for path in (SCRIPTS / "discover").rglob("*.py")
        if "tests" not in path.parts and not path.name.startswith("test_") and path.name != "__init__.py"
    )


def python(*argv):
    return subprocess.run(
        [sys.executable, "-B", *argv], cwd="/", capture_output=True, text=True, timeout=300, check=False
    )


def stopped_by(scripts, name):
    """None where the module imports, else the last line of what stopped it."""
    done = python("-c", LOAD, str(scripts), name)
    return None if done.returncode == 0 else (done.stderr.strip().splitlines() or [str(done.returncode)])[-1]


@pytest.fixture(scope="module")
def copy():
    # directly below /tmp: under pytest's own directories a path is deep enough that parents[6] of it is still there
    place = Path(tempfile.mkdtemp(dir="/tmp", prefix="sc"))
    try:
        shutil.copytree(
            SCRIPTS, place, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "tests")
        )
        yield place
    finally:
        shutil.rmtree(place, ignore_errors=True)


def test_every_module_imports_from_a_copy_of_the_scripts_alone(copy):
    names = modules()
    assert set(NEEDED) <= set(names)
    with ThreadPoolExecutor(4) as pool:
        there = dict(zip(names, pool.map(lambda name: stopped_by(copy, name), names)))
    failed = {name: why for name, why in there.items() if why}
    assert not {name: failed[name] for name in NEEDED if name in failed}
    # what does not import in the repository either is a script that reads its arguments as it is loaded, or lacks a
    # package of this machine: the copy has nothing to do with it
    assert not {name: why for name, why in failed.items() if stopped_by(SCRIPTS, name) is None}


def test_what_needs_the_repository_says_that_there_is_none(copy):
    asked = "import sys; sys.path.insert(0, sys.argv[1]); from discover.flow import state; state.programs_digest()"
    done = python("-c", asked, str(copy))
    assert done.returncode and "NoRepository" in done.stderr and "of a repository" in done.stderr

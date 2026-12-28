"""discover/trusted_tree.py for the packer's programs. They run apart (job.pack_sample): they may read that one file and
may not list the directories above it, so an import by its package's name finds nothing there. It is loaded by its path,
under that name, so that a process holds one of it however it came."""

import importlib.util
import sys
from pathlib import Path

NAME = "discover.trusted_tree"
FILE = Path(__file__).resolve().parents[1] / "trusted_tree.py"


def trusted_tree():
    if NAME not in sys.modules:
        spec = importlib.util.spec_from_file_location(NAME, FILE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[NAME] = module
    return sys.modules[NAME]

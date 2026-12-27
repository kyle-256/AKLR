"""The modules of the evidence check, under names of their own.

They import their neighbours by plain name (``import check``, ``import capture``), and other programs have modules of
those names too (campaign/check, discover/capture.py). In one process whichever came first would be taken for the other.
Here the file <name>.py of the evidence folder is loaded as ``aklr_evidence_<name>``, an import of a neighbour inside it
goes to that name as well, and what such a file puts on sys.path is taken off again. So the plain names stay whose they
were.

    load("check", "capture")    those modules of the evidence folder
"""

import builtins
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parent / "evidence"
PREFIX = "aklr_evidence_"


def imported(name, globals=None, locals=None, fromlist=(), level=0):
    """``import`` as the evidence modules do it: a neighbour is found under its own name."""
    if level == 0 and (FOLDER / f"{name}.py").is_file():
        return importlib.import_module(PREFIX + name)
    return builtins.__import__(name, globals, locals, fromlist, level)


class Loader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        # what every import statement in the file, at its top or in a function, goes through
        module.__dict__["__builtins__"] = vars(builtins) | {"__import__": imported}
        before = list(sys.path)
        try:
            super().exec_module(module)
        finally:
            sys.path[:] = before  # some put their own folder on it, from which others would then import


class Finder(importlib.abc.MetaPathFinder):
    """By its name alone, so that what a forked reader pickles of these modules is found again."""

    def find_spec(self, name, path=None, target=None):
        file = FOLDER / f"{name.removeprefix(PREFIX)}.py"
        if not (name.startswith(PREFIX) and file.is_file()):
            return None
        return importlib.util.spec_from_file_location(name, file, loader=Loader(name, str(file)))


sys.meta_path.append(Finder())


def load(*names):
    return [importlib.import_module(PREFIX + name) for name in names]

"""Which AKLR tree a program of ours may import on this host.

Importing a tree runs it. A tree a generated patch was applied to is run only in the sandbox of patch/verify.py and on
the machine that is to try it, so every program of ours that puts a tree on its own ``sys.path`` asks ``base_tree``
first and does not import it where this raises.
"""

import os
import subprocess
from pathlib import Path

# left in the root of every checkout a candidate change was applied to; nothing below such a directory is imported
CANDIDATE_MARK = ".aklr-candidate"
# the commit of the tree a run was started on (declare)
DECLARED = "DISCOVER_BASE_COMMIT"


class NotBase(SystemExit):
    pass


def _git(root, *argv):
    command = ["git", "--no-optional-locks", "-c", f"safe.directory={root}", "-c", "core.fsmonitor=false"]
    command += ["-c", "core.hooksPath=/dev/null", "-C", str(root), *argv]
    done = subprocess.run(command, capture_output=True, text=True, timeout=300)
    if done.returncode:
        raise NotBase(f"{root} is no checkout that can be read: {done.stderr.strip()[:200]}")
    return done.stdout


def not_candidate(tree):
    """``tree`` with every link resolved, where no candidate change was applied to it or to what holds it. This alone
    is what a program asks that is handed a copy made from a tree ``base_tree`` already accepted (as_served, overlay)."""
    root = Path(os.path.realpath(tree))
    for directory in (root, *root.parents):
        if os.path.lexists(directory / CANDIDATE_MARK):
            raise NotBase(f"{root} holds a candidate change: it is never imported on this host")
    return str(root)


def declare(tree, commit=None):
    """The commit that trees of this run are to be at, for ``base_tree``. Only the main() of a program that was started
    on ``tree`` calls this, on that tree, before anything of the run can have changed it: ``commit`` where a
    configuration pins one, else what a caller declared already, else the tree's HEAD."""
    if commit:
        os.environ[DECLARED] = commit
    elif not os.environ.get(DECLARED):
        os.environ[DECLARED] = _git(not_candidate(tree), "rev-parse", "HEAD").strip()


def base_tree(tree):
    """``tree`` with every link resolved, where it may be imported: not a candidate's checkout, nothing under aklr/
    changed or added beside its commit, and at the declared commit. Where none is declared it may not."""
    root = Path(not_candidate(tree))
    if changed := _git(root, "status", "--porcelain", "--untracked-files=all", "--", "aklr").strip():
        raise NotBase(f"{root}/aklr differs from its commit, so it is not imported: {changed[:200]}")
    if not (declared := os.environ.get(DECLARED)):
        raise NotBase(f"no commit is declared for {root}, so it is not imported")
    if (head := _git(root, "rev-parse", "HEAD").strip()) != declared:
        raise NotBase(f"{root} is at {head[:12]} and the run was started on {declared[:12]}")
    return str(root)

"""Shared by the shepherd tests."""

import os

import pytest

# the variable a program declares its base commit in (discover/trusted_tree.py, DECLARED)
DECLARED = "DISCOVER_BASE_COMMIT"


@pytest.fixture(autouse=True)
def declared_commit_ends_with_its_test():
    """A program declares the commit of the tree it was started on in its own environment. Tests call main() in this
    process, so what one of them declared would be held against the tree of the next."""
    before = os.environ.get(DECLARED)
    yield
    if before is None:
        os.environ.pop(DECLARED, None)
    else:
        os.environ[DECLARED] = before

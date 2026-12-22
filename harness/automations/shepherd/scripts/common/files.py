"""Writing files that a snapshot may copy at any time."""

import os


def replace_file(path, text):
    """Write the file in one step, so that no one ever reads half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text(text)
    os.replace(unfinished, path)

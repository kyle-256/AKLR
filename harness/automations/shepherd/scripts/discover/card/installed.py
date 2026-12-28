"""The AITER this interpreter would import, and the commit it was installed from: one line of JSON.

    python3 installed.py

Run it in the environment the server gets. A source checkout answers with its HEAD, an installed package with the
commit of its direct_url.json or else the one in its version. ``commit`` is null where none of these says.
"""

import importlib.metadata
import importlib.util
import json
import re
import subprocess
from pathlib import Path


def installed():
    spec = importlib.util.find_spec("aiter")
    if spec is None or not spec.origin:
        return {"path": None, "commit": None, "from": "no aiter is importable"}
    home = Path(spec.origin).resolve().parent
    if (home.parent / ".git").exists():
        words = ["git", "-c", f"safe.directory={home.parent}", "-C", str(home.parent), "rev-parse", "HEAD"]
        done = subprocess.run(words, capture_output=True, text=True, timeout=60)
        return {"path": str(home), "commit": done.stdout.strip() or None, "from": "checkout"}
    for distribution in importlib.metadata.distributions():
        if (distribution.metadata["Name"] or "").lower().replace("_", "-") not in ("aiter", "amd-aiter"):
            continue
        if Path(distribution.locate_file("aiter")).resolve() != home:
            continue
        try:
            commit = json.loads(distribution.read_text("direct_url.json"))["vcs_info"]["commit_id"]
            return {"path": str(home), "commit": commit, "from": "direct_url"}
        except (TypeError, KeyError, ValueError):
            found = re.search(r"\+g([0-9a-f]{7,40})", distribution.version or "")
            return {"path": str(home), "commit": found and found[1], "from": "version"}
    return {"path": str(home), "commit": None, "from": "no installed package is of this aiter"}


if __name__ == "__main__":
    print(json.dumps(installed()))

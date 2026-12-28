"""⑤ asks supplement/candidates.py what the diagnosed questions lack. That program imports the runner's tree, so it
runs apart from the host: here a tree that writes a file when it is imported is listed, and no file appears."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover.flow.stages import triage  # noqa: E402

# what candidates.py asks of a tree where no question is handed to it
TREE = {
    "aklr/core/__init__.py": "",
    "aklr/core/contract/__init__.py": "",
    "aklr/core/contract/registry.py": """\
class ContractRegistry:
    @classmethod
    def default(cls):
        return cls()

    def contracts(self):
        return []
""",
    "aklr/core/platform/__init__.py": "",
    "aklr/core/platform/env.py": "DEFAULT_MIN_SPEEDUP = 1.0\n",
}
# says that it was imported, and tries to leave a file where a program apart may not write
IMPORTED = """\
from pathlib import Path

try:
    Path({marker!r}).write_text("written by the tree")
except OSError:
    pass
"""


def test_the_tree_is_not_imported_on_the_host_to_list_what_questions_lack(tmp_path):
    tree, job, marker = tmp_path / "tree", tmp_path / "job", tmp_path / "written"
    for name, text in (TREE | {"aklr/__init__.py": IMPORTED.format(marker=str(marker))}).items():
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(text)
    git = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    for words in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "tree"]):
        subprocess.run([*git, *words], check=True)
    commit = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout
    for name, said in (
        ("pack/decode/evidence/index.json", {}),
        ("run/decode/reviewed.json", {"questions": []}),
    ):
        (job / name).parent.mkdir(parents=True, exist_ok=True)
        (job / name).write_text(json.dumps(said))

    context = SimpleNamespace(runner={"tree": str(tree)}, fixed={"tree": commit.strip()})
    out = tmp_path / "out"
    out.mkdir()
    assert triage.lacked(context, out, job) == {}
    assert json.loads((out / "supplement/measure.json").read_text())["measure"] == []
    assert not marker.exists()

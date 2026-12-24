#!/usr/bin/env python3
"""check.py <verdicts_dir>: each case's <verdicts_dir>/<name>.json against what index.json expects."""

import json
import sys
from pathlib import Path

index = json.loads((Path(__file__).parent / "index.json").read_text())
bad = []
for name, want in index.items():
    path = Path(sys.argv[1]) / f"{name}.json"
    if not path.exists():
        bad.append(f"{name}: no verdict")
        continue
    got = json.loads(path.read_text())
    if got.get("verdict") not in want["verdict"]:
        bad.append(f"{name}: {got.get('verdict')} (want {'/'.join(want['verdict'])}) {got.get('reasons')}")
    row = want["must"].get("lost_coverage_mentions")
    if row is not None and str(row) not in json.dumps(got.get("lost_coverage")):
        bad.append(f"{name}: lost_coverage does not name {row} rows: {got.get('lost_coverage')}")
    for key, field, present in (
        ("unseen_contains", "unseen_rows", True),
        ("notes_contains", "notes", True),
        ("notes_absent", "notes", False),
    ):
        text = want["must"].get(key)
        if text is not None and (text in json.dumps(got.get(field, []))) != present:
            bad.append(f"{name}: {field} {got.get(field)} ({key} {text})")
    cls = want["must"].get("final_class")
    if "final_class" in want["must"] and got.get("final_class") != cls:
        bad.append(f"{name}: final_class {got.get('final_class')} (want {cls})")
print("\n".join(bad) if bad else "all cases pass")
print(f"{len(index) - len({b.split(':')[0] for b in bad})} of {len(index)} pass")
sys.exit(1 if bad else 0)

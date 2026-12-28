"""What the agents of a run read, from their transcripts, for whoever checks that none saw what it should not have.

    python3 reads.py --logs DIR ... --out reads.json

Each agent is confined to its stage (discover/sandbox.py): this lists what its tool calls named, and keeps apart the
paths that lie neither in a stage nor in a system directory. The confinement is what keeps an agent out; this is the
record of what it asked for.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from discover import agents, sandbox

# what a sandbox is made of, besides its stage
SYSTEM = (*sandbox.SYSTEM, "/dev", "/proc")


def named_by(tool, given):
    """The absolute paths one tool call names."""
    if tool == "Bash":
        command = str(given.get("command", ""))
        return [p for p in agents.PATH.findall(agents.JOINED.sub("", command)) if p != "/"]
    return [str(v) for k, v in given.items() if k in ("file_path", "path") and str(v).startswith("/")]


def of_a_stage(path):
    return any(part.startswith(sandbox.Stage.PREFIX) for part in Path(path).parts)


def reads_of(transcript):
    read, commands, outside, tools = set(), [], set(), {}
    for event in agents.events(transcript):
        if event.get("type") != "assistant":
            continue
        for part in (event.get("message") or {}).get("content") or []:
            if not (isinstance(part, dict) and part.get("type") == "tool_use"):
                continue
            tool, given = part.get("name", ""), part.get("input") or {}
            tools[tool] = tools.get(tool, 0) + 1
            if tool == "Bash":
                commands.append(str(given.get("command", "")))
            for path in named_by(tool, given):
                if of_a_stage(path):
                    read.add(path)
                elif not any(path == a or path.startswith(a + "/") for a in SYSTEM):
                    outside.add(path)
    return {
        "tools": tools,
        "in_the_stage": sorted(read),
        "outside_the_stage_and_system": sorted(outside),
        "commands": commands,
    }


def collect(directories):
    """{transcript: what it read} of every agent below ``directories``."""
    out = {}
    for directory in directories:
        for transcript in sorted(Path(directory).rglob("*.jsonl")):
            if transcript.parent.name == "logs" or "logs" in transcript.relative_to(directory).parts:
                out[str(transcript)] = reads_of(transcript)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--logs", nargs="+", required=True, help="outputs of run.py, write.py, calls.py")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    found = collect(args.logs)
    Path(args.out).write_text(json.dumps(found, indent=1) + "\n")
    asked = {
        t: r["outside_the_stage_and_system"] for t, r in found.items() if r["outside_the_stage_and_system"]
    }
    print(f"{len(found)} agents; {len(asked)} named a path outside their stage and the system directories")
    for transcript, paths in asked.items():
        print(transcript, *paths[:8])
    return 0


if __name__ == "__main__":
    sys.exit(main())

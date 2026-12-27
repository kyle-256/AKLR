"""What AKLR itself says of its dispatches in the two servers of one sample. Off unless capture.py is asked for it: then
both servers run with AKLR_TRACE=op, a line in their logs for each distinct call, and the profiled one alone with
AKLR_EXPORT, which keeps each distinct call's point and scalars (aklr/core/contract/export.py).

A route may take another path while exporting. So nothing is turned on where a plugin's code reads AKLR_EXPORT, and the
two servers' lines are held to one another afterwards: the export says what the service does only where they agree."""

import ast
import re
from pathlib import Path

FLAG = "AKLR_EXPORT"
MARKER = "[aklr op]"
# a line two processes wrote into one another's holds more than one marker, or none of this form
LINE = re.compile(
    r"\[aklr op\] pid=\d+ contract=(\S+) scenario=(\S+) point=\S+ result=(served|fallback) kernel=\S+ "
    r"reason=(-|[a-z0-9_]+)"
)
# where the profiled server's processes write their calls, under the profile's output
RECORDS = "call_records"
# a line for each distinct call of a process: a run of many lengths writes some thousands, a few hundred bytes each
RECORDS_LIMIT = 32 * 1024 * 1024


def unfit(tree, framework) -> str | None:
    """Why ``tree``'s servers cannot be run with the switches, or None. Its own benchmarks/workload starts them."""
    cli = Path(tree, "benchmarks/workload/__main__.py")
    said = cli.read_text() if cli.is_file() else ""
    if not all(f'"{flag}"' in said for flag in ("--trace-dispatch", "--call-records")):
        return "the tree's benchmarks/workload does not take --trace-dispatch and --call-records"
    if found := readers(tree, framework):
        return f"a plugin this server loads reads {FLAG}: {', '.join(found)}"
    return None


def readers(tree, framework) -> list[str]:
    """``file:line`` of each place in the plugins a ``framework`` server loads where AKLR_EXPORT is read; a file that
    cannot be parsed counts as one."""
    found = set()
    for plugin in (framework, "aiter"):
        top = Path(tree, "aklr/plugins", plugin)
        if not top.is_dir():
            return [f"aklr/plugins/{plugin}: not there to be read"]
        for file in top.rglob("*.py"):
            data = file.read_bytes()
            if FLAG.encode() not in data:
                continue
            name = file.relative_to(tree).as_posix()
            try:
                module = ast.parse(data)
            except (SyntaxError, ValueError):
                found.add(f"{name}: cannot be parsed")
                continue
            for node in ast.walk(module):
                attribute = isinstance(node, ast.Attribute) and node.attr == FLAG
                if attribute or (isinstance(node, ast.Constant) and node.value == FLAG):
                    found.add(f"{name}:{node.lineno}")
    return sorted(found)


def dispatched(lines) -> tuple[set, int]:
    """``({(contract, scenario, result, reason)} the lines state, the number of lines that could not be read)``."""
    said, unread = set(), 0
    for line in lines:
        if MARKER not in line:
            continue
        found = LINE.findall(line)
        unread += len(found) != line.count(MARKER)
        said.update(found)
    return said, unread


def compare(profiled, timed) -> dict:
    """The log lines of the profiled server and of the timed ones held to one another: for each contract and scenario,
    whether it was served or fell back, and why. Points are not compared: the two loads are not scheduled alike."""
    (one, unread), (other, more) = dispatched(profiled), dispatched(timed)
    if not one or not other:
        silent = [name for name, said in (("profiled", one), ("timed", other)) if not said]
        return {"compared": "unchecked", "why": f"no dispatch line from the {' or the '.join(silent)} server"}
    if one != other:
        only = {"only_profiled": sorted(one - other), "only_timed": sorted(other - one)}
        return {
            "compared": "differs",
            **{name: [" ".join(line) for line in lines] for name, lines in only.items()},
        }
    if unread or more:
        return {"compared": "unchecked", "why": f"{unread + more} dispatch lines could not be read"}
    return {"compared": "same", "distinct": len(one)}

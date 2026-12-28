"""What lifts the hold on a small constant of a question, or keeps it: a person's reading of both sources that a second
person confirmed (campaign/rank/verified.py), and the errors of the kernel and of the engine's own measured on one card
(supplement/compare.py). Also whether two records of AITER name one commit."""

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "campaign" / "rank"))
import verified  # noqa: E402

COMMIT = re.compile(r"[0-9a-f]{9,40}")
METRICS = ("max_abs", "mean_abs", "relative_l2", "rmse")
UNREAD = ("unchecked", "unread")
SAME_ON_CARD = ("same", "same_by_kernels")


def read(path):
    return json.loads(Path(path).read_text())


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def commit_of(said):
    """The AITER commit a record of a sample, of a check or of a comparison names, or None."""
    held = said.get("aiter") if isinstance(said, dict) else None
    commit = held.get("commit") if isinstance(held, dict) else None
    return commit if isinstance(commit, str) and COMMIT.fullmatch(commit) else None


def same_commit(one, other):
    """Whether two commits, either of them perhaps shortened, are one. Neither missing is."""
    return bool(one and other) and (one.startswith(other) or other.startswith(one))


def comparisons(paths):
    """{contract: [(file, what it says)]} of the files supplement/compare.py's driver wrote."""
    out = {}
    for path in paths:
        try:
            said = read(path)
        except ValueError:
            said = None
        if (
            not isinstance(said, dict)
            or said.get("kind") != "native_compare"
            or str(said.get("version")) != "1"
        ):
            raise SystemExit(f"{path} is not a native comparison (kind native_compare, version 1)")
        out.setdefault(str(said.get("contract")), []).append((Path(path), said))
    return out


class Readings:
    """A person's records of both sources (--constants-record), the second person's word on each file of them
    (--constants-review) and the directory each package's sources are read from (--source; AKLR's are --tree)."""

    def __init__(self, records, reviews, sources, tree):
        self.roots = {"aklr": Path(tree)}
        for given in sources:
            package, equals, directory = given.partition("=")
            if not equals or package == "aklr" or not Path(directory).is_dir():
                raise SystemExit(
                    f"--source wants PACKAGE=DIR, a directory of another package's sources: {given}"
                )
            self.roots[package] = Path(directory).resolve()
        confirmed = {}
        for path in reviews:
            said = read(path)
            if not isinstance(said, dict) or not all(
                verified.is_text(said.get(k)) for k in ("record_sha256", "reviewer", "conclusion")
            ):
                raise SystemExit(f"{path} is not a review of a record: record_sha256, reviewer, conclusion")
            confirmed.setdefault(said["record_sha256"], []).append(said)
        self.records = []
        for path in records:
            data = Path(path).read_bytes()
            said = json.loads(data)
            if not isinstance(said, dict) or said.get("schema") != verified.SCHEMA:
                raise SystemExit(f"{path} is not {verified.SCHEMA}")
            for record in said.get("records") or []:
                if fault := verified.fault_of(record):
                    raise SystemExit(f"a record of {path}: {fault}")
                self.records.append((Path(path), record, confirmed.get(sha256(data), [])))

    def unfit(self, record, case):
        """Why a record about this function and contract does not hold for the case, or None. What the sampled stacks
        pass (through, not_through) is for rank.py and the second reader: the handover has no stacks."""
        for package, files in record["sources"].items():
            if not (root := self.roots.get(package)):
                return f"no directory was given for the sources of {package} (--source)"
            for file, digest in files.items():
                path = root / file
                if not (path.is_file() and path.resolve().is_relative_to(root.resolve())):
                    return f"{file} cannot be read in the sources of {package}"
                if sha256(path.read_bytes()) != digest:
                    return f"{file} is not the file that was read"
        params = case["takeover"].get("params") or {}
        if apart := sorted(k for k, v in record.get("params", {}).items() if params.get(k) != v):
            return f"the params {', '.join(apart)} are not as they were read"
        held = case.get("constants") or {}
        seen = {*(held.get("native") or {}), *(held.get("reference") or {})}
        if more := sorted(seen - set(record["constants"])):
            return f"the program reads {', '.join(more)}, which the record does not name"
        return None

    def of(self, case):
        """(faults, the release note or None, why the others release nothing): what the records say of the case."""
        site, faults, notes, agreed = case.get("call_site") or {}, [], [], None
        for path, record, reviews in self.records:
            if not (
                record["contract"] == case["takeover"]["contract"]
                and record["native"]["file"] == site.get("file")
                and str(site.get("function")).split(".")[-1] == record["native"]["function"]
            ):
                continue
            if why := self.unfit(record, case):
                notes.append(f"a reading of both sources does not apply: {why}")
                continue
            if record["verdict"] == "differ":
                faults.append(f"a reading of both sources says they differ: {record['difference']}")
                continue
            second = [r for r in reviews if r["reviewer"] != record["by"]]
            if against := [r for r in second if r["conclusion"] != "confirmed"]:
                faults.append(f"the second reader of {path.name} says {against[0]['conclusion']}")
            elif second:
                agreed = (
                    f"a reading of both sources agrees ({path.name}, confirmed by {second[0]['reviewer']})"
                )
            else:
                notes.append(f"the reading in {path.name} is not confirmed by a second reader")
        return faults, None if faults else agreed, notes


def source_digests(schema, data):
    """{"schema#source": sha256} of the sources a schema file holds."""
    return {
        f"{schema}#{one['path']}": sha256(one["content"].encode())
        for one in json.loads(data)["kernel"]["sources"]
    }


def schema_on_card(name, files, tree):
    """The bytes of the schema file ``name`` as a server of the plan gets it, or None: a file of the plan's, else the
    one in ``--tree``, which serve.py copies as it stands, committed or not."""
    if name in files:
        return files[name].read_bytes()
    path = (tree / name).resolve()
    return path.read_bytes() if path.is_relative_to(tree) and path.is_file() else None


def points_of(case):
    """{contract param: (shape, dtype)} of the call the sample made."""
    args = {a["name"]: a for a in case.get("args") or []}
    return {
        param: (args[name]["shape"], args[name]["dtype"])
        for param, name in (case["takeover"].get("params") or {}).items()
        if name in args
    }


def side_faults(where, errors, outputs):
    """What keeps one table of errors {metric: {"native": {output: x}, "aklr": {output: y}}} from showing that the
    kernel is nowhere less exact than the engine's own, on each of ``outputs``."""
    if not isinstance(errors, dict):
        return [f"{where} holds no errors"]
    if missing := set(METRICS) - set(errors):
        return [f"{where} lacks {', '.join(sorted(missing))}"]
    faults = []
    for metric, sides in errors.items():
        native, aklr = ((sides or {}).get(side) or {} for side in ("native", "aklr"))
        if not native or set(native) != set(aklr) or not outputs <= set(native):
            faults.append(f"{where} does not hold {metric} of both sides for every output")
            continue
        for name in sorted(native):
            a, n = aklr[name], native[name]
            if not all(type(v) in (int, float) and v >= 0 for v in (a, n)):
                faults.append(f"{where}: {metric} of {name} is not a number")
            elif not a <= n:  # a NaN is above nothing
                faults.append(f"{where}: {metric} of {name} is {a:g}, over the engine's {n:g}")
    return faults


def point_faults(point, outputs, floor_rows):
    where = f"the point {point.get('axes')}"
    checks = point.get("baseline_check") or {}
    status = (checks.get("card") or {}).get("status")
    faults = []
    if status not in SAME_ON_CARD:
        faults.append(
            f"{where}: on the card the engine's own was not shown to be what the sample ran: {status}"
        )
    if (checks.get("cardless") or {}).get("status") == "differs":
        faults.append(f"{where}: without a card the engine's own differs from what the sample ran")
    seeds = point.get("seeds")
    if not (isinstance(seeds, list) and seeds and len(set(seeds)) == len(seeds)):
        faults.append(f"{where} does not say which seeds it drew")
    faults += side_faults(where, point.get("errors"), outputs)
    if "errors_floorfree" in point:
        faults += side_faults(f"{where}, no floor", point["errors_floorfree"], set())
    rows = point.get("floor_rows") or []
    if floor_rows and not rows:
        faults.append(f"{where} has no rows of very small values, which an unread floor needs")
    for row in rows:
        near = f"{where}, rows of tier {row.get('tier')}"
        faults += side_faults(near, row.get("errors"), outputs)
        if "errors_floorfree" in row:
            faults += side_faults(f"{near}, no floor", row["errors_floorfree"], set())
    return faults


def measured_faults(said, case, sample, files, tree, floor_rows):
    """What keeps a comparison from showing that, on every shape the sample ran, the kernel that would be served is
    nowhere less exact than the engine's own. ``sample`` is the commit of the sample's AITER."""
    name = str(said.get("schema"))
    if (data := schema_on_card(name, files, tree)) is None:
        return [f"its schema file {name} is not one a server of the plan gets"]
    faults = []
    if "stand_in" in said:
        faults.append("it was made with stand-ins, and no card measured it")
    if sha256(data) != said.get("schema_sha256"):
        faults.append("its schema file is not the one a server of the plan gets")
    try:
        schema, digests = json.loads(data), source_digests(name, data)
    except (ValueError, KeyError, TypeError):
        return [*faults, f"{name} holds no kernel sources"]
    if schema.get("contract_id") != case["takeover"]["contract"]:
        faults.append(f"its schema file is of {schema.get('contract_id')}")
    if said.get("kernel_sources_sha256") != digests:
        faults.append("the kernel's sources are not the ones it measured")
    if not same_commit(commit_of(said), sample):
        faults.append(f"it ran AITER {commit_of(said) or 'it does not name'}, the sample {sample}")
    script = said.get("compare") or {}
    # the checkout this module is in: a plan is written in one, a machine that runs it may have the scripts alone
    repository = HERE.parents[5]
    path = repository / str(script.get("script"))
    if not (path.resolve().is_relative_to(repository) and path.is_file()):
        faults.append("it does not name the script that compared")
    elif sha256(path.read_bytes()) != script.get("sha256"):
        faults.append(f"{script['script']} is not the script that compared")
    for stage in ("before", "after"):
        if ((said.get("card") or {}).get(stage) or {}).get("passed") is not True:
            faults.append(f"the check of the card {stage} it did not pass")
    if said.get("sample_points_without_kernel") != []:
        faults.append("the sample ran shapes it had no kernel at, or it does not say")
    if said.get("verdict") != "not_less_exact":
        faults.append(f"its own verdict is {said.get('verdict')}")
    points = [p for p in said.get("points") or [] if isinstance(p, dict)]
    wanted = points_of(case)
    if not wanted or not any(
        all(
            (held := (p.get("inputs") or {}).get(k) or {}).get("shape") == v[0] and held.get("dtype") == v[1]
            for k, v in wanted.items()
        )
        for p in points
    ):
        faults.append(f"no point has the shapes and types the sample called with: {wanted}")
    outputs = set(schema.get("outputs") or {})
    if not outputs:
        faults.append(f"{name} names no output")
    for point in points:
        faults += point_faults(point, outputs, floor_rows)
    return faults


def constants_hold(case, readings, compared, sample, files, tree):
    """(faults, notes of release) of a question held on a small constant (``compared``: [(file, what it says)])."""
    constants = case.get("constants")
    if not isinstance(constants, dict) or not constants.get("status"):
        return [
            "the question holds a number that was not read or does not agree, and the handover does not say which"
        ], []
    faults, agreed, notes = readings.of(case)
    unread = constants["status"] in UNREAD
    if not agreed and not unread:
        held = sorted({*(constants.get("native") or {}), *(constants.get("reference") or {})})
        return [
            f"the two sides do not hold the same numbers ({constants['status']}: {', '.join(held)}), and a measurement "
            "does not release that",
            *faults,
            *notes,
        ], []
    if not compared:
        return [*faults, "nothing measured the kernel against the engine's own (--compare)"], []
    released = [agreed] if agreed else []
    for path, said in compared:
        found = measured_faults(said, case, sample, files, tree, floor_rows=not agreed)
        faults += [f"{path.name}: {why}" for why in found]
        released.append(f"the hold on a number is released by measurement: {path.name}")
    return (faults, []) if faults else ([], released)

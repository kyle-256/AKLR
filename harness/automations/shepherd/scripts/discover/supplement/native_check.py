# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Ask, without a card, whether each entry's Baseline runs what the sample ran: the lines measure.py seal reads.

    python3 -I native_check.py --plan PLAN_DIR --tree AKLR --image DIR --out CHECK.log [--env NAME=VALUE]...
                               [--import MODULE]...

``--image`` holds rootfs/ and config.json of the serving image with the AITER that stack.json of --tree names installed,
as the card will have it, and ``--env`` adds what the sample's server was started with. The commit of --tree runs in that image, confined as discover/patch/verify.py confines a patch: as nobody, with no
card and no network. So this has to be started as root. What a card would add is stood in for and no kernel is
launched. Every entry and size gets one ``FACTS {schema, axes, said}`` line; where the check cannot get that far it says
"unchecked" and why, which seals nothing unless the call site's launches are given (launches.py).

The engine's modules that bind their GPU names as they are imported have to be imported while the stand-in says a card
is there, so before a Baseline asks for one: those of ENGINE, and each --import.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from discover import sandbox  # noqa: E402
from discover.patch import verify  # noqa: E402

HERE = Path(__file__).resolve().parent
INSIDE = "native_in_image.py"
# what the Baselines of the SGLang contracts import only when called
ENGINE = ("sglang.srt.layers.quantization",)
# MI355X, the card a plan's schemas are compiled for unless they say otherwise
COMPUTE_UNITS = 256


def target_of(tree, entries):
    """The one card the entries' schema files are compiled for."""
    found = {}
    for entry in entries:
        for target in json.loads((tree / entry["schema"]).read_text())["kernel"].get("targets") or []:
            found[target["arch"], target["hardware"]] = target
    if len(found) != 1:
        raise SystemExit(f"the plan's schema files are not of one card: {sorted(found)}")
    return next(iter(found.values()))


def environment(config, inside, extra):
    """The image's environment, pointed at the scratch directory, with no card to be seen."""
    given = dict(e.split("=", 1) for e in config["config"]["Env"])
    given["PATH"] = f"{inside}/bin:{given.get('PATH', '/usr/bin:/bin')}"
    return [
        *(f"{k}={v}" for k, v in given.items()),
        *extra,
        f"HOME={inside}/home",
        f"AITER_JIT_DIR={inside}/home/jit",
        f"TMPDIR={inside}/home/tmp",
        "PYTHONDONTWRITEBYTECODE=1",
        "OMP_NUM_THREADS=2",
        *(f"{k}={v}" for k, v in sandbox.NO_CARD.items()),
        "ROCR_VISIBLE_DEVICES=",
        f"CU_NUM={COMPUTE_UNITS}",
        f"PYTHONPATH={inside}/tree",
        "AKLR_SGLANG_PLUGIN=1",
    ]


def facts_of(done, asked):
    """The FACTS lines of a check that ran, one for each entry and size; SystemExit where they are not that."""
    if done is None:
        raise SystemExit("the check did not end in time")
    lines = [line for line in done.stdout.splitlines() if line.startswith("FACTS ")]
    if done.returncode or len(lines) != asked:
        tail = "\n".join((done.stderr or done.stdout).strip().splitlines()[-20:])
        raise SystemExit(
            f"the check ended with exit {done.returncode} and {len(lines)} of {asked} lines\n{tail}"
        )
    return lines


def check(plan_dir, tree, image, extra=(), imports=(), limit=900):
    plan = json.loads((plan_dir / "plan.json").read_text())
    rootfs = image / "rootfs"
    scratch = Path(tempfile.mkdtemp(prefix="native-", dir=rootfs / "tmp"))
    try:
        scratch.chmod(0o755)
        if why := verify.tree_at(tree, "HEAD", None, scratch / "tree"):
            raise SystemExit(why)
        shutil.copytree(plan_dir / "schemas", scratch / "tree", dirs_exist_ok=True)
        for name in verify.IN_IMAGE:
            shutil.copyfile(verify.HERE / name, scratch / name)
        shutil.copyfile(HERE / INSIDE, scratch / INSIDE)
        target = target_of(scratch / "tree", plan["entries"])
        aiter = json.loads((scratch / "tree" / "stack.json").read_text())["aiter"]
        (scratch / "plan.json").write_text(
            json.dumps(plan | {"imports": [*ENGINE, *imports], "aiter": aiter})
        )
        for found in [scratch, *scratch.rglob("*")]:
            if not found.is_symlink():
                found.chmod(0o755 if found.is_dir() else 0o644)
        for made in (scratch / "home", scratch / "home" / "tmp"):
            made.mkdir()
            os.chown(made, int(verify.NOBODY), int(verify.NOBODY))
        # AITER asks rocminfo which card it is on
        (scratch / "bin").mkdir()
        said = f"  Name: {target['arch']}\n  Compute Unit: {COMPUTE_UNITS}\n"
        (scratch / "bin" / "rocminfo").write_text("#!/bin/sh\ncat <<'EOF'\n" + said + "EOF\n")
        (scratch / "bin" / "rocminfo").chmod(0o755)
        (scratch / "bin").chmod(0o755)
        inside = f"/tmp/{scratch.name}"
        env = environment(json.loads((image / "config.json").read_text()), inside, extra)
        command = ["/usr/bin/env", "-i", *env, "python3", "-B", f"{inside}/{INSIDE}"]
        command += [f"{inside}/plan.json", f"{inside}/tree"]
        done = verify.held(verify.confined(scratch, rootfs, command), limit)
        return facts_of(done, sum(len(entry["rows"]) for entry in plan["entries"]))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("plan", "tree", "image", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument(
        "--env", action="append", default=[], help="NAME=VALUE the sample's server was started with"
    )
    parser.add_argument("--import", dest="imports", action="append", default=[], help="another engine module")
    args = parser.parse_args(argv)
    if bare := [word for word in args.env if "=" not in word]:
        parser.error(f"--env takes NAME=VALUE, not {bare[0]}")
    places = (Path(args.plan).resolve(), Path(args.tree).resolve(), Path(args.image).resolve())
    lines = check(*places, args.env, args.imports)
    Path(args.out).write_text("\n".join(lines) + "\n")
    for line in lines:
        one = json.loads(line.removeprefix("FACTS "))
        print(
            one["schema"].rsplit("/", 1)[-1],
            one["axes"],
            one["said"]["status"],
            one["said"].get("why", "")[:200],
        )


if __name__ == "__main__":
    main()

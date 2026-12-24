#!/usr/bin/env python3
"""GSM8K of a server that is already up, by upstream's own suite (benchmarks/accuracy/suites/gsm8k.py: InferenceX's
lm-eval task, 5-shot, greedy, all 1,319 questions, strict-match judged).

    gsm8k_score.py setup  --aklr <checkout> --work <dir>                      # once: InferenceX, lm-eval venv, data
    gsm8k_score.py score  --aklr <checkout> --work <dir> --base-url http://127.0.0.1:PORT --model NAME \
                          --conc 64 --out accuracy.json

`score` in accuracy.json is a fraction (0.93, not 93), so a plan's `accuracy.rule.max_drop` is a fraction too. A run
that did not score every question writes no score, only the error.

The first `setup` records the sha256 of what a score is read against (the cached dataset with its reference answers,
InferenceX's eval task and patch); `score` and a later `setup` hold the files to that record and do nothing on a
difference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True


def upstream(checkout: Path):
    sys.path.insert(0, str(checkout / "benchmarks"))
    import yaml
    from accuracy.suites import gsm8k

    config = yaml.safe_load((checkout / "benchmarks/accuracy/accuracy.yaml").read_text())
    return config, gsm8k, yaml


def task_dirs(host: dict) -> tuple[Path, Path]:
    return Path(host["inferencex"]) / "infx/evals", Path(host["patch"])


def scored_files(host: dict) -> dict[str, str]:
    """{path: sha256} of the suite's dataset as cached and of InferenceX's task and patch. Locks, half-written files and
    what a load or an import makes of these files (`cache-*`, .pyc) are not of them."""
    data = Path(host["env"]["HF_DATASETS_CACHE"]).parent
    found = {}
    for root in (data, *task_dirs(host)):
        for folder, _, names in os.walk(root, followlinks=True):  # a folder linked in is read like any other
            for name in names:
                path = Path(folder, name)
                if root == data and "gsm8k" not in path.relative_to(data).as_posix():
                    continue
                if path.suffix in (".lock", ".incomplete", ".pyc") or name.startswith(("cache-", "tmp")):
                    continue
                if path.is_file():
                    found[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def drop_derived(host: dict) -> None:
    """Remove what an earlier load or import made of these files, so that a score is computed from the files."""
    data = Path(host["env"]["HF_DATASETS_CACHE"]).parent
    made = [p for p in data.rglob("cache-*") if "gsm8k" in p.relative_to(data).as_posix()]
    for root in task_dirs(host):
        made += root.rglob("*.pyc")
    for path in made:
        if path.is_file():
            path.unlink()


def changed_files(recorded: dict, host: dict) -> list[str]:
    """Files gone, other or new since the record. New ones count: offline, datasets loads the latest cached revision
    whatever revision it is asked for, and a file put beside the task is picked up by name."""
    now = scored_files(host)
    return sorted(p for p in recorded.keys() | now.keys() if recorded.get(p) != now.get(p))


def record(host: dict, manifest: Path) -> None:
    """The first time, write down what a score is read against; after that only hold the files to it, so that a file
    changed since installing is never taken for the original."""
    found = scored_files(host)
    if not any(p.endswith((".arrow", ".parquet")) for p in found):
        raise SystemExit(
            f"no dataset file of gsm8k beside {host['env']['HF_DATASETS_CACHE']}: nothing to hold to"
        )
    if not manifest.is_file():
        manifest.write_text(json.dumps(found, indent=1))
    elif bad := changed_files(json.loads(manifest.read_text()), host):
        raise SystemExit(
            f"not the files recorded in {manifest}: {bad[:4]} ({len(bad)} in all); remove the data folder and "
            "install again (another package: remove the record too)"
        )


def setup(args) -> None:
    checkout = Path(args.aklr).resolve()
    config, gsm8k, yaml = upstream(checkout)
    from accuracy import prefetch
    from accuracy.runtime import gsm8k_patch
    from utils.inferencex import fetch

    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    pin = yaml.safe_load((checkout / "benchmarks/inferencex.yaml").read_text())
    inferencex = (
        fetch(
            pin["repo"],
            pin["sha"],
            work / "inferencex",
            ("/inferencex-e2e/infx/evals/",),
            "inferencex-e2e/infx/evals",
        )
        / "inferencex-e2e"
    )
    prepared = prefetch.prepare(work, config["client"], config["suites"], work / "prefetch.log")
    host = {"inferencex": str(inferencex), "patch": str(gsm8k_patch(inferencex, work)), **prepared}
    data = Path(
        host["env"]["HF_DATASETS_CACHE"]
    ).parent  # named after the data pins: other pins, another record
    host["manifest"] = str(work / f"gsm8k-files-{data.name}-{pin['sha'][:12]}.json")
    record(host, Path(host["manifest"]))
    (work / "host.json").write_text(json.dumps(host))
    print(f"ready: {work / 'host.json'}")


def max_model_len(base_url: str) -> int:
    with urllib.request.urlopen(base_url + "/v1/models", timeout=60) as response:
        return int(json.loads(response.read())["data"][0]["max_model_len"])


def score(args) -> None:
    checkout, work, out = Path(args.aklr).resolve(), Path(args.work).resolve(), Path(args.out).resolve()
    config, gsm8k, _ = upstream(checkout)
    suite = config["suites"]["gsm8k"]
    where = out.parent / (out.stem + ".lm-eval")
    doc = {
        "format": "accuracy/1",
        "job": Path(args.out).absolute().parent.name,
        "suite": "gsm8k",
        "metric": suite["metric"],
        "base_url": args.base_url,
        "model": args.model,
        "conc": args.conc,
    }
    try:
        host = json.loads((work / "host.json").read_text())
        if "manifest" not in host:
            raise ValueError("host.json has no record of the files: run this scorer's setup")
        drop_derived(host)
        if bad := changed_files(json.loads(Path(host["manifest"]).read_text()), host):
            raise ValueError(f"not the files setup recorded: {bad[:4]} ({len(bad)} in all)")
        where.mkdir(parents=True, exist_ok=True)
        context = args.max_model_len or max_model_len(args.base_url)
        task = gsm8k.write_task(Path(host["inferencex"]), where / "tasks", suite)
        argv = gsm8k.argv(
            host["python"], args.base_url, args.model, task, args.conc, context, where / "raw", suite
        )
        env = {
            **os.environ,
            **host["env"],
            "PYTHONPATH": os.pathsep.join([host["patch"], host["inferencex"]]),
        }
        with open(where / "client.log", "w") as log:
            subprocess.run(
                argv,
                env=env,
                cwd=host["inferencex"],
                stdout=log,
                stderr=log,
                check=True,
                timeout=args.timeout,
            )
        parsed = gsm8k.parse(where / "raw", suite)  # raises unless every question was scored
        doc.update(
            score=round(parsed["score"] / 100, 6),
            samples=parsed["samples"],
            other={k: round(v / 100, 6) for k, v in parsed["other"].items()},
            results=[str(p) for p in sorted((where / "raw").rglob("results_*.json"))],
        )
    except Exception as error:  # noqa: BLE001 -- the failure is the result; no score is made up
        doc["error"] = f"{type(error).__name__}: {error}"[:500]
    out.write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc.get(k) for k in ("score", "samples", "error")}))
    if "score" not in doc:
        raise SystemExit(1)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    c = sub.add_parser("score")
    for p in (s, c):
        p.add_argument("--aklr", required=True)
        p.add_argument("--work", required=True)
    c.add_argument("--base-url", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--conc", type=int, default=64)
    c.add_argument("--max-model-len", type=int)
    c.add_argument("--timeout", type=int, default=3600)
    c.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    (setup if args.cmd == "setup" else score)(args)


if __name__ == "__main__":
    main()

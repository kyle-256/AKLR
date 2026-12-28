# Run a workload on chosen AKLR versions

`python3 -m workload` runs a workload the benchmarks already define, with AKLR on, on one or two versions of AKLR. The caller picks the workload, the versions and a few parameters. The server's command, environment and image come from the definition: a group of [`e2e.yaml`](../e2e_perf/e2e.yaml) and its [recipe](../e2e_perf/recipes), served and measured by the code of the daily e2e.

Run it from `benchmarks/`:

```bash
workload=dsv41flash-fp4-tp4/mi355x/sglang/8k1k   # <model>/<target>/<framework>/<workload>

# The definition, the exact launch and what may be changed. Needs no GPU.
python3 -m workload show --workload $workload --version new.json

# Both versions in turn on this machine: old new, new old. One version alone gives the noise.
python3 -m workload measure --workload $workload --concurrency 48 \
  --version old.json --version new.json --repeats 2 --out /tmp/measure

# Some prefill and some decode steps of every rank in the engine's profiler, for TraceLens. Measures nothing.
python3 -m workload profile --workload $workload --concurrency 48 \
  --version new.json --tracelens /path/to/TraceLens --out /tmp/profile

# Every call AKLR serves, and every fallback with its reason.
python3 -m workload served --workload $workload --concurrency 48 --version new.json --out /tmp/served
```

All but `show` run inside the pinned image on the GPU machine, prepared as for `e2e_perf sweep --in-container`: `scripts/install_aklr.sh` has run and its `aklr.env` is loaded, `AKLR_EXECUTION_FILE` names the image's inspection, and `HF_HUB_CACHE` holds the weights.

## Models e2e.yaml does not have

`--registered <file>` adds a runner's own models, for points the tree does not run daily. The workloads, the image and
the client stay e2e.yaml's. The file holds models in e2e.yaml's form, each with the recipe it serves with on every
target and framework:

```yaml
models:
  glm53-fp8:
    display_name: GLM-5.3 FP8
    family: GLM
    weights: {repo: zai-org/GLM-5.3, revision: ba32f8c19c8738e2c57c71798c601d477a7bf844}
    concurrency: [1, 2, 8, 16, 48]
    targets:
      mi355x:
        hardware: {gpu_name_pattern: '\bMI355X\b', gpu_arch: gfx950, gpu_count: 8}
        frameworks: [sglang]
    recipes:
      mi355x/sglang:
        file: serving.glm53-fp8.json   # relative to this file
        aiter: stack                   # as the recipe says
        public_sha256: <sha256sum>     # of the tree's recipe of this point, where it has one
```

It adds models and changes none: naming one of e2e.yaml's is refused, and so is a model that
[`problem_points.yaml`](../e2e_perf/problem_points.yaml) gives other weights. Where the tree has a recipe of a point
(`recipes/<family>/<target>/<framework>/serving.<model>.json`), the registration names that file's sha256, and is
refused once the file changes.

## Versions

A version file names a checkout, and optionally the measured schemas its new kernels need. Relative directories start at the file.

```json
{
  "checkout": "/work/new",
  "measured": "/work/measured",
  "new_kernels": ["aklr/plugins/<...>/impls/<language>/<name>/<uuid>.json"],
  "overrides": {"mem-fraction-static": "0.88"}
}
```

- `measured` is laid out like the checkout, as the `schemas/` directory `aklr validate` writes. The server reads it through `AKLR_MEASURED_DIR`.
- `new_kernels` must be served. AKLR falls back silently from a kernel without measurements, so the run is refused when one has none. `measure` first checks on a separate server, with `AKLR_TRACE=all`, that each of them serves a call.
- `overrides` changes a serving argument (named without dashes, `on` or `off` when it takes no value) or an environment variable. Each needs `--grant`, a file from the workload's owner with the permitted values: `{"arguments": {"mem-fraction-static": ["0.88", "0.9"]}, "env": {}}`. Without a grant, nothing can be changed.

Versions switch without a reinstall: each server gets a `PYTHONPATH` directory that links the checkout's `aklr` and declares its entry points, which come before those of the AKLR installed in the image. `results.json` records the files AKLR and its plugins were loaded from.

## Dependency check before a server is started

`preflight.py` says, without a GPU and before a job takes cards, whether the stack a server will run can do what the
run is for: the image is pinned and its contents recorded, the recipe's AITER is the one verified on it, the switches
that let AKLR serve are set, the recipe's launch command fits the request, the weights the server will load are there,
and every AITER operator and framework route AKLR would take over fits that stack. It reads the sources and imports
nothing of them. No other command calls it.

```bash
python3 benchmarks/workload/preflight.py check --request request.json --out preflight.json
python3 benchmarks/workload/preflight.py verify --preflight preflight.json --request request.json
python3 benchmarks/workload/preflight.py weights --request request.json --hub <hub cache>   # on the machine
```

```json
{
  "schema": "dependency-preflight-request/1",
  "purpose": "capture",
  "framework": {"name": "sglang", "version": "1.0.0"},
  "image": "<name>:<tag>@sha256:<digest>, as in stack.json",
  "recipe": "benchmarks/e2e_perf/recipes/<model>/<target>/<framework>/serving.<name>.json",
  "stack": "stack.json",
  "aiter": "stack, as the recipe says (image when it says nothing)",
  "used": [],
  "env": {"AKLR_SGLANG_PLUGIN": "1", "AKLR_AITER_PLUGIN": "1"},
  "weights": {"repo": "<org>/<model>", "revision": "<commit, optional>"},
  "hub": "<HF hub cache, when it is visible here>",
  "accepted_licenses": []
}
```

`purpose` is `capture` (sample with AKLR on, every contract included: `AKLR_DISABLE` naming one blocks it; whatever it
takes over), `takeover` (something has to be taken over),
`control` (AKLR off) or `replay`. The exit code is 0 for `pass` and `partial`, 3 for `blocked`, and anything else,
like a missing document, is to be taken as blocked.

Whatever the purpose, the AITER the server runs has to be read, or `aiter` is not verified. The document names a
variable the request sets differently from the recipe, never either value.

The document's `verified` holds four items, each `{"ok": ..., "why": ...}`: `image`, `aiter`, `plugin` and
`server_params`. Any one that is not `ok` blocks. `partial` is only about paths AKLR cannot take, listed in
`left_out`. `fixes` says what to do, by code; `upstream` (the dependency has to route the function first) is said only
when every AITER that could have the route was read in full and none has it, `read_source` and `confirm_versions` when
it could not be told. `request_file_sha256` is the hash of the request file the document answers.

The AKLR checkout and every AITER source directory have to be the commit they are named by. A source that differs
from HEAD makes what is read something else, so the check is blocked (`aklr_checkout`, `aiter_checkout`), names the
files and how each differs, and says `clean_checkout` where it would have said `upstream`. A change is:

- a source file (Python, C, C++, HIP, MLIR, shell, JSON, TOML, YAML, text and configuration files, by suffix) or a
  symlink that is modified, deleted, staged or untracked, also when git was told to overlook it (`assume-unchanged`,
  `skip-worktree`);
- a `.py` file or symlink that git ignores inside an imported package, which is where generated sources end up;
- a submodule at another commit, with changes of its own, or with files and no repository; an untracked repository
  inside the checkout.

Not changes: what a build leaves (`__pycache__`, `build/` directories, `_version.py`, compiled modules and objects),
ignored files outside the imported packages, files that are not sources, a submodule that is not checked out, and a
top-level directory git holds nothing of, such as a packaging copy, which is not read either. A directory that is not a
git checkout of its own, or that git cannot read, is unverified and blocks like a changed one. `aklr_commit`, when the
request gives it, has to be HEAD. The check's own request and document may lie in the checkout. The document records
`checkouts` (head, state and a digest of the sources as they are), and `verify` refuses once any of that has moved.

`preflight_images.json` records what each image digest holds; a new image needs its entry, or it is blocked. Without
`sources` in the request, AITER is fetched from its public repository at the commit. A kept `AITER_JIT_DIR` named by
the request is judged by `jit_cache.py` beside the check, and blocks where that file is missing.

Weights are never downloaded. `weights.status` is `present`, `missing`, `restricted`, `deferred` (the cache is not
visible here) or `not_named`. `deferred` and `not_named` do not block the check, they only warn: run the `weights`
command on the machine before the server starts, and stop on any exit but 0.

A repository, draft models included, is `restricted` unless its snapshot's terms need no acceptance or the request
accepts them (`preflight_license.py` decides).

They need none when the model card does not gate access, every value of its `license` and `license_name` is one of
`apache-2.0`, `bsd-2-clause`, `bsd-3-clause` and `mit` (in any case), and every `LICENSE` file of the snapshot is the
standard text of one of those, apart from its title, list markers, line breaks and quote marks, and its copyright
notices. A notice is a year and who holds it, with nothing said after that, above the text or in the place the Apache
appendix leaves for one. Every file or folder whose name holds `license`, `agreement`, `eula`, `terms`, `polic`,
`copying` or `acceptable use` states terms, whatever its suffix (a file of weights past 1 MiB does not); any of them
but a standard `LICENSE` file needs an acceptance. A snapshot with no file of terms is taken on the card's word, and
the result says that no license text was checked. What is not recognized needs an acceptance.

An acceptance is of one snapshot and its terms:

```json
"accepted_licenses": [{"repo": "<org>/<model>", "revision": "<40-digit commit>", "license_sha256": "<digest or null>"}]
```

`license_sha256` is the SHA-256 of the snapshot's one file of terms; with several, that of a line `name SHA-256` for
each, by name; `null` with none. For a directory named in place of a repository, `revision` is a digest of the names,
sizes and times of its files, so that weights replaced in it are not the accepted ones. The check prints the record to
put there for every repository it does not take, so that it is copied only after the terms are read. A record stops
accepting when the snapshot or its files of terms change, and the check says which did; a repository has one record. A
name alone, as a string, accepts nothing.

The model card is read from `README.md`, which has to open with closed front matter; `license` and `license_name` may
be one scalar, an inline list or a block list, quoted or with a trailing comment. Any other form, such as block text, a
mapping, an anchor, a value over several lines, or two different entries of one key, is not read.

`present` means that the files, their sizes and the safetensors headers agree; no tensor data is read or
hashed.

## Results

| Exit code | `outcome` | Meaning |
| ---: | --- | --- |
| 0 | `measured`, `captured`, `served` | Done |
| 1 | `failed` | A server, a client or a capture failed; see `error` |
| 2 | none, no `results.json` | The request was refused before anything started |
| 3 | `invalid` | A new kernel was not served, so nothing was measured; `error` has the reasons |

`results.json` holds the identity of the run (AKLR commits and digests, image, weights revision, hardware, launch) and every repetition with all the client's metrics. `comparison` gives, by concurrency, each version's mean total throughput, P90 TTFT and P90 TPOT, the change from the first version to the second, and the noise: the widest spread between repetitions of one version, `null` with a single repetition. `served.json` lists what each version served, and which of AKLR's routes the engine called. `profile` writes `traces/` and `manifest.json`; an SGLang profile's `traces/graph_capture_profile` is TraceLens's `--capture_folder`.

## vLLM profiles

vLLM records no Python stacks for what a CUDA graph replays, so a profile is refused unless the server runs eager: its launch holds `--enforce-eager`, from the recipe or from the version's overrides under a grant (`{"arguments": {"enforce-eager": ["on"]}}`). `measure` with the same version file and grant times that same server; its times are those of an eager server.

Each phase is recorded twice on one server, in a `timed` window without stacks or shapes and in a `stacks` window with both. A decode window holds 16 engine steps under the load. A prefill window holds six single requests of the workload's input length on an idle server, each expected to be one step: a launch whose step budget is below the input length cuts a request into more steps, and the profile says so and fails. The load runs on for 90 seconds after the decode windows.

Beside `traces/` and `manifest.json`, `prefill_reference.json` holds the client's milliseconds of single requests without the profiler and in each prefill window. The manifest is written after every window. A window that does not finish within 15 minutes is listed under `failed_windows` with the reason, and the others are still recorded.

`--tracelens`, `--route-record` and `--keep-sources` work as for SGLang; `shape_switch/` keeps TraceLens's shape tracer out of the `timed` windows, and the route probe records in the `stacks` windows. `--timing-only` is refused. On a GPU it has run for one card of a vLLM 0.35.0 server, both phases; more than one card has not been run.

## SGLang profile options

The default captures stacks, shapes and graph traces. Choose additional evidence for a diagnostic run. SGLang writes no trace of the capture of its breakable prefill graphs; [prefill_probe](prefill_probe/README.md) records it for every profile but `--timing-only`, which makes the server start later.

| Option | Effect |
| --- | --- |
| `--waves-before-window N` | Wait this many request waves before opening the first capture window. |
| `--timing-only` | Record step timing without stacks, shapes or graph traces. Incompatible with `--route-record` and `--tracelens`. |
| `--route-record` | Mount the optional [route probe](route_probe/README.md) on the profiled server and write branch evidence to `route_attrs/`. |
| `--trace-dispatch` | Run the server with `AKLR_TRACE=op`: one line in its log for each distinct dispatch. Also an option of `measure`. |
| `--call-records` | Run the profiled server with `AKLR_EXPORT`, into `call_records/`. A route may take another path while exporting. |
| `--keep-sources` | Keep the framework and AITER Python sources in `sources/` alongside `sources.json`. For a full profile, also record [what each server process loaded](process_record/README.md) in `processes/`. |
| `--capture-stacks thread\|torch` | Who records the Python stacks of the graphs' capture: the capturing thread alone ([stack probe](stack_probe/README.md), the default), or torch's tracer as SGLang asks. `manifest.json` says which, capture by capture, under `capture_stacks`. |

Keep timing baselines separate from instrumented runs. The probes can affect throughput. Check the effect on the
target workload before using its measurements. A sample with the AITER plugin enabled needs evidence of the
actual process settings. Source copies, server paths and branch records may contain private information.
Keep these outputs local and review them before sharing.

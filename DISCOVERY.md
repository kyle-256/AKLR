# Try Shepherd's discovery tools

This branch brings together the independent changes proposed in [#176](https://github.com/zhenhuang12/AKLR/issues/176).
Start with the offline Issue example for the full discovery path, or use the report example for a
quick check with the Python standard library. The examples use synthetic data and need no GPU, model
endpoint or credentials.

## Run a discovery request offline

Use Linux, Bash and Python 3.12 in a trusted Git checkout. From the repository root, prepare a clean
environment with the dependencies below. These commands install packages in a temporary virtual environment.

```sh
venv=$(mktemp -d)
python3.12 -m venv "$venv"
. "$venv/bin/activate"
python3 -m pip install pyyaml packaging pydantic==2.13.4 numpy pytest
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Run the [synthetic request](harness/automations/shepherd/scripts/discover/demo/issue.md) through intake,
evidence checks, review, ranking and the reply writer. Allow several minutes on CPU.

```sh
(
  set -eu
  out=$(mktemp -d)
  PYTHONPATH=harness/automations/shepherd/scripts python3 -B -m discover.demo --out "$out/demo"
  sim="$out/demo/simulation"
  cat "$sim/steps.md" "$sim/issue/comment-1.md"
  echo "Local comments and results in $sim"
)
```

Expect a summary and a report for each phase. Decode and prefill each have one suggestion to develop a
kernel and one item on hold. Each phase includes a deliberately wrong answer and a second round after
review. The answers and reviews come from a script. The request, dispatch and comments are local files.
This exercise measures neither model quality nor GPU speed. It stops at recommendations.

The [Issue workflow](harness/automations/shepherd/scripts/discover/README.md) is off by default. When
configured on the default branch it reads retained samples by ID. It does not collect new workloads.
Keep sample files and any run outputs on a trusted machine. Only use a sample approved for the repository's
audience. Text filtering cannot guarantee confidentiality.

## Produce a report locally

Use Bash and Python 3.12 from the repository root. The example requires no GPU, tokens or extra Python packages.

```bash
(
  set -eu
  cd harness/automations/shepherd/scripts/discover/campaign/rank
  out=$(mktemp -d)
  for phase in decode prefill; do
    comparison=()
    if [[ "$phase" == decode ]]; then
      comparison=(--compared example/decode/compared.json)
    fi
    python3 rank.py --pack "example/$phase/pack" --merged "example/$phase/merged.json" \
      --contracts example/contracts.json "${comparison[@]}" --about example/about.json --out "$out/$phase"
    cmp "$out/$phase/report.md" "example/expected/$phase.md"
  done
  python3 overview.py --out "$out/overview.md" \
    "decode=$out/decode/ranked.json" "prefill=$out/prefill/ranked.json"
  cmp "$out/overview.md" example/expected/overview.md
  cat "$out/overview.md"
  echo "Reports in $out"
)
```

The example provides a comparison in decode only. Its prefill counterpart stays in the "compare first"
list. These reports give estimated upper bounds. Verify native and candidate errors for each output and modified
input on identical inputs before approving reuse, even when the contract has zero tolerance.

## Build evidence for decode and prefill

Use a Linux Git checkout with Python 3.12, PyYAML, packaging, CPU Torch and AKLR's Python dependencies.
Run the following from the repository root in Bash. Use a trusted checkout because its contract and route
code will run. The generator creates synthetic traces with source lines from this checkout.

```sh
(
  set -eu
  evidence=harness/automations/shepherd/scripts/discover/evidence
  out=$(mktemp -d)
  python3 -B "$evidence/tests/synthetic.py" "$out/sample" --tree "$PWD" --prefill
  bash "$evidence/pack.sh" "$out/sample/capture" "$out/pack" --tree "$PWD" --evidence-only
  (cd "$out/pack" && sha256sum --check --quiet SHA256SUMS)
  cat "$out/pack/phases.json"
)
```

The manifest should have six hotspots in each phase. These are inputs for analysis. Keep real sample paths,
source snapshots, and generated packs private. See [the evidence format and refusal conditions](harness/automations/shepherd/scripts/discover/evidence/README.md).

For a real SGLang profile, `--keep-sources` can save the matching Python sources and process settings.
Add `--route-record` only for diagnostic runs. Keep these files local. The process recorder has synthetic
coverage and still needs a live serving test. Keep timing baselines independent of instrumented runs.

## Check an analysis on CPU

The [analysis task](harness/automations/shepherd/scripts/discover/campaign/agent/TASK.md) asks for the evidence
behind each proposed change. The [checker](harness/automations/shepherd/scripts/discover/campaign/check/README.md)
compares it with the sampled call and the contract. For a quick test with synthetic inputs, use Python 3.12,
pytest and PyYAML from the repository root. The package-list check also uses the evidence builder on this branch.

```sh
python3 -m pytest -q harness/tests/shepherd/test_discover_check*.py
```

With CPU Torch and the AKLR dependencies, inspect the contracts the checker can read and run the binding tests.
Use a trusted checkout for `--tree`. The indexer imports its Python code. No GPU or model service is needed.

```sh
out=$(mktemp -d)
python3 harness/automations/shepherd/scripts/discover/campaign/check/contracts_index.py --tree . --out "$out"
head "$out/contracts.md"
python3 -m pytest -q harness/automations/shepherd/scripts/discover/campaign/check
```

## Rehearse a new sample before allocating a GPU

The preview includes the standalone dependency checks in [#189](https://github.com/zhenhuang12/AKLR/pull/189).
See the [request fields and exit codes](benchmarks/workload/README.md#dependency-check-before-a-server-is-started).
Run these commands from the repository root with the CPU environment above.

```bash
(
  set -eu
  python3 -B -m pytest -q -p no:cacheprovider --confcutdir=tests/benchmarks tests/benchmarks/test_preflight.py
  export PYTHONPATH=harness/automations/shepherd/scripts
  out=$(mktemp -d)
  python3 -B -m discover.demo.new --out "$out/rehearsal"
  cat "$out/rehearsal/steps.md" "$out/rehearsal/issue/comment-1.md"
  echo "Local rehearsal in $out/rehearsal"
)
```

This local exercise asks for `sample: new`, prepares a plan and registers a synthetic sample.
It runs the packer, checker, review loop, ranking and reply writer. The Issue, dependency checks in the
demo, machine, capture, admission and model answers use stand-ins. No GitHub request or model call is made.
The independent preflight tests above use synthetic directories. A live provider and production admission
checks remain to be validated. Leave new sampling disabled for live requests.

## Check a plugin patch without a GPU

[#192](https://github.com/zhenhuang12/AKLR/pull/192) carries a reviewed question to a plugin patch and judges the
patch in the serving image with no GPU and no network. Its tests use synthetic data. With the CPU environment above, run
them from the repository root. The sandbox tests need root on Linux and are skipped otherwise.

```sh
python3 -m pytest -q harness/tests/shepherd/test_discover_patch_*.py
```

[#194](https://github.com/zhenhuang12/AKLR/pull/194) lists the points a sample only lacks a measurement for and compares
a kernel's errors and speed with the native one's on one GPU. Its tests run on CPU too.

```sh
python3 -m pytest -q harness/tests/shepherd/test_discover_supplement_*.py
```

The whole chain needs a retained sample and an unpacked serving image, so it has no synthetic demo. No patch it wrote
has run on a GPU. See [how each step is judged](harness/automations/shepherd/scripts/discover/patch/README.md).

## Where to start

| Task | Code or instructions | Review |
| --- | --- | --- |
| Validate devices for a job using part of a GPU host | [Hardware checks](benchmarks/utils/image.py) | [#184](https://github.com/zhenhuang12/AKLR/pull/184) |
| Check the build before reusing compiled AITER modules | [Label and check](benchmarks/workload/jit_cache.py) | [#179](https://github.com/zhenhuang12/AKLR/pull/179) |
| Check trace coverage and graph capture matches | [Profile coverage](harness/automations/shepherd/scripts/discover/evidence/COVERAGE.md) | [#178](https://github.com/zhenhuang12/AKLR/pull/178) |
| Turn a retained sample into per-phase evidence | [Evidence pack](harness/automations/shepherd/scripts/discover/evidence/README.md) | [#186](https://github.com/zhenhuang12/AKLR/pull/186) |
| Save sources and process settings during SGLang profiling | [Profile options](benchmarks/workload/README.md#sglang-profile-options) | [#187](https://github.com/zhenhuang12/AKLR/pull/187) |
| Collect route conditions and return decisions | [Optional profiling probe](benchmarks/workload/route_probe/README.md) | [#183](https://github.com/zhenhuang12/AKLR/pull/183) |
| Check a diagnosis and proposed work against serving evidence | [Analysis instructions](harness/skills/find-aklr-opportunities/SKILL.md) | [#177](https://github.com/zhenhuang12/AKLR/pull/177) |
| Check an agent's claims against samples and contracts | [Answer checker](harness/automations/shepherd/scripts/discover/campaign/check/README.md) | [#185](https://github.com/zhenhuang12/AKLR/pull/185) |
| Rank reviewed opportunities and report by phase | [Example and formats](harness/automations/shepherd/scripts/discover/campaign/rank/README.md) | [#182](https://github.com/zhenhuang12/AKLR/pull/182) |
| Write a plugin patch for a reviewed question and judge it on CPU | [Patch chain](harness/automations/shepherd/scripts/discover/patch/README.md) | [#192](https://github.com/zhenhuang12/AKLR/pull/192) |
| Measure points that only lack a measurement | [Supplement](harness/automations/shepherd/scripts/discover/supplement/README.md) | [#194](https://github.com/zhenhuang12/AKLR/pull/194) |
| Verify candidate routes before timing a change | [Two-version workload measurement](benchmarks/workload/measure.py) | [#180](https://github.com/zhenhuang12/AKLR/pull/180) |
| Run discovery and report the outcome on an Issue | [Offline demo and workflow setup](harness/automations/shepherd/scripts/discover/README.md) | [#188](https://github.com/zhenhuang12/AKLR/pull/188) |
| Rehearse inference workflow commands | [CPU rehearsals](harness/automations/shepherd/REHEARSAL.md) | [#181](https://github.com/zhenhuang12/AKLR/pull/181) |

The ranking input is an evidence pack and reviewed questions. The diagnosis checker consumes
`hotspots.json` and its own answers. They are separate formats. Issue rehearsals are opt-in and
only become active when installed on the default branch with the documented configuration.

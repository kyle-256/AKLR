# From a server's raw outputs to evidence

Readers and samplers for the numbers that go into `evidence.json` ([../CONTRACT.md](../CONTRACT.md)). Putting the rows of
all arms together into one `evidence.json` is done by the program that runs the experiment; it is not part of this
directory. These tools have been run on saved outputs and stand-ins; on a GPU only as far as a run record says.

| File | What it does |
|---|---|
| `rows.py` | `row(raw_dir, meta)`: one run's raw folder to one row; `route_key(contract, scenario, point)`, the key `expected_calls` uses |
| `static_lost.py` | without cards, compares two trees and their measurements: the rows where the reference qualified and the candidate does not |
| `symbols.py` | kernel names as a trace shows them, read from a schema's sources |
| `live_symbols/sitecustomize.py` | reads the names of compiled kernels inside a serving process |
| `mem_sample.py` | a separate process reading each card's peak memory from sysfs: `--out m.json [--cards 0,1] [--interval 3]`, stop with SIGTERM |
| `gsm8k_score.py` | scores a running server with the repository's GSM8K suite: `setup` once, then `score` |
| `trace_window.py` | opens one profiler window on a server under load (SGLang needs `--admin-api-key` and `SGLANG_TORCH_PROFILER_DIR`) |
| `test_evidence.py` | tests without cards: `python3 -B test_evidence.py <AKLR checkout>` |
| `test_symbols.py` | `python3 -B test_symbols.py <AKLR checkout>` |
| `test_live_symbols.py` | `python3 -B test_live_symbols.py <AKLR checkout>`, needs FlyDSL, triton and torch |

## A job's raw folder

`job.json {id, op: serve|quality|trace, began, ended, cards, host, tree, measured, ground, conc, n_ranks, requests_asked,
capture_sizes?}` plus the job's own files: `client_c<concurrency>_r<i>.json`, `spec_c<concurrency>.json` (optional),
`server.log`, `memory.json`, `accuracy.json`, `trace/*.json.gz`.

## Row counts

`routes` carries the integer row count an op received; `kernel_counts` groups a step's tokens by capture size. The judge
compares them as JSON, so a string never equals an integer.

| Step | `kernel_counts.rows` | Conversion |
|---|---|---|
| any vLLM step | integer (with speculation: batch × (1 + draft length)) | none |
| SGLang steps annotated with `toks=` (EXTEND and the like) | integer | none |
| SGLang DECODE without speculation | integer (one token per request: rows = bs, then up to the capture size) | done by `trace_count.py` |
| SGLang VERIFY | string `"VERIFY bs=16"` | rows = bs × `tokens_per_request` |
| SGLang DRAFT | string `"DRAFT bs=16"` | **cannot be converted**: the row count follows the draft model's own shape |

`tokens_per_request` comes from the flags of the recipe's `launch.command` (per concurrency point where a recipe has
points):

| Framework / algorithm | `tokens_per_request` |
|---|---|
| vLLM, any algorithm | `num_speculative_tokens` in `--speculative-config`, plus 1 |
| SGLang DFLASH | `--speculative-dflash-block-size`, else `--speculative-num-draft-tokens` |
| SGLang DSPARK | `--speculative-dspark-block-size` plus 1 |
| SGLang EAGLE (topk 1) / NEXTN / MTP | `--speculative-num-steps` plus 1 |
| no `--speculative-*` flag | not speculative: a DECODE step is 1 |

With adaptive speculation the number changes from step to step and this table does not apply. `bs` is the padded one: the
step name carries the real batch and the op in the graph receives the batch padded to a capture size; `trace_count.py
--capture-sizes` folds `bs` accordingly.

## Kernel names (`symbols.py`)

`kernel_symbols(schema, rows=None) -> list[str]`: the kernels this call **certainly** launches; `[]` when that cannot be
read, never a guess. `explain(schema, rows)` also gives `maybe` (launched conditionally), `patterns` (names with a part that
cannot be worked out) and `notes`.

    python3 -I symbols.py <schema.json> [rows]
    python3 -I symbols.py --tree <tree> <schema.json | contract | route name> [--rows N ...] [--aiter <aiter package dir>]

The host code is walked with the schema's fixed axes, attributes and operand shapes; nothing is run or compiled. FlyDSL
and Triton names can often be read this way. HIP kernels show in a trace as whole demangled signatures and HSACO symbols
come with the code object, so no exact name is given for either.

## Where static reading fails: ask the running server (`live_symbols/`)

    PYTHONPATH=<this directory>/live_symbols:...  AKLR_SYMBOLS_OUT=<dir>   # in the candidate arm's server environment
    touch <dir>/dump                                     # after warm-up and load, outside the timed window
    python3 -I live_symbols/sitecustomize.py <dir>       # {schema file: [kernel names]}

Each process writes `<pid>.json`. A kernel is attributed by the name AKLR imports it under, which carries a digest of its
source; no call is wrapped and nothing is added to the launch path.

- Load it on the traced run only, never on a timed arm: it adds a thread per process and scans memory when asked.
- It says a kernel was **compiled**, not that it **ran**: a hit still needs the name and its count in the trace.
- HIP and HSACO kernels cannot be read.
- Schemas of one contract often share a kernel name, and some names equal AITER's: a name then shows the family ran, not
  which one.

## Conventions

- `op` = `contract|scenario`. The scenario is the schema's name with the shapes the model fixes; quantities that move with
  traffic (request count, bank rows, per-card widths) stay out of the key.
- `rows` is the step's row count, an integer.
- `metrics[concurrency]` = the median over repeats of `throughput` (total tokens/s), `output_tps`, `p90_step_ms` (p90 TPOT)
  and `ttft_ms` (median TTFT).
- Accuracy is a score from 0 to 1, and `accuracy.rule.max_drop` is written the same way. A run that did not answer every
  question has no score, only an error.
- Memory is the maximum of the arm's per-card peaks (MiB).
- What is missing has no key.
- Wiring records: when a log has a line that cannot be parsed whole, or a process cannot be placed on a card, none are
  written (a part would read as lost cards).

# Judging contract, rules v2.4

The judge takes what was planned and what was measured and gives a verdict. These are the files between the program that
runs an experiment (not part of this directory) and the judge.

## Three files

### `plan.json`, written before anything runs

`min_gain`, `pairs`, the guards, accuracy and memory must be taken as they are from the sealed request. The program that
writes the plan answers for that; the judge cannot check it.

- `rules_version` (`"v2.4"`; plans from v2.1 on are read as well), `id`, `point{model, framework, gpus, concurrency,
  workload}`, `purpose`: `candidate` | `final` | `bench` (`bench` is a one-kernel bench: no hit is looked for, and it
  **can never be kept**).
- `arms`: `{name: {tree, measured, role: best|candidate|combo|without|start|intact|native, changes[]}}`
- `compare`: `[{candidate, against}]`; `pairs`: the number of pairs, set beforehand; `spec_decode`: whether decoding is
  speculative.
- `objective{metric, at, direction, min_gain, min_gain_equalized?}` (the last one is a separate bar for the figure at equal
  acceptance length; without it `min_gain` is used); `guards`: `[{metric, at, direction, max_regression}]`
- `expected_calls`: `[{id, arm, op, rows, kernel, displaces[], phase, per_step, allow_fallback[]}]`
- `accuracy{suite, rule}`; `memory{max_regression_mib}`

### `evidence.json`, raw quantities only

No conclusions. What was not measured is not written; **0 or 1 are never put in its place**.

- `runs`: `[{run_id, arm, tree, measured, block, position, started_at, ended_at, cards[], env_hash, workload_hash,
  requests, errors, metrics{}, accept_len}]`
  - `metrics` is nested by concurrency: `{"16": {"output_tps": 123}}`. The plan's `at` is the same string (`"16"`, not
    `"c16"`, and no flat `name@c16` keys).
  - `tree` and `measured` are required: not equal to the plan's is `invalid`, left out is `missing:tree`.
- `n_ranks`; `routes`: `[{arm, rank, op, rows, served, reason}]`
- `kernel_counts`: `[{arm, rank, phase, rows, kernel, calls, steps, graph_launches_without_kernels}]`
  - Counts are grouped by `rows`, not only averaged per step: within one run some steps may not take a kernel.
  - A count of zero is written as `calls: 0` (every card and arm, the reference arm and the native kernels in `displaces`
    included). No row is `missing:hit`.
  - A row whose `graph_launches_without_kernels` is above 0 **or absent** counts as not counted (`missing:hit`), zero or
    not: with records lost, too few calls and too large a difference can both be artefacts. The server of a traced run is
    started with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`; a trace that still lost records is taken again.
- `accuracy{arm: [scores]}`; `memory{arm: [peak MiB]}`; `sources`: `[paths of the raw files]`
  - **Completeness is answered for by whoever assembles the evidence; the judge cannot check it.** Every timed run and
    every card has its memory peak and its wiring records. Where one run or one card lacks them, the arm's `memory`, or its
    `routes`, is not written at all: other runs or cards do not stand in. (Leaving out the memory of the one run over the
    line turns a revert into a keep.)

### `verdict.json`

- `verdict`: `keep` | `revert` | `inconclusive` | `invalid`; `final_class` (only for a final): `recovered` | `new_gain` |
  `no_gain` | `insufficient`
- `reasons[]` (codes), `numbers{}`, `lost_coverage[]`, `rules_version`, `plan_sha256`, `evidence_sha256`

## Order of judging (the first that applies stops)

1. **invalid**: the arms' environment or load differ; a tree does not match; a request failed; a whole batch has
   `no_schema`; a call in `expected_calls` happened zero times; a card's record is missing; the log says a kernel serves
   and `kernel_counts` says zero; a fallback nobody agreed to.
   - A row in `expected_calls` whose fallback reason is not in `allow_fallback` is invalid. **A call without a `kernel`
     field is checked too**; without a kernel name the hit cannot be shown, and `missing:hit` is noted as well.
   - Another row that served before: with reason `not_qualified` (not faster once measured again) it is only listed in
     `lost_coverage` and judging goes on; any other reason means something else was broken, invalid.
2. **revert**: a guard, accuracy or memory has its numbers and does not pass.
3. A **hit, the number of pairs or the order** has no number or was not done: **inconclusive** (`missing:hit`,
   `pairs_short`, `order_not_mixed`). The order is read from `started_at`; where it disagrees with `position` the reason is
   `order_not_executed`, also inconclusive. Pairs run beyond the number set are not counted.
4. **No gain**, the upper bound below `min_gain`: **revert**. **This holds even with accuracy, memory or guard numbers
   missing**: a missing number stops a keep, not a revert.
5. Accuracy, memory or a guard without numbers, or its section absent from the plan: **inconclusive** (`missing:<item>`).
   Leaving it out does not skip it.
6. Lower bound above 0 and estimate at or above `min_gain`: **keep**; anything else: **inconclusive**.

- Speculative decoding: two figures, raw and at equal acceptance length. Keep only when both pass, revert only when both
  clearly fail, else inconclusive. No `accept_len` is `missing:accept_len`.
- `expected_calls.kernel` is taken by a program from the candidate tree's own schema, not from a hand-written table. Where
  `per_step` cannot be predicted it may be **left out**: the new kernel must then run at least once on every step of that
  row count on every card, the same number of times on each card, and zero times in the reference arm; the verdict notes
  `per_step_not_predicted`.
- `expected_calls` may carry `count_rows` with `tokens_per_request`: wiring records have integer row counts while a
  speculative step in an SGLang trace is named like `"VERIFY bs=16"`. `rows` is looked up in the wiring records,
  `count_rows` only in `kernel_counts`. With `count_rows` `"VERIFY bs=N"` or `"DRAFT bs=N"`, `rows` must equal N ×
  `tokens_per_request`; otherwise, or without the latter, `missing:hit`.
- `per_step` is how many more calls a step has than in the reference arm. Writing 0 means a trace cannot show the change (a
  kernel ported under the same name, a change of order only). **A log line does not stand in**: it is `missing:hit`, and a
  keep needs something a trace can tell apart first.
- Accuracy: `accuracy.rule = {"max_drop": x}`. The base is the `native` arm (the framework without AKLR), or the reference
  arm where there is none, with at least two scores. A plan with a `native` arm lists it in `arms` and puts its scores in
  `evidence.accuracy`; they may be reused across batches and need no `runs`. A base whose own range is above x is
  `quality_unknown`: no number, not a failure.
- Order on the cards: a pair uses one set of cards, the two arms one after the other; pairs may run side by side on
  different cards.
  - **Rule**: in each comparison the number of pairs where the candidate ran first and where the reference ran first differ
    by at most 1, else `order_not_mixed`, inconclusive. Neighbouring pairs need not alternate; ABBA-BAAB is balanced.
  - **For `purpose: bench` only**: two arms taking turns round by round in one job, both runs carrying the same `job_id` and
    the same `alternated_reps` (at least 10), count as balanced; start and end times are not needed and the overlap is not
    one. `candidate` and `final` plans with these fields are held to their times as usual.
  - With three or more arms, blocks alternating forward and reverse order (ABC, CBA, ABC, ...) satisfy this; a rotation
    (ABC, BCA, CAB) usually does not.
  - The two arms of a pair on different sets of cards are accepted only when each arm changed cards between pairs, else
    `cards_not_mixed`, inconclusive.
  - Two pairs overlapping in time are `blocks_interleaved`, inconclusive, only when they shared a card.
- `lost_coverage` is listed however large the gain. A reference arm other than `native` needs wiring records for every
  card; without them lost coverage cannot be seen: `missing:coverage`, inconclusive.
  - Only row counts **both arms reached** are compared. Row counts the reference served and the candidate run did not reach
    (traffic differs from run to run) go to `unseen_rows` and do not block the verdict.
  - An `op` the reference served, with **no record at all** at those row counts in the candidate arm (records only at other
    row counts count as none): `missing:coverage`, inconclusive.
  - A row count the candidate's `kernel_counts` shows as run (`steps > 0`) with no wiring record for it is not "not
    reached": `missing:coverage`. The wiring log of the traced server is therefore merged into `routes` too.
  - Rows in `expected_calls` get none of this leeway: not reached is no number.
  - `evidence.static_lost` (optional): without cards, the two trees and their measurements are compared and the rows are
    listed where the reference qualified and the candidate does not. They are merged into `lost_coverage`. Without this
    entry, a non-empty `unseen_rows` is noted `unseen_not_checked`, a note and not a block.
- Judging is a pure computation: no clock, no network, the same input always gives the same output.

## A final with two comparisons

- `verdict` looks only at the candidate against `start`; the candidate against `intact` only sets `final_class`.
- Hits and `per_step` are checked against `start` only. Against `intact` there are naturally no additional calls; that does
  not make the verdict invalid or unknown.
- Environment, load, trees, failed requests and order are checked for both.
- Against `intact` the candidate is the very arm being judged; without it the class is `insufficient`
  (`intact_incomplete`). Another arm does not stand in.

## The four classes of a final

- `new_gain`: all the evidence is there, and against the `intact` arm the lower bound is above `min_gain`.
- `recovered`: kept against the `start` arm, and against the `intact` arm the whole interval lies within ±`min_gain`. An
  interval that merely contains 0 is not enough; a wide one contains anything.
- `no_gain`: against the `start` arm the upper bound is below `min_gain`.
- `null`: the plan has no `intact` arm, noted `no_intact_arm`. Only `verdict` is read; whether the gain is recovered or new
  takes a separate run.
- `insufficient`: everything else, with a reason (`partial_recovery` when only part of it came back).

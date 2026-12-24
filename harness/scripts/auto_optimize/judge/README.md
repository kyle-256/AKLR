# The judge (contract rules v2.4)

```
python3 -I judge.py plan.json evidence.json > verdict.json
```

Standard library only; it reads no clock, network or environment, and the same two files give the same bytes. It reads plans
with `rules_version` v2.1 to v2.4 and writes v2.4 in the verdict. Exit 0 means a verdict was written (any of the four).
**Without a verdict (non-zero exit or an exception) the caller treats the case as not passed.** The files are described in
[../CONTRACT.md](../CONTRACT.md).

## verdict.json

| Field | Content |
|---|---|
| `verdict` | `keep` / `revert` / `inconclusive` / `invalid` |
| `final_class` | finals only: `recovered` / `new_gain` / `no_gain` / `insufficient` / `null` (the plan has no intact arm) |
| `reasons` | the codes that decided the verdict (tables below) |
| `numbers.comparisons` | per comparison: the gain and its one-sided 95% bounds (`raw` / `equalized`), guards, accuracy, memory difference |
| `numbers.details` | **every** finding, one sentence each, including those that did not get to decide; read this to see what else is missing |
| `lost_coverage` | rows that served before and fell back to native in the candidate arm (those from `evidence.static_lost` carry `"source": "static"`) |
| `unseen_rows` | row counts the reference served that the candidate's traffic did not reach this time; not compared, not blocking. A row count with `steps > 0` in the candidate's `kernel_counts` is not "unreached" |
| `notes` | notes that do not block: `per_step_not_predicted` (a call gives no per-step count, judged by item 9 below); `unseen_not_checked` (unreached rows and no `static_lost` to check them statically); `count_rows_mapped` (a call is counted by step name, item 11) |
| `plan_sha256` / `evidence_sha256` | digests of the input files as read |

## Order

`invalid` → `revert` (a guard, accuracy or memory has numbers and fails) → `inconclusive` (hit, number of pairs, order or the
identity of a run is missing or not done) → `revert` (no gain) → `inconclusive` (guard, accuracy or memory without numbers) →
`keep` when the gain passes, else `inconclusive`. Where judging stops at the hit and the like, missing accuracy, memory and
guards are listed in `reasons` as well.

## Reason codes

### invalid: the evidence does not speak of the experiment in the plan

| Code | Meaning |
|---|---|
| `bad_input` | a file is not strict JSON (NaN and repeated keys included), or a field has the wrong type or shape; the detail says which |
| `rules_version_mismatch` | the plan was written for another rules version |
| `env_differs` / `workload_differs` / `load_differs` | `env_hash` / `workload_hash` / `requests` of compared runs differ |
| `tree_mismatch` / `measured_mismatch` | a run's tree or measurements are not the plan's for that arm |
| `failed_requests` / `no_requests` | a request failed / none was sent |
| `cards_wrong_count` | the number of cards of a run is not `point.gpus` |
| `duplicate_run` | the same arm twice in a block |
| `duplicate_record` | two rows with one key in `routes` or `kernel_counts` |
| `missing_rank` | a record exists on some cards only, or `n_ranks` is not `point.gpus` |
| `unexpected_fallback` | a row in `expected_calls` fell back for a reason not in `allow_fallback` (calls without a kernel name are checked too) |
| `broke_other_rows` | another row that served before fell back to native (reached by both arms, or listed in `static_lost`), for a reason other than `not_qualified` |
| `no_schema_all` | the expected rows are `no_schema` across the whole batch |
| `served_not_run` | the log says it serves and the new kernel ran zero times in the trace |
| `zero_calls` | an expected call happened zero times (with no log of serving either) |
| `count_mismatch` | the additional calls per step over the reference arm are not `per_step` |
| `native_not_displaced` | a native kernel in `displaces` did not run less than in the reference arm |

### revert

| Code | Meaning |
|---|---|
| `guard_failed:<metric@concurrency>` | the paired geometric mean of a guard is worse by more than `max_regression` (equal to it is not over) |
| `accuracy_failed` | the candidate's mean score is below the base's by more than `max_drop` |
| `memory_failed` | the candidate's peak is above the reference's by more than `max_regression_mib` |
| `gain_below_min` | the upper bound of the gain is below `min_gain` (speculative decoding: both raw and equalized) |

### inconclusive: something missing or not done (blocks a keep, and a "no gain" revert)

| Code | Meaning |
|---|---|
| `missing:hit` | the hit cannot be shown: no count rows or wiring rows, no kernel name or phase, `count_rows` does not give `rows`, `per_step` is 0, without `per_step` the rule below does not hold, a count row used lost graph kernels (`graph_launches_without_kernels` > 0) or does not say how many, no `n_ranks`, or not one call of the candidate arm was verified |
| `missing:coverage` | lost coverage cannot be seen: an op the reference served has no wiring record at all in the candidate arm at the row counts it served (records at other row counts do not count); a row count the reference served that the candidate's `kernel_counts` shows as run (`steps > 0`) has no wiring record; a row in `expected_calls` served in the reference has no record in the candidate; the reference arm (other than native) has no wiring records, or a row lacks a card |
| `missing:runs` | an arm has no run |
| `missing:env` / `missing:workload` / `missing:requests` / `missing:errors` / `missing:cards` / `missing:gpus` | a run or the plan lacks this |
| `missing:tree` | a run or the plan gives no `tree` or `measured` |
| `missing:objective` | the objective metric is absent or ≤ 0 (a placeholder) |
| `missing:accept_len` | speculative decoding without an acceptance length |
| `missing:order` | a time stamp is missing or unreadable, a duration is not positive, zoned and unzoned times are mixed, or `position` is missing |
| `order_not_executed` | `position` and `started_at` disagree, or the two arms of a pair started at the same instant |
| `order_not_mixed` | the pairs where the candidate ran first and where the reference ran first differ by more than 1 |
| `runs_overlap` | two runs held the same card at once |
| `blocks_interleaved` | two pairs overlap in time and shared a card |
| `cards_not_mixed` | the arms of a pair are on different cards and one arm never changed cards between pairs |
| `pairs_short` | fewer valid pairs than `pairs`, or fewer than 2 (no interval) |
| `pairs_exceed` | more pairs than `pairs` |
| `unpaired_run` | a run has no partner in its block |

### inconclusive: a guard, accuracy or memory without numbers (blocks a keep only)

| Code | Meaning |
|---|---|
| `missing:guard` | the plan has no guard at all |
| `missing:guard:<metric@concurrency>` | too few paired numbers for this guard |
| `missing:accuracy` | the plan has no accuracy section; the candidate has no score or the base fewer than 2; the scores are placeholders (all 1 for the candidate, or all 0 / 1 on both sides) |
| `quality_unknown` | the base's own range is above `max_drop`: this ruler cannot tell |
| `missing:memory` | the plan has no memory section, or an arm has no reading above 0 |

### The rest

| Code | Meaning |
|---|---|
| `gain_passed` | keep: lower bound above 0, estimate at or above `min_gain`, everything else present and passing |
| `gain_unclear` | the evidence is complete and the interval is neither over the bar nor wholly under it |
| `raw_equalized_disagree` | the raw figure and the one at equal acceptance length conclude differently |
| `bench_never_keeps` | `purpose=bench`: never kept, however good the figures |

### Finals only (listed in `reasons` beside the codes above)

| Code | `final_class` | Meaning |
|---|---|---|
| `no_intact_arm` | `null` | the plan has no intact arm; only `verdict` is read |
| `intact_incomplete` | `insufficient` | the comparison with the intact tree could not be made (no runs, too few pairs, ...) |
| `partial_recovery` | `insufficient` | kept against the start, but the upper bound against the intact tree is below 0 |
| `intact_unclear` | `insufficient` | the interval against the intact tree is too wide to call it above or level |

## Choices the contract does not spell out

1. Gain: paired log ratios by block, one-sided 95% t (degrees of freedom = pairs − 1); the direction is folded in so that
   above 0 means the candidate is better.
2. Call counts are compared exactly, as fractions, with no tolerance.
3. With several comparisons of one candidate arm, hits and lost coverage are read against the first reference that is not
   `intact` (the `start` arm in a final).
4. Guards look at the point estimate, not the interval. Memory is each arm's maximum.
5. A metric or memory reading of 0 or less counts as not measured.
6. Rows of `static_lost` are judged by the rule used at run time (a reason other than `not_qualified` is breaking something
   else; rows in `expected_calls` go by `allow_fallback`); only entries of the candidate arm being judged are read.
7. One-kernel bench (`bench`): when both runs of a pair carry the same non-empty `job_id` and the same integer
   `alternated_reps` of at least 10, start and end times, `position` and overlap are not checked; in `candidate` and `final`
   plans those fields are ignored.
8. The ends of a final's `recovered` interval are included; the equalized figure uses `min_gain_equalized` in `final_class`
   too.
9. Without `per_step` only totals can be read: a hit is `calls ≥ steps` on every card, the same on every card, and zero in
   the reference arm; zero calls stay `invalid`. Totals alone cannot prove "on every step".
10. "This row count did run" matches `kernel_counts` by the row value alone, whatever the phase (`routes` has no phase). Where
    a prefill token count and a decode batch size collide this errs on the side of `inconclusive`, never of keep.
11. `expected_calls` may carry `count_rows` + `tokens_per_request` (speculative SGLang steps): `rows` still looks up the
    wiring, `count_rows` only `kernel_counts`. Only `"VERIFY bs=N"` / `"DRAFT bs=N"` with `rows` = N × `tokens_per_request`
    are accepted; anything else (no `tokens_per_request`, an integer, another step name) is `missing:hit` and the counts are
    not read.

## Tests and mutation check

```
python3 -I test_judge.py          # one clean keep, then one change per rule
python3 -I mutate.py              # breaks judge.py one place at a time and sees whether the tests notice
python3 -I judge.py P E > D/X.json; python3 -I adversarial/check.py D   # the adversarial inputs
```

`mutate.py` removes each recorded finding and each input check, flips each comparison and moves boundaries, swaps `and` /
`or` and drops `not`. What the tests cannot catch is listed in its `EQUIVALENT` table, each with why it changes no verdict.

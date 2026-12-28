# The card check

What a change still has to show on a card after it passed the checks without one: that the sample's own server starts
with it and reaches AKLR through it, that with AKLR handing every call back it computes what the engine computes without
it, and that where a kernel serves, no error of it is above the engine's own.

Two kinds of change are checked, together on one server or each alone:

- a patch of the plugins that `../patch/` wrote and checked;
- schema files with their measurements, and no change of code, that `../supplement/measure.py` suggested.

```bash
# before a card is asked for
python3 -I plan.py --tree AKLR --reviewed FILE --out PLAN --chain OUT \
    --schemas MEASURED --site CONTRACT=module.Class.method      # either of --chain and --schemas, or both
# on the machine, with the cards the sample's server takes and nothing else visible
python3 job.py --plan PLAN --tree AKLR --weights DIR --out RUNS [--deadline SECONDS]
```

`job.py` runs `serve.py` once a server, `shadow.py` on what arm S saved and `judge.py`; each also runs on its own. It
exits 0 when every question that got a card ended wired, alone and together; 1 when one did not; 2 when there is no
verdict.

## What gets a card

`plan.py` refuses a question unless all of these hold; what was not found counts against it.

A patch:

- changes `aklr/plugins/` and `tests/` alone, and makes no link, rename or copy;
- was found "taken" without a card with its numbers matching, or the check decided nothing about it and a review record
  of it says so (below); one found "not_taken" never gets a card;
- carries no number of its own where the engine has one of the call's, and neither does the question;
- passed its tests, with no test double that nothing held to the op's contract.

Schema files:

- are ones `measure.py` suggested, under `accepted/`, and schema files of a plugin;
- differ from a file the tree already has in their measurements alone;
- belong to a contract whose function `--site` names.

Every patch and every schema file needs its sha256 in the reviewer's list. The server is the one the handed-over
questions name, or that of `--server`, a `case.json` of the sample; there is one sample a plan. The requests, the sizes,
every setting and the thresholds are written into the plan, which is not changed once a server ran.

### A patch the check without a card decided nothing about

The check can end "undecided" because of where it ran and not because of the patch. A person who read the patch may
record that, one JSON file a record, and pass it with `--review-record FILE`:

```json
{"patch_sha256": "<sha256 of plugin.patch>", "reviewer": "<who>", "conclusion": "verify_on_card",
 "cause": "check_environment", "why": "<why nothing could be decided without a card>"}
```

All five are needed. Any other conclusion or cause keeps the patch off the card, and so does a record of another sha256:
a patch changed by a byte is reviewed again. A record stands for the check alone: "not_taken", numbers that differ,
constants, tests and the reviewer's list count as without it. `plan.json` and `judge.json` carry the record with what the
check itself said, and the outcome says that the question was undecided without a card and went on one by that review.

## The servers

Changes that can share a server do. Where one shares a server with another, it also has a group of its own, and
`job.py` runs those only when the shared server does not pass every question: what one change breaks is not held against
the other, and each question says how it ended alone (`outcome`) and together (`together`).

Each group is served by the sample's launch line:

| Arm | Change | CUDA graphs | The group's contracts | Requests | What it shows |
| --- | --- | --- | --- | --- | --- |
| P | yes | as sampled | on | one by one, then all at once | the server starts; each route is reached and asks AKLR |
| N | no | off | `AKLR_DISABLE` | one by one, twice | what the engine computes, and whether it is the same twice |
| F | yes | off | `AKLR_DISABLE` | one by one | the patched functions return what N's did (only where there is a patch) |
| S | yes | off | handed back, but in a compared call | one by one, then all at once | the numbers (only where a kernel served in P) |

`probe/card_probe.py` is loaded into the server's processes. It wraps the sampled functions and AKLR's dispatcher after
the plugins' hooks were applied, and writes down what was asked and, in N and F, a digest of each call's tensors and
results.

The requests are the same for every server: prompts of words, one of token ids for each size of the schema files' rows
(and of `--tokens`), since a kernel is served at its listed sizes alone, and a load sent all at once.

## The numbers

In arm S some calls run twice, counted apart for each request, function and set of input shapes: the first such call
always does, and after it one in `--every` (7), `--compared` (6) of them at the most, while the process has compared
fewer than 96 beyond the first ones. The judging is by request, so no request is left without a shape it ran. A model
calls such a function once a layer with the same shapes, so the first calls alone would be its first layers, and a step
that shares no factor with the number of layers reaches others. Such a call runs with AKLR serving the contract under
test, then with it handed back. The engine gets the second result, and every other call of the group's contracts is
handed back too, so the server has to answer as N did. Which calls run twice depends on the request, shapes and order
alone, which the ranks of a model share.

`shadow.py` judges the saved calls on the card afterwards. First, of every compared call, what the function returned
with AKLR serving is held to what it returned without: the relative L2 of a floating tensor and the share of differing
elements of any other may be no more than the plan's `glue` (`plan.py --glue`, 0.1). A route that drops or adds a step
after the op shows there and nowhere else. Then the numbers, against the contract's reference:

- **The engine's side** is what the sampled function returned without AKLR, where the function returns the op's outputs.
  Where it does more (a sum over the ranks after the op, more layers), the contract's Baseline runs on the same inputs
  and is the engine's side. The Baseline stands for the engine only where it is shown to run what the sample ran: of
  schema files `measure.py` showed it on a card, of a patch `../patch/baseline_check.py` is asked on the first such call.
- Errors are pooled over all compared calls, every metric of every output, with no margin. Above the engine's in every
  request is `failed`; above it in the sum but not in every request is noise, and `undecided`.
- Every compared call is also held to the contract's error bound.
- Of schema files, only the calls those files served are judged.

## What `judge.py` says

| Outcome | Meaning |
| --- | --- |
| `refused` | `plan.py` kept it off the card; why is listed |
| `failed` | the server did not start or answer, the route raised or never asked its contract, an output differs, or a kernel is less exact |
| `undecided` | nothing decides it: no call, the engine differs from itself, the new files served nothing, or nothing could be compared |
| `wired_native` | a patch is wired, and AKLR handed every call back (no kernel there yet) |
| `wired_numbers_unchecked` | wired, and a kernel served, but arm S did not run |
| `wired_served` | wired, a kernel served, and no error of it is above the engine's |

## Limits

- "Bit for bit" covers the calls the requests made, up to the plan's limit for each function and request. A function
  whose work is all in place returns no tensor; then only the answers' text is compared, and that is `undecided`.
- Where a function does more than the op, the engine's op is not observed but replayed by the Baseline, which
  `baseline_check.py` holds to the sample by the operators it launches, not by their results.
- `glue` catches a route that does other than the engine around the op, not a small error: that is the numbers' to
  judge. Implementations that differ by more than it on their own, as 4-bit activations do, need it raised.
- A collective contract's numbers are not compared.
- What the service gains takes a timed comparison of the service with and without the change, which this does not do.
- The calls of arm S are saved under `RUNS`, a large tensor once by its content: the weights of each compared layer.
  `RUNS` needs that much disk, and the reference memory on the card.
- `shadow.py` pools errors with `../supplement/compare.py`, the same as the schema files were measured with.

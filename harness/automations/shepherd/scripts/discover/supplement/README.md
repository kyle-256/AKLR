# Supplement missing measurements

Some calls stay native only because no schema holds a measured point for them. This lists such points from a sample,
measures them on one GPU and writes the schema files that may be suggested. Nothing is written into the AKLR tree, and
nothing here says what a service gains.

```bash
# off the card: what only lacks a measurement. --records takes AKLR's call records (AKLR_EXPORT=1)
python3 candidates.py --tree AKLR --out LIST --records EXPORT_DIR \
    --reviewed run/prefill/reviewed.json=PACK/prefill/evidence --evidence PACK/prefill/evidence
# only for a call site whose launches the sample names no operator for
python3 launches.py TRACE.json.gz... --at KERNEL_NAME_PART --before 1 --after 3 \
    --contract ID --axes '{"n_tokens": 64}' --out SITE.json
python3 measure.py freeze --list LIST/measure.json --tree AKLR --out PLAN [--launches SITE.json]...
# as root, with the serving image unpacked below DIR: does each Baseline run what the sample ran
python3 -I native_check.py --plan PLAN --tree AKLR --image DIR --out CHECK.log [--env NAME=VALUE]...
# prints the freeze number; --image is what the card has to run
python3 measure.py seal --plan PLAN --native CHECK.log --tree AKLR --image REF@sha256:HEX
# on the card, a machine of that image
python3 measure.py run --plan PLAN --tree AKLR --image REF@sha256:HEX --out RUN --device 0
```

`candidates.py` reads the tree with the checker of [discover/campaign/check](https://github.com/zhenhuang12/AKLR/pull/185)
and says so where the checkout does not have it. The other programs need only `discover/patch`.

## Where a point comes from

| Source | Gives the key | Notes |
|---|---|---|
| AKLR's call records | exactly | the serving process runs with `AKLR_EXPORT=1` and `AKLR_EXPORT_DIR` |
| points of a checked question | exactly | only where a route already asks about the call |
| a pack's route records | no | their fallbacks for a missing point are counted, not measured |

## What is listed

- **measure**: a compiled kernel sits at the point and is not measured.
- **try**: no kernel sits at the point, and a neighbouring one may serve it: same contract, attributes and layout,
  and either
  - the same constant axes and passing near these sizes (within a factor of 2 per variable axis), or one input dtype
    apart and passing at these sizes: all of them;
  - the same dtypes, other constant axes, no code that writes its own value of them, and passing near these sizes:
    ranked by how far the sizes are in doublings, less the doublings of speed the kernel was measured to give at the
    nearest ones. `--neighbours` of them (3; `neighbours` in the flow's runner configuration) are measured. A few more
    are listed behind them and take the place of one that is not.

A checked question stands for every call its hot spots hold: each shape the sample called the contract with, in the
same place of the same operator, is a point of its own. A point's scalars are those its calls passed, as recorded with
their arguments. Where the sample does not give one of them as one value the point is `unkeyed` and says which: the
contract's default stands in for none.

A point that needs a kernel written (none is near, or the one there is too slow) carries `target`, what a writer of one
starts from: the error bounds the contract holds each output to, what the sample launched there with which scalars and
how long a launch and a step it took, the bytes any kernel has to read and write, and the tree's nearest kernels, each
with what keeps it from serving. The triage of the flow keeps these points in `<candidate>.kernels.json`.

## The kernel has to replace what the sample ran

A kernel as accurate as another implementation may be less accurate than the engine's, so an entry is measured only
where the contract's Baseline is shown to run what the sample ran, first without a card and again on it.

| The check says | When | Measured |
|---|---|---|
| `same` | the Baseline runs the operators of the sample's launches | yes |
| `same_by_kernels` | the sample names no operator for some launches, or the Baseline cannot run without a card, and a graph capture of the Baseline on the card records the call site's kernels: the same names, grids and blocks, as many, in the same order | yes |
| `differs` | it runs other operators | no |
| `unchecked` | neither could be shown | no |

For `same_by_kernels` the sample's launches have to be given (`--launches`, written by `launches.py` from the sample's
traces). Only the launches between the capture's begin and end are compared: a profile holds others, such as the two
fills `torch.cuda.graph` makes on entry. Where launches are given they have to match even if the operators do.

`native_check.py` runs the commit of `--tree` in the image, confined as `discover/patch/verify.py` confines a patch,
with no card. It also runs the kernel of each entry taken from another point, on fake tensors with nothing launched:
where the kernel's own code asserts or raises at one of the sizes, and takes a call of a size it passed at, `seal`
leaves the entry out and says the line. Only Triton kernels are tried so. Their launches are compiled as far as the
compiler's front end, so a `static_assert` counts as well; what only a later pass of the compiler refuses shows on the
card. The image has to hold the AITER that the tree's `stack.json` names: another one dispatches otherwise, and the
program stops instead of answering. `--import` names another engine module that binds its GPU names on import.

`seal` records the check's and the matcher's version, the AITER and the commit of `--tree`, and the image. `run`
measures nothing where one of these is another one. It asks the check again on the card before it measures the first
entry: one that is not the same there is not measured and says why, the others are (`RUN/verdicts.json`). The image
cannot be read from inside it, so `--image` is what the machine was asked for, by digest.

## What `run` asks of an entry, in this order

1. On the inputs of the seeds fixed by `freeze`, no error of the kernel against the contract's reference is above the
   native implementation's, for any metric of any output.
2. A kernel taken from a coarser input dtype gives other outputs and errors when that input is rounded to it. A kernel
   taken from another constant axis needs no such proof: at the new size it has to agree with the reference.
3. `python -m aklr validate` passes accuracy and reaches the least speedup at every listed size.

A kernel refused by one of these three still has its errors at every size and its speed taken, so that the result says
how far off it is. `RUN/results.json` holds, for every size, both kernels' errors pooled over the seeds, which is what
is judged, and under `by_seed` those of each seed alone.

`RUN/results.json` has one row for every entry of the plan from the moment the program starts, also where it stops
early. Each result that is not suggested names which way under `failed`: `error`, `speed`, `baseline` (the card does
not find the Baseline the same), `did_not_run` (the kernel raised, crashed, did not end, or a step gave no numbers),
`outrun`, or `not_measured` (nothing was measured of the entry; `why` says what kept it).

The kernel of an entry runs in processes of its own: the one that computes the errors imports none of its code, and the
validation is another one; `--through` gives words to put before each of those commands, to shut them in. A kernel that
faults the card or does not end therefore costs its own entry. Its row then
holds `crash`: the signal or the time limit, the lines of the GPU's runtime and the GPU kernels they name. After a
crash the card has to give a small product right before the next entry is measured; where it does not, the program
stops and every row left says so. The other sizes taken from the same kernel are measured after all others, and every
row of that kernel names under `source_crashed` the schema files that crashed.

The validation measures every row of a file again, so a file under `RUN/accepted` is the frozen one with the
new numbers in the rows whose errors were compared and in no other: what the other rows serve does not change.
A point may have several kernels to try. At each size the fastest of those that pass is the one suggested; one that is
faster at no size fails as `outrun` and keeps its numbers. A suggested result names its file under `accepted`: the path
below `RUN/accepted`, the path in the tree, the digest and the sizes it won, the only rows with new numbers.
`RUN/note.md` says errors and speed apart. The schema files
under `RUN/accepted` go into a change of their own, and a comparison of the service with and without them is still to be
run.

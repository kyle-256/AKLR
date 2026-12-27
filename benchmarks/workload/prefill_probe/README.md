# Captures of the breakable prefill graphs

SGLang traces the capture of its decode graphs (`--enable-profile-cuda-graph`), not that of its breakable prefill
graphs. A replayed kernel runs no Python, so without it a prefill step's graph kernels have no stack and no argument
shapes. `python3 -m workload profile` mounts this probe on the profiled SGLang server, unless `--timing-only` is asked
for. It wraps two classes as they are imported and changes no file of SGLang:

- `PrefillCudaGraphRunner.capture_one_shape`: which bucket is being captured, for the target or the draft model.
- `BreakableCUDAGraphCapture`: a profiler with stacks and shapes around the recording of the bucket's graphs, not
  around the two warm-ups before it.

Which buckets will be replayed is not known at start-up, so every bucket is traced, the largest first. The profiler gets
900 seconds in each process (`PS_PREFILL_CAPTURE_BUDGET_S`); a bucket past that is captured by the engine as ever,
without a trace. The server starts later by the time the traces take. The traces are written to `prefill_capture_raw/`.

After the windows, `../prefill_graphs.py` reads the prefill window's steps: an `EXTEND` step replays the target's graphs
and a `DRAFT` step the draft's, of the smallest bucket that holds its tokens. Each recorded graph of such a bucket that
launched kernels becomes a file in `traces/graph_capture_profile/`:

    PrefillCudaGraphRunner_num_tokens_<bucket>_seg<graph>_rank<rank>.json.gz
    DraftPrefillCudaGraphRunner_num_tokens_<bucket>_seg<graph>_rank<rank>.json.gz

A graph that launched nothing gets no file and is counted. `manifest.json` has the record under
`prefill_graph_captures`: the probe's account of each process, and per rank the steps, the graphs they launched and the
files. The profile fails, with the reason there, when a graph replayed in a prefill step has no capture of the same
kernels: the probe was not loaded, a class it wraps is not there, a replayed bucket was not traced (also for the
budget), or its trace holds another number of recordings than the graphs it recorded. The raw traces of the replayed
buckets are then left in `prefill_capture_raw/`; otherwise that directory is removed.

Only the breakable backend is traced. A prefill step that replays the graphs of another backend fails the profile
unless the engine wrote their captures itself.

The traces hold the engine's source paths and stacks, like every trace of the profile.

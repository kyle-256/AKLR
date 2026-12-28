# Python stacks of the graphs' capture

SGLang traces the capture of its decode graphs (`--enable-profile-cuda-graph` with `SGLANG_GRAPH_BATCH_CAPTURE`) with
Python stacks, one profiler start and stop for each shape. Before torch 2.12, torch's Python tracer sets its hook on
every thread of the process at each of these, by swapping itself into the thread's state, and a server has faulted in
`PyEval_SetProfile` under it while capturing. A capture of many shapes on many ranks starts it hundreds of times.
[pytorch#178551](https://github.com/pytorch/pytorch/pull/178551) removed the swapping: with torch 2.12 or later this
probe can go.

`python3 -m workload profile` mounts it on the profiled SGLang server unless `--timing-only` or `--capture-stacks torch`
is asked for. It changes no file of SGLang: in `runner_backend/capture_profile.py` it replaces the name `profile`, so
that a profiler asked for stacks runs without them and the capturing thread records its own, by `sys.setprofile`
(`ps_stacks.py`), which from CPython 3.12 does not tell of a call of a C function bound to an object, as pybind11's
methods are, only of its return: a `sys.monitoring` callback hears those calls, as torch's tracer does. They are written into the exported trace as the `python_function` events torch's tracer writes, under
the same names, `nn.Module: Class_n` included.

Every rank's process records its own captures. `manifest.json` says under `capture_stacks` how each capture's stacks
were taken, and by process how many and how far off its clocks may be. The profile fails when a rank has no graph
capture, has one the probe says nothing of, or has fewer than another rank.

The prefill probe records the stacks of its traces the same way (`../prefill_probe/README.md`). A file made of one of
those recordings is accounted as the recording is, and none is missing for another rank having it.

A capture that cannot be given its stacks is moved to `traces/capture_stacks_refused/`, out of what readers take, and
with it every other rank's capture of the same graph, so that each graph left has a capture of every process.
`capture_stacks.refused` lists what was moved, with graph, batch and reason; its field `refused` is false for a capture
that only went along (`refused_captures.py`). The profile fails when a window replays the kernels of a moved capture,
when no capture of a kind of graph is left, when a rank had more than 3 refused, or when more than a tenth of one kind's
captures were refused; the files made of one prefill recording count once. Those files are made only of buckets the
prefill window replayed, so a refused prefill recording of such a bucket fails the profile.

What differs from torch's tracer:

- A dispatcher's call of an operator whose implementation is in Python is written, with the Python frames under it;
  torch's tracer writes those frames without the built-in's own.
- A C method that several classes share is named by the object it was called on; torch's names it by the first it saw.
- Of the other threads only the stacks they were in when the recording began are written, not what they called later.
- A frame that was running when the recording began lasts to its end, as torch writes it, also where it returns or
  yields earlier; only the profiler's own frames and the probes' end when they return. A reader that nests a trace's
  operators, annotations and frames by time finds them where torch's tracer would have put them.
- The frames' times are Python's clock, set against the profiler's in two steps. Five marks at each end of a recording,
  each around one operator call that the profiler times, leave them up to `clock_error_ns` apart. A frame can outlast the
  launch it makes by a few hundred ns, so a mistake of that size takes the innermost frames off their launches, or cuts
  the operators that a reader nests with them, and nothing shows it. The calls the thread made settle it: a Python frame
  cannot partly overlap an operator or runtime call, so the frames are moved, by no more than the marks allow, to where
  the fewest do (`clock_shift_ns`; `clock_plateau_ns` is how wide the range of moves that does as well is;
  `calls_crossing` of `calls_checked` still cross there). Where no one move does, the marks' drift is wrong: a drift is
  fitted to stretches of the recording (`clock_shift_drift_ns`). The frames of `<built-in function launch>`, one launch
  each, are a second witness by name.
- A trace is written without stacks when the calls and returns recorded do not leave the frames the thread was in when
  the recording stopped, when more than a few calls cross at every move and drift, when two moves apart do as
  well, when the fitting moves lie beyond the marks' error, when the launches' own frames disagree with the move, or when
  a launch then sits in no recorded frame or in a frame its operator crosses.
- A thread that already has a profile function keeps it: torch takes that capture's stacks, the manifest says why, and
  the function, which torch's tracer would drop, is put back.

The windows' traces (`/start_profile`) are still torch's: a few starts and stops of its tracer remain in every profile.

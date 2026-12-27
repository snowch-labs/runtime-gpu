# The runtime's interface

A course puts `frame.html` in an `iframe` and talks to the frame through these commands. It never
sees Pyodide, the compiler or the simulator. `tests/frame.test.mjs` checks that this page and the
code name the same commands.

| File | What the file does |
|---|---|
| `frame.html`, `frame.mjs` | The page that a course puts in an `iframe`. It starts the worker, saves files and passes requests on |
| `sw.js` | Keeps files in the browser, so that the next visit needs no network |
| `download.mjs` | Fetches one file, with time limits and new tries |
| `worker.mjs` | Python, Numba and the simulator. The compiler runs in a second worker inside this one |
| `execution-trace.mjs`, `launch-observation.mjs`, `peer-transport.mjs` | Helpers that a course's page may import. See "Helpers for a page" |

Every other name in the version folder is internal and may change in any version.

## The frame

The frame tells the course `{type: 'runtime-frame-ready', version}`. The course answers with
`{type: 'connect'}` and one end of a `MessageChannel`. After that it sends `{id, cmd, args}` and gets
`{id, ok: true, result}` or `{id, ok: false, code, error, detail}`. `error` is a sentence for the
learner. Course and frame must have the same origin.

| Command | What the command does |
|---|---|
| `hello` | Gives `runtime`, `version`, `base`, `saved`, `kept`, `storage`, `keep`, `sets` and `features` |
| `start` | Starts the runtime. See "Start". Sends `{id, progress: [n, 100]}` |
| `prepare` | Work ahead while the learner reads. See "Prepare" |
| `run` | Runs one program. See "Run" |
| `stop` | Ends the runtime, a program that runs, or a start that is not done. Saved files stay. The request that was under way fails with `Stopped`. Gives `stopped` |
| `status` | What the site says of this version. `memory` is always `null` |
| `usage` | What is kept, the totals, and other versions of this runtime |
| `estimate` | How much room the browser gives |
| `save` | Saves every file for offline use, or repairs a copy. Needs a click by the learner |
| `verify` | Checks every kept file |
| `remove` | Removes the kept files of this version, or of another one with `version`. Needs a click |
| `keep` | Turns keeping files on or off: `on`. Needs a click |

**Python cannot be interrupted.** So Stop ends the whole runtime, and the next run needs a new
`start`. With kept files that takes a few seconds.

`features` is `numba`, `two-gpus`, `ready`, `trace`, `network`, `memory` and `counts`. Look there before you
use a command, and ignore fields that you do not know: a later version can have more of both.

### Codes

| Code | Meaning |
|---|---|
| `network` | a file did not come after several tries, or twice something else came in its place, such as the sign-in page of a Wi-Fi network. Try again. During `run` the compiler's files are meant, and the runtime goes on |
| `offline-missing` | the same, and the device says that there is no network |
| `memory` | the page ran out of memory. `start` makes a new runtime |
| `compiler` | the compiler stopped, or found no room. The runtime goes on, and the next run tries again |
| `crash` | the simulator or Python broke. `start` makes a new runtime |
| `damaged` | a saved file has other bytes. Save again to repair the copy |
| `withdrawn` | this version may not be used any more |
| `not-started` | no `start` yet, or the runtime has ended |
| `bad-request`, `bad-version`, `unknown` | the page asked for something that is not there |
| `needs-user-action`, `not-hosted`, `no-storage`, `quota`, `removed` | why nothing was saved, or not everything. The last two are in the result of `save` |
| `failed` | the text says why |

**None of these is an error in the learner's program.** A program that fails gives `ok: true`, with
`programError: true` in the `result`.

### Events

Events have no `id`.

| Event | Meaning |
|---|---|
| `{event: 'network', state, path}` | `waiting` when nothing came for 5 seconds or a try failed, and later `ok` |
| `{event: 'compiler', state}` | `starts` when the compiler starts to load, and `ready`, with `ms`, when that is over, also after a failure |
| `{event: 'trace', ...}` | a part of the trace. See `traceId` in `run` |
| `{event: 'crash', code, error, detail}` | a start failed, or the runtime ended by itself |

## Start

| Field | Meaning |
|---|---|
| `compiler` | `'early'`: load the compiler in `prepare` and keep it between runs. `'late'`: load it only when a kernel needs it, and end it after the run. Without this field the frame decides |
| `ready` | ready-made PTX. See "Ready-made PTX" |
| `config` | the course's own wording and names, below |

The frame chooses `late` when the browser says that the device has 4 GB of memory or less, or when
the browser closed the page while the compiler loaded. Then `why` in the result is `small-device`, `closed` or
`closed-before`. A course can show that, and can offer `'early'`, which also clears the mark.

The result has `restored: true`, `compiler`, `why`, `saved`, `kept`, `storage`, `status`, `checked`
and `times`. `times` has the milliseconds of each step, and `memory`, the size of Python's memory in
bytes. When the runtime has started already, the result has `already: true`.

`start` gets about 15 MB, compressed. The compiler is about 10 MB more. Each file is checked against
`offline-manifest.json`: a kept one before the start, and one from the network when it comes. A
wrong one is fetched once more, past the browser's cache. Nothing checks `frame.html`,
`frame.mjs` and `download.mjs` before they run.

| `config` | Meaning |
|---|---|
| `unavailableDeviceFunctionAdvice` | one sentence, at most 200 characters, added to the error for a device function that the browser does not have |
| `moduleAliases` | more names for Numba's modules: `{"name": "numba"}` or `{"name": "numba.types"}` |

## Prepare

`prepare` with `source` and the other fields of `run` runs that program once, unseen. The first real
run is then quick. After that, or without `source`, it loads the compiler when `compiler` is
`early`. The result has `ran`, `compiler` and `memory`. A `run` that comes meanwhile waits for its
turn. `limit` does not apply to `prepare`.

## Run

| Field | Meaning |
|---|---|
| `source` | the whole program |
| `filename` | the name in error messages, `main.py` if not given |
| `mode` | `'cuda'`, one simulated GPU, if not given; `'multi-cuda'`, two; `'python'`, plain Python without a GPU |
| `limit` | how long the program may run, in milliseconds: 60000 if not given. Then the runtime ends |
| `ready` | more ready-made PTX |
| `entries` | `true`: give the PTX of this run's kernels back, for "Ready-made PTX" |
| `visibleDevices` | which simulated GPUs the program sees, and in which order: `[0]`, `[1]`, `[0, 1]`, `[1, 0]` or `[]` |
| `deviceUuids` | names for the simulated GPUs, `GPU-` and a UUID, one for each GPU in use. They stay the same until a new `start` |
| `driverVersion` | the number that the program sees as the driver's version: 11080 or 12020 |
| `transportProfile` | for two GPUs: `nvlink` (if not given), `pcie` or `disconnected` |
| `transportLinks` | in place of a profile: `{"0:1": {latencyUs, bandwidthGBps}, "1:0": null}` |
| `traceId`, `traceOriginUs` | a text and a time from `clockUs()`. Both together turn the trace on |
| `counts` | `true`: each launch carries the counts of each line of the program. See "Counts" |

| In the result | Meaning |
|---|---|
| `stdout` | what the program printed, at most 16,384 characters |
| `error` | the end of Python's error text, at most 4,500 characters. Not there when all is well |
| `programError` | whether the program failed |
| `ended`, `timeout` | both `true` when the program ran longer than `limit`. A new `start` is needed |
| `ptx` | the PTX of the kernels |
| `launched`, `launchReport` | whether a kernel ran; each launch with its grid and block, and `counts` when they were asked for |
| `deviceReport`, `transportReport` | for two GPUs: the launches on each, and the copies between them |
| `kernels` | `ready` and `compiled`: how many kernels had PTX, and how many were compiled here; `starts`; `compilerMs` |
| `entries` | with `entries: true` |
| `traceSummary` | how many trace events there were |
| `ms`, `memory` | the time of the run; the size of Python's memory in bytes |

Every run has fresh names, but it shares the running Python with the run before: a module that a
program changed stays changed.

**A program can start more than once in one run.** The compiler runs beside Python, and Python cannot
wait for it. So when a kernel has no PTX, the program stops there, the compiler makes the PTX, and
the program runs again from its first line. `starts` counts this. Only the output and the trace of the last
start are given. For a learner nothing shows, but a slow part before a new kernel takes its time
again, and random numbers without a seed differ. PTX is kept until the runtime ends. A program
with more than 200 different kernels is refused.

The time that the compiler needs to load does not count towards `limit`.

## Counts

With `counts: true` in `run`, the simulated GPU counts what each warp does, and each launch in
`launchReport` gets `counts`. **These are counts in this model GPU, not times.** They say nothing
about the speed of a real GPU. Without `counts`, nothing is counted and nothing changes.

```json
{"version": 1,
 "lines": [{"line": 15, "warpSteps": 7, "active": 224, "idle": 0, "off": 0, "requests": 36, "cacheLines": 33}],
 "other": {"warpSteps": 0, "active": 0, "idle": 0, "off": 0, "requests": 0, "cacheLines": 0},
 "warps": [{"warp": 0, "lines": {"15": [7, 224, 0, 0, 36, 33]}}]}
```

| Field | Meaning, added up over the GPU instructions of that line |
|---|---|
| `line` | a line of the program, counted from 1, in the order of the program |
| `warpSteps` | how many times a warp executed one of its instructions |
| `active` | threads that did the work, over all those steps |
| `idle` | threads of the same warp that waited meanwhile, because a branch sent them another way. Threads that have ended do not count |
| `off` | threads whose guard switched the instruction off (`@%p`), so that they did nothing in that step |
| `requests` | for global and constant memory: the different 32-byte pieces that the threads of one step touched, over all steps. Neighbouring threads that read neighbouring values share them |
| `cacheLines` | the same, for 128-byte lines |

- `other` holds the instructions that the compiler did not tie to one line of the program, for example a load
  that two branches share and that the compiler moved before the branch. The setup of a kernel is on the line
  of its `def` or its decorator.
- `warps` has the same six numbers, in the order of the table, by line, for each warp numbered 0 to 63. A warp's number is `block × warps in a block + warp in the block`, the block numbered x first.
- Only the first 64 launches of a run carry counts.
- Shared and local memory, and loads and stores through a generic address, are not counted as `requests`.
- The kernels of such a run are compiled with line information, so their PTX has `.loc` and `.file` lines.
  Their key in "Ready-made PTX" differs from that of a run without counts: make the entries with `counts: true`
  for a lesson that uses counts.
- Counting takes up to about a third more time. The output of the program is the same.
- `launch-observation.mjs` has `validateCounts`, and `validateLaunchReport` keeps `counts` that pass it.

## Ready-made PTX

A course can make the PTX of its own programs when it is built. A learner then sees the first
result before the compiler is there.

1. While the course is built, run each program with `entries: true` and store `entries`.
2. In the lesson, give the stored entries as `ready` in `start` or `run`.

The key of an entry is the kernel in the form that Numba gives to the compiler. A changed kernel has
another key, so it is compiled and never gets old PTX. The numbers that Numba puts into names, the order of global
variables within each block of them, and blank lines in such a block, are left out of the key, so one kernel has one key in every fresh runtime. **Make the entries again for each version of
this runtime.** The entries belong to the course, not to this runtime.

## Helpers for a page

- `execution-trace.mjs`: `windowTrace(id, caseId)` collects the events of a run, and
  `validateExecutionTrace` checks the result. `traceState` says what to show for the text that is in the
  editor now. `chromeTrace` makes a file for a trace viewer. The times are those of the
  browser, never those of a GPU.
- `launch-observation.mjs`: `validateLaunchReport` and `observationState`, the same for launches, and `validateCounts`.
- `peer-transport.mjs`: `transportProfiles` and `bindPeerReport`. The times of copies between two
  GPUs come from the numbers in the profile. They are made up for teaching.

## The worker

This is between the frame and `worker.mjs`. A course does not use it. The frame sends
`{id, name, data}`, where `name` is `start`, `run` or `prepare`, one at a time. The worker answers
`{id, reply}` or `{id, error, code, path}`. When its script has loaded it sends `{event: 'ready'}`,
and during a start `{id, part}`, from 0 to 1. Before the compiler loads, the worker sends
`{event: 'compiler', state: 'starts'}` and waits for `{name: 'marked'}`: the frame then has stored
its mark, which stays behind when the browser closes the page for lack of memory.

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
| `save` | Saves this version for offline use, or repairs a copy. Needs a click by the learner. `sets: []` saves what Python programs need. Without `sets` it also saves the set `linux`, the simulator for C programs in Linux, which no Python page uses |
| `verify` | Checks every kept file |
| `remove` | Removes the kept files of this version, or of another one with `version`. Needs a click |
| `keep` | Turns keeping files on or off: `on`. Needs a click |

**Python cannot be interrupted.** So Stop ends the whole runtime, and the next run needs a new
`start`. With kept files that takes a few seconds.

`features` is `numba`, `two-gpus`, `ready`, `trace`, `network`, `memory`, `counts`, `cycles`, `copies`, `timeline` and `disk`. Look there before you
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
and `times`, and `docsNotSet` when a name in `docs` was not set. `times` has the milliseconds of each
step, and `memory`, the size of Python's memory in bytes. When the runtime has started already, the
result has `already: true`.

`start` gets about 15 MB, compressed. The compiler is about 10 MB more. Each file is checked against
`offline-manifest.json`: a kept one before the start, and one from the network when it comes. A
wrong one is fetched once more, past the browser's cache. Nothing checks `frame.html`,
`frame.mjs` and `download.mjs` before they run.

| `config` | Meaning |
|---|---|
| `unavailableDeviceFunctionAdvice` | one sentence, at most 200 characters, added to the error for a device function that the browser does not have |
| `moduleAliases` | more names for Numba's modules: `{"name": "numba"}` or `{"name": "numba.types"}`; or for the settings of the timeline: `{"name": "gpu_model"}`. See "Timeline" |
| `docs` | the course's own words for `help()`: `{"numba.cuda.jit": "text"}`. At most 500 names of at most 200 characters, each text 1 to 4,000 characters. From v0.1.0-rc.8: v0.1.0-rc.7 and earlier refuse the field, and the start fails. See "help()" below |

### help()

A program can call `help(cuda.jit)`, and Python's `pydoc` prints the object's description to `stdout`.
`docs` maps a dotted name, such as `numba.cuda.grid` or `numba.cuda.cudadrv.driver.Event.record`, to the
course's text. At each `start` the runtime finds each object and sets its `__doc__`, so `help()` shows:

```text
The course's text.

Numba's own description:
Numba's docstring, as Numba wrote it.
```

When the object's module is not one of Numba's, the second heading is "Its own description:". The module
decides, not the name: `course_numba.cuda.stream`, through an alias in `moduleAliases`, gets "Numba's own
description:". An object that names no module, such as a function the runtime wrote in place of Numba's,
goes by the name in `docs` instead. An object without a docstring shows the course's text alone. Only
`__doc__` changes: no file of Numba changes. A name is found by attribute, and a part that is not an
attribute is imported as a module. Functions, classes (such as `numba.cuda.laneid` and
`numba.cuda.atomic.add`), functions in classes, class methods (through their function), and objects with
their own `__dict__` (such as `numba.cuda.grid` and `numba.cuda.shfl_down_sync`) work. Built-in functions,
such as `math.exp`, do not.

A name that does not resolve, or whose description cannot change, leaves that object as it was, and the
runtime starts all the same. A second name for an object that an earlier name set, such as
`numba.cuda.decorators.jit` after `numba.cuda.jit`, is not set either, so that the first text never stands
under the object's own description. The names are looked up last in the start, when the simulated GPU is
ready, since a lookup can run code. The worker writes a warning to the browser's console, and the result of
`start` has `docsNotSet`: `[{name, reason}]`. A program that changes a `__doc__` itself keeps the change
until the next `start`, as with any module that a program changes.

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
| `cycles` | `true`: each launch runs in the timing model and carries its cycles. One simulated GPU, and not with `counts`. See "Cycles" |
| `timeline` | `true`: the run gets a modelled timeline of its copies, kernels and CPU work, and a missing wait between streams fails the run. One simulated GPU. See "Timeline" |

| In the result | Meaning |
|---|---|
| `stdout` | what the program printed, at most 16,384 characters |
| `error` | the end of Python's error text, at most 4,500 characters. Not there when all is well |
| `programError` | whether the program failed |
| `ended`, `timeout` | both `true` when the program ran longer than `limit`. A new `start` is needed |
| `ptx` | the PTX of the kernels |
| `launched`, `launchReport` | whether a kernel ran; each launch with its grid and block, and `counts` or `cycles` when they were asked for |
| `deviceReport`, `transportReport` | for two GPUs: the launches on each, and the copies between them |
| `copyReport` | every run: the program's copies between the CPU and each GPU. See "Copies" |
| `diskReport` | every run: the program's reads from the simulated disk. See "The simulated disk" |
| `timelineReport` | with `timeline: true`. See "Timeline" |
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

## Cycles

With `cycles: true` in `run`, each launch runs in GPGPU-Sim's timing model of the model GPU in
`gpgpusim.config`: GPGPU-Sim's SM80 configuration, cut to 2 SMs and 2 memory channels, with an L2 of
256 KB; not a model of any real GPU. Each
launch in `launchReport` gets `cycles`. **These are cycles of this model GPU, not times of a real
GPU.** Write "in this model GPU" next to them, and never claim the speed of a real GPU. The results
of the program are the same as without `cycles`.

```json
{"version": 1, "cycles": 783, "threadInstructions": 416, "registers": 8, "blocksPerSM": 32, "sms": 2,
 "blockCount": 1, "blocks": [{"block": 0, "sm": 0, "start": 1, "end": 782}],
 "warps": [{"block": 0, "warp": 0, "sm": 0, "issued": 13, "value": 33, "memory": 488, "turn": 0,
            "unit": 0, "barrier": 0, "instruction": 1, "finishing": 247}],
 "timeline": [{"block": 0, "warp": 0, "sm": 0, "steps": ".FIMMIIMMIIVVVVVIVVVVVVVI..."}],
 "caches": {"l1": [{"accesses": 8, "hits": 0, "misses": 8, "onTheWay": 0},
                   {"accesses": 0, "hits": 0, "misses": 0, "onTheWay": 0}],
            "l2": {"accesses": 8, "hits": 0, "misses": 8, "onTheWay": 0}}}
```

| Field | Meaning |
|---|---|
| `cycles` | from the start of the launch to the end of its last block |
| `threadInstructions` | instructions executed, counted once for each thread that executed them |
| `registers` | registers that the model gives each thread: its own count, not a compiler's. The most values alive at one time, a 64-bit value counting 2, and at most the number the PTX declares (where a 64-bit register and a predicate count 1). A kernel that calls a function keeps the declared number |
| `blocksPerSM` | how many blocks of this launch fit on one SM at once, with these registers and the shared memory, the launch's dynamic shared memory included |
| `blocks`, `blockCount` | which SM ran each block, from which cycle to which, for the first 1,024 blocks; and how many blocks there were. Which SM gets the first block depends on the launches before |
| `warps` | for the first 64 warps that the model scheduled, in that order, each numbered in its block: in how many cycles of its scheduler it `issued` an instruction, waited for a `value` that an earlier instruction makes, waited for `memory` (a read, or its atomics), was ready while another warp of its scheduler issued (`turn`), was ready while the `unit` it needs took nothing, waited at a `barrier` or a memory fence, had no decoded `instruction` yet (at the start, and after a branch), or had issued its last instruction while its block went on (`finishing`, until the block's last writes are done) |
| `timeline` | one letter for each cycle, for the first 16 warps of the SM that got the launch's first block (`sm`) and its first 2,000 cycles: `I`, `V`, `M`, `T`, `U`, `B`, `F` and `E` in the order of the states above, `.` when the warp is not on the SM |
| `caches` | for the L1 of each SM and for the whole L2: accesses, and of those the `hits`, the `misses`, and the accesses that found their line `onTheWay` from a miss before. A store is an access too |

- Each SM has 4 schedulers, and each warp belongs to one of them. A warp's numbers add up to the cycles
  of its block, the first and the last included: `end - start + 1`.
- Each run starts with empty caches. In a run, each launch starts with an empty L1, but the L2 keeps
  what earlier launches read and wrote: the same launch twice can take fewer cycles the second time.
  Copies between the page and the GPU do not pass the L2: a line that a launch read still hits after
  the page has copied new values into it.
- The model keeps other state from launch to launch, such as the open rows of its memory. So the same
  program can take a few cycles more or fewer than in the run before. In one fresh runtime, the same
  runs give the same cycles.
- The timing model takes far more time than a normal run: one warp about 50,000 cycles a second, 64
  warps or more about 5,000, in Node on a desktop computer. A launch of 8 blocks of 1,024 threads, each
  thread looping 2,000 times, took 74 seconds. Keep the launches of a lesson small.
- A launch that runs more than 500,000 cycles is stopped. The run then fails with the code `crash`,
  and the next run needs a new `start`. The same happens, with another message, if the model stops a
  launch for a reason of its own.
- Only the first 64 launches of a run carry cycles. Later launches still run in the slow timing model.
- A cooperative launch (grid synchronisation) runs without the timing model and carries no `cycles`.
- With many warps, the run's `limit` (60 seconds if not given) usually ends the run before 500,000
  cycles, with `ended` and `timeout`.
- `launch-observation.mjs` has `validateCycles`, and `validateLaunchReport` keeps `cycles` that pass it.

## Copies

Every run of one or two GPUs has `copyReport`: the copies between the CPU and each GPU that the program
made, by direction. Copies between two GPUs are in `transportReport`. The runtime's own copies, such as
the guard bytes after each array, are not counted. A copy of 0 bytes is not counted.

```json
{"version": 1, "links": [{"from": "cpu", "to": 0, "copies": 1000, "bytes": 4096000, "pageable": 1000},
                         {"from": 0, "to": "cpu", "copies": 1, "bytes": 4096, "pageable": 1}]}
```

`pageable` counts the copies from or to memory that was not page-locked: memory that the driver did not
allocate with `cuda.pinned_array` or `cuda.pinned`. A NumPy array is pageable. Numba's copies of a NumPy
array that a kernel gets as an argument count too: one there and one back.

## Timeline

With `timeline: true` in `run`, the runtime works out when each copy, kernel and piece of CPU work would
have run, and gives `timelineReport`. **The times come from a model with declared numbers, not from a
GPU.** The simulator still runs each call when the program makes it, one after the other, so the results
are those of that order. Write "in this model" next to the times, and never claim the speed of a real GPU.

The model, `runtime/python/timeline.py`:

- **Engines.** One GPU has one engine that copies to it, one that copies from it, and its SMs. Real GPUs
  differ in how many copy engines they have. The CPU is one more engine: it issues the work.
- **Streams.** Each stream is a queue. An operation starts when the earlier ones of its stream are done,
  its engine is free, and the CPU has issued it. Stream 0, Numba's default stream, waits for all other
  streams, and they wait for it. `event.record(stream)`, `event.wait(stream)`, `stream.synchronize()`,
  `event.synchronize()` and `cuda.synchronize()` work as on a GPU.
- **A copy** takes `copy_cost_us` plus its bytes over the link. From or to pageable memory the CPU also
  takes its bytes at `pageable_gbps`: to the GPU first, the copy into the driver's own page-locked buffer,
  and from the GPU after the copy, out of that buffer once the bytes have arrived. A real driver can
  copy in pieces that overlap the copy over the link; the model does one after the other. The CPU waits until the
  copy is done, even when the program asked for it to be asynchronous. An asynchronous copy
  from page-locked memory does not hold up the CPU, in stream 0 too.
- **A kernel** takes `kernel_us`, or with `kernel_us = 'cycles'` its cycles in the timing model at
  `clock_mhz`. That needs `cycles: true` too, and only the first 64 launches carry cycles.
- **CPU work** is `model.prepare(array)`: it stands for the CPU's work on one piece, such as reading and
  unpacking it, and takes `cpu_us_per_mb` for each MB of the array. It does nothing to the array. It is the
  runtime's own call and is not on a real machine.
- **Managed memory** (`cuda.managed_array`) moves in pages of 64 KB, and each page that moves takes
  `fault_us` plus its bytes over the link. Before a kernel, the pages of the managed arrays that it gets move
  to the GPU, if they are on the CPU, on the engine that copies to the GPU and in the kernel's stream, so the
  kernel waits for them. After the CPU waits (`cuda.synchronize()`, or a stream's or an event's
  `synchronize()`), the pages written by the kernels that it has waited for move back to the CPU, which waits
  for them; the pages of a kernel that may still run stay on the GPU. A page that the
  CPU changed while it was on the GPU moves back before the next kernel. The model sees a change as bytes
  that differ from the GPU's copy, and it cannot see the CPU read a page: it counts every page that a kernel
  wrote as read after the wait, and a write of the same bytes as no write. A real GPU moves a page when the
  CPU or a kernel first touches it, may move more than one page at a time, and can be told to move pages
  ahead of use; Numba has no call for that. The simulator itself keeps the CPU's and the GPU's copies equal
  at every launch, copy and fill, so a program gives the same results with or without the timeline.
- `cuda.event_elapsed_time` gives the modelled time between two events.

A program sets the numbers in the module `gpu_model`, or in the name a course gives it with
`moduleAliases`. They go back to these values at the start of each run:

```python
from gpu_model import model
model.link = 'PCIe 4.0 x16'   # or 'PCIe 3.0 x16', 'PCIe 5.0 x16', or a speed in GB/s
model.copy_cost_us = 10       # the fixed cost of each copy
model.pageable_gbps = 20      # the copy inside CPU memory
model.kernel_us = 20          # or 'cycles'
model.clock_mhz = 1410        # the SM clock of gpgpusim.config
model.cpu_us_per_mb = 200     # prepare()
model.fault_us = 20           # each page of managed memory that moves
model.vary('copy_cost_us', 0, 50, steps=11)
```

The link speeds are what each generation of PCI Express is built to carry in one direction with 16 lanes,
from its specification. The other numbers are chosen for teaching. `kernel_us` is of the order of a small
kernel on a GPU of this kind, its launch included, so that copies of a few hundred KB take about as long as
the work on them; a large kernel takes far longer. A setting that the model cannot take
fails with `ModelError` and a reason.

`model.vary(name, start, stop, steps)` asks for the timeline again for `steps` values of one number, from
`start` to `stop`, from the same record of operations: the simulator runs the program once.
`name` is one of `copy_cost_us`, `pageable_gbps`, `kernel_us`, `clock_mhz`, `cpu_us_per_mb`, `link_gbps`,
`disk_gbps`, `disk_latency_us` and `fault_us`; `steps` is 2 to 101.

```json
{"version": 1,
 "model": {"link": "PCIe 4.0 x16", "link_gbps": 31.5, "copy_cost_us": 10.0, "pageable_gbps": 20.0,
           "kernel_us": 20.0, "clock_mhz": 1410.0, "cpu_us_per_mb": 200.0, "disk_gbps": 7.0,
           "disk_latency_us": 100.0, "direct_path": false, "fault_us": 20.0},
 "totalUs": 10354.8,
 "engines": [{"engine": "cpu", "busyUs": 204.8, "idleUs": 10150.0}, {"engine": "disk", "busyUs": 0.0, "idleUs": 10354.8},
             {"engine": "to the GPU", "busyUs": 10130.0, "idleUs": 224.8}, {"engine": "from the GPU", "busyUs": 0.0, "idleUs": 10354.8},
             {"engine": "SMs", "busyUs": 20.0, "idleUs": 10334.8}],
 "gpuWaitedUs": {"cpu": 204.8, "disk": 0.0, "copy": 10130.0, "wait": 0.0},
 "ops": [{"kind": "copy", "line": 9, "startUs": 0.2, "endUs": 10.3, "cpuUs": [0.0, 0.2], "direction": "in", "bytes": 4096, "stream": 0, "pinned": false},
         {"kind": "kernel", "line": 10, "startUs": 10334.8, "endUs": 10354.8, "name": "work", "stream": 0}],
 "opsCut": false,
 "vary": {"name": "copy_cost_us", "set": 10.0,
          "values": [{"value": 0.0, "totalUs": 354.8, "engines": [], "gpuWaitedUs": {}}]}}
```

| Field | Meaning |
|---|---|
| `model` | the numbers that the run used |
| `totalUs` | from the start of the program to the end of its last operation |
| `engines` | how long each engine worked, and how long it had nothing to do |
| `gpuWaitedUs` | the time the SMs had nothing to do before a kernel, by its cause: the CPU at work (`prepare`, or the copy of pageable memory into or out of the driver's buffer), a copy running (pages of managed memory that move count as a copy), or a `wait` (an event, or the start). It follows the chain: a kernel that waits for a copy that waits for the CPU counts as waiting for the CPU, for that part |
| `ops` | the first 2,000 copies, kernels, reads, pieces of CPU work and moves of managed pages, each with its line of the program and its times. A stream is numbered by its first use: 1, 2, ... A copy or read that took the CPU's own time has `cpuUs`, `[start, end]`: for a copy of pageable memory, the copy into the driver's buffer, or out of it after a copy from the GPU; for a read through the CPU, the copy out of the file's cache. A move of managed pages has `kind` `"migrate"`, `direction` (`"in"` to the GPU, with its `stream`, or `"out"` to the CPU), `pages` and `bytes`; its line is that of the kernel, or of the wait or the kernel after which the pages move back |
| `opsCut` | whether there were more |
| `vary` | with `model.vary`: the value the program set, and for each value the same fields as above |
| `missingWaits` | the first 16 pairs of lines, with a missing wait. See below |
| `tooLong` | a program with more than 5,000 operations (copies, kernels, reads, events, waits and synchronisations) gets no timeline, only this, and is not checked for a missing wait |

**A missing wait fails the run.** Two operations in different streams that use the same array, at least one
of them writing it, with no event, wait of a stream or synchronisation that puts them in order. On a real GPU
the second may see old values, new ones or a mix, and only on some runs. Here the simulator ran them one after
the other, so the output looks right. So the run fails with `MissingWait` and the two lines, whatever the
numbers are, and still gives `timelineReport`. This makes the runtime stricter than a GPU, which reports
nothing. What it does not find:

- two kernels that use the same array: a kernel counts as reading and writing each array it gets, and two
  kernels that only read one would be reported. So two kernels are not compared;
- the CPU reading or writing a NumPy array while a copy of it is still under way, except one case that it
  does find: a read from the simulated disk into pinned memory (`readinto`) while a copy from or to those
  bytes may still be under way. A copy of pinned memory uses its bytes until it is done; a copy of
  pageable memory goes through the driver's buffer and leaves them at once, so it is never reported;
- a copy to the GPU from pageable memory counts as reaching the GPU only in its stream's order, as on a GPU,
  though in this model the CPU waits for it;
- copies between two places in GPU memory, and between two GPUs: they are not on the timeline at all;
- the CPU using managed memory with NumPy while a kernel that uses it may still run. A read from the
  simulated disk into managed memory (`readinto`) while such a kernel may still run is found.

A use is the bytes that an operation touches: the bytes of a copy on the GPU, and on the CPU for pinned
memory, the bytes that a read from the disk fills (in pinned or managed memory), and all the bytes of each array a kernel gets. So pieces of one array that do not overlap can be in different streams without a wait.
`cuda.legacy_default_stream()` is stream 0. `cuda.event_elapsed_time` of a program with too many operations
gives the simulator's own time.

## The simulated disk

`/disk` is a folder that a program can write files to and read them from. It is empty at the start of
each run. Writing to it is not modelled. **Reading from it is**: each call that reads a file of `/disk`
(`read`, `readinto`, `readline` and `readlines` of a file from `open`, and `numpy.fromfile`) is one read
from the disk, into CPU memory. Other ways of reading, such as `numpy.memmap`, are not seen.

`read_into_gpu(path, array)`, in `gpu_model` next to `model`, reads a file of `/disk` into a GPU array in
one piece. **It is the runtime's own call**, and stands for the read call of a library such as KvikIO; no
library of that kind runs here. What it does depends on `model.direct_path`:

- `False`, the default: it reads the file into CPU memory and copies it to the GPU, as a program that did
  both would, with the same reports.
- `True`: **the model's direct path**. The disk writes into GPU memory: no byte through CPU memory, no
  copy over the link in `copyReport`, and no CPU stage. It is a model of the idea, not of any product.

The result is the same either way, as on a real machine, where the program cannot tell which path a read
took. A read is in no stream and the program waits for it, so a read into an array that a kernel may still
use is a missing wait (see "Timeline").

```json
{"version": 1, "reads": [{"file": "data.bin", "line": 13, "bytes": 4194304, "route": "cpu"}], "readsCut": false}
```

`route` is `cpu` or `direct`; the first 2,000 reads are listed. In the timeline a read is on the engine
`disk`: `disk_latency_us` plus its bytes at `disk_gbps`, and on the direct path at no more than the link's
speed. Through the CPU the CPU then copies the bytes out of its cache of the file at `pageable_gbps`. The
time the SMs waited for a read counts as `disk` in `gpuWaitedUs`.

```python
from gpu_model import model, read_into_gpu
model.disk_gbps = 7           # the read rate PCIe 4.0 NVMe drives are commonly sold at: a data sheet's figure
model.disk_latency_us = 100   # chosen for teaching
model.direct_path = False
```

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
- `launch-observation.mjs`: `validateLaunchReport` and `observationState`, the same for launches, `validateCounts` and `validateCycles`.
- `peer-transport.mjs`: `transportProfiles` and `bindPeerReport`. The times of copies between two
  GPUs come from the numbers in the profile. They are made up for teaching.

## The worker

This is between the frame and `worker.mjs`. A course does not use it. The frame sends
`{id, name, data}`, where `name` is `start`, `run` or `prepare`, one at a time. The worker answers
`{id, reply}` or `{id, error, code, path}`. When its script has loaded it sends `{event: 'ready'}`,
and during a start `{id, part}`, from 0 to 1. Before the compiler loads, the worker sends
`{event: 'compiler', state: 'starts'}` and waits for `{name: 'marked'}`: the frame then has stored
its mark, which stays behind when the browser closes the page for lack of memory.

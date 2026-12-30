# Proposal: what the runtime needs for "Getting data to the GPU"

A proposal, not a design that anyone agreed to. It says what part 3 of the course
[gpu-python-lab](https://github.com/snowch-labs/gpu-python-lab), "Getting data to the GPU", needs from this
runtime, and what the runtime does today. Paths such as `content/README.md` and `layout.mjs` are in the
course's repository; paths such as `runtime/js/` are in this one.

**What its author read.** An AI session wrote this proposal on 2026-12-29, directed by the owner of this
repository. It read, in this repository: `README.md`, `runtime/js/INTERFACE.md`, `runtime/js/peer-transport.mjs`,
parts of `runtime/js/worker.mjs` and `runtime/python/numba-runtime.py`, the READMEs of
`runtime/recipes/gpgpu-sim/` and `runtime/recipes/gpgpu-sim-linux/`, the first 60 lines of
`runtime/recipes/gpgpu-sim-linux/programs/gpu-host.c` (then called `gpu-direct.c`), and `docs/clean-room/corrections.md`. Outside it:
the pages listed in "Sources for chapter 3", and the course's repository. It opened no NVIDIA header, package
or sample, and no source of KvikIO. A model may have seen any of these in training; a list of what was read
cannot rule that out. A separate session reviewed the proposal for licences, trademarks and liability, and its
findings are in this text.

## The rule behind it

A lesson asks for a guess, runs the program, and shows what the simulated GPU counted. So a lesson
can teach only a difference that the runtime can show. If two programs give the same report, a lesson
about the difference between them teaches the wrong thing. Each change below exists so that one
chapter can show a difference.

## How the part teaches: four steps

Each chapter of part 3 has the same four steps (gpu-python-lab, `content/README.md`):

1. **Think.** Draw the path of the data (disk, CPU memory, the link to the GPU, GPU memory, the kernel) and
   guess which step decides the time: how many bytes cross it, how fast it is, and whether the CPU works on
   the data on the way.
2. **Measure on the simulated GPU.** Run the program, read the copies and the modelled timeline, and find
   the step that decides the time. Then change one declared number and see the slow step move. This is
   what R1 to R4 are for.
3. **What removes it.** The technique or technology that takes that step away, said as what it removes
   from the path. Names of products and calls go in a short box with the date it was last checked and a
   link to NVIDIA's documentation, because they change faster than the idea.
4. **On your own machine.** What to look at to find the same step on a real computer, and what the
   simulator does not show (other programs on the machine, a real disk, drivers). Shorter than the other
   steps.

The method of step 1 is what lasts. The simulator is where the learner practises it; their own machine is
where they use it. So the course does not need real GPUs to be right: no lesson rests on one ratio, because
step 2 shows both cases (the copy decides the time, or the kernel does) and the rule is to find out which
case a program is in.

## What is real here, and what is a model

The part is worth building only if a learner can tell the two apart.

- **Real:** the calls (`cuda.pinned_array`, streams, events, `copy_to_device` are Numba's own), the shape of a
  right program, and every count of copies and bytes. These hold on a real GPU.
- **A model:** every time. The speed of a link, the cost of pageable memory, the time of a kernel and of the
  CPU's work are numbers that we chose. A lesson that shows "two streams are faster" only shows our model
  back to the learner.

So every time in the part follows these rules:

1. **It says that it is a model.** "In this model", next to each time, as the course already writes "in
   this model GPU" next to cycles.
2. **The learner can change the declared numbers.** The page shows the numbers of the model, and the `tryIt`
   of a lesson about time changes one of them: a slower link, a faster kernel, slower work on the CPU. The
   thing to learn is which ratio decides the answer, not one speed-up. "Copying while the GPU works saves
   time when the copy and the kernel take about as long" is true on a GPU that can copy and compute at the
   same time, with pinned memory. "It is twice as fast" is
   true only in our model.
3. **No measured figure goes into the course.** The declared numbers are checked once against a real GPU
   (see "What the course needs besides"), for their ratios only. The course gives no time of a real GPU.
4. **The label travels with the number.** The report marks each time as modelled in its own data, not only
   in the text of the page, so that a screenshot keeps the label. A test of the course fails if a card shows
   a time without it.

## Sources for chapter 3

Read on 2026-12-29: NVIDIA's GPUDirect Storage documentation, version 1.20 (last updated 17 November 2026),
the overview, the functional overview, the best practices on the use of the calls, the start of the
functional specification of the cuFile calls, the basic troubleshooting, the user-space counters, and the
notice of the documentation; the CUDA Runtime API's page on the synchronisation of its calls; KvikIO's README, LICENSE, quickstart,
Python API and runtime settings; NVIDIA's legal notices and brand rules; the RAPIDS documentation and its
notices; NVIDIA's developer pages on GPUDirect Storage and on CUDA-X for Data Science, where `rapids.ai` now
leads. Not read: NVIDIA's guide to `O_DIRECT`, the full cuFile API specification, the list of
`cufile.json` settings, and the page on `gdscheck`.
What chapter 3 says about those is not checked.

**Quoting NVIDIA's documentation.** Its [notice](https://docs.nvidia.com/gpudirect-storage/overview-guide/notices.html)
says: "Reproduction of information in this document is permissible only if approved in advance by NVIDIA in
writing". This spec quotes short phrases, each with its source, to say what the model follows. Lessons and
Manuals entries do not quote it: they say it in the course's own words and link to the page. A phrase is
quoted only where the exact words matter, never a passage, a table or a code sample.

**What the implementer of R4 reads.** runtime-gpu writes its code from public documentation only, and
records what each author read (`docs/clean-room/`). R4 keeps to that: the implementer reads the pages above
and no others from NVIDIA. It does not open `cufile.h`, NVIDIA's packages or samples of GPUDirect Storage,
or the C++ sources of KvikIO. It copies no type name, error code or structure of cuFile. It records what it
read, as `docs/clean-room/corrections.md` does.

A test in `tests/tree.test.mjs`, which every change runs, fails when a file of code (not `docs/`, `licences/`
or Markdown) has a name or a word from cuFile, KvikIO or `nvidia-fs`: `cufile` in any form, `CU_FILE_`,
`kvikio`, `nvfs_`, `gds_stats`, `gdscheck`, `gdsio`. It catches a copied name, and an include of `cufile.h`.
It cannot catch a structure or an error code copied under another name; the record of what was read is
for that.

## Where it stands

R1 to R4 are built, in `runtime/python/timeline.py` (the model, tested without a browser in `tests/timeline`)
and `runtime/python/numba-runtime.py` (what records the operations), and described in
`runtime/js/INTERFACE.md`: "Copies", "Timeline" and "The simulated disk". The browser test is "copies, the
modelled timeline and the simulated disk" in `tests/browser/programs.mjs`. Pinned memory without mapping
works: `cuda.pinned_array` ran in that test. How the built runtime differs from the text below:

- A read is in no stream and the program waits for it; a read into a GPU array that a kernel may still use
  is a missing wait.
- `vary` takes the numbers of the model, not the link's name or `direct_path`.
- Two kernels that use the same array are not compared for a missing wait, and the CPU reading a NumPy
  array during a copy of it is not found.
- An event is reached when the CPU has issued it and the work of its stream is done.

The table below is how the runtime stood before.

## What the runtime does today

Read in runtime-gpu at the commit cloned on 2026-12-29. Not run.

| What | Where | Today |
| --- | --- | --- |
| Copies between the CPU and the GPU | `runtime/python/numba-runtime.py`, `upload` and `download` | Each one is a span in the trace (`uploadSim`, `downloadSim`) with its array and its bytes. No report of them, and no time |
| Copies between two GPUs | `runtime/js/peer-transport.mjs` | Counted for each direction, with a modelled time: `transfers × latencyUs + bytes / (1000 × bandwidthGBps)`. The values are "declared teaching profiles, NOT measured properties of any GPU generation". Times add up, nothing overlaps |
| Streams and events | `runtime/recipes/gpgpu-sim/README.md` | Accepted. All work finishes in the call that starts it. "Streams run one after the other" |
| Time of a kernel | `runtime/js/INTERFACE.md`, "Cycles" | Only with `cycles: true`: one GPU, cycles of a model GPU, at most 64 launches with cycles, slow |
| Mapped and managed memory | README of runtime-gpu | Refused (`NOT_SUPPORTED`, 801) |
| Page-locked (pinned) memory without mapping | — | Not checked. Find out if `cuMemAllocHost` / `cuMemHostAlloc` without the mapped flag work, and what `cuda.pinned_array` does |
| A disk, a file read into the GPU | — | Nothing |

The course's guide for authors (`content/README.md`) says that a copy between the GPUs "has no real
time", and that a lesson "counts copies and values in place of time", although the runtime has a
modelled time for those copies. **Chapters 2 and 3 below need a modelled time.** Whether the course
shows a modelled time at all is a decision for the course, not for the runtime. Make it before R3.

## The changes, in the order the chapters need them

### R1. Count copies between the CPU and each GPU (chapter 1)

- Report the copies of `upload` and `download` the way `peer-transport.mjs` reports the copies between
  the GPUs: for each direction (`cpu:0`, `0:cpu`, and `cpu:1`, `1:cpu` with two GPUs), the number of
  copies and the bytes. With one GPU too.
- Name it in the result of `run`, next to `transportReport` or in its place. INTERFACE.md gets the field.
- Leave out the copies that the runtime makes for itself: the guard bytes after each array use
  `UNTRACED`, and stay out of the report.
- No time is needed for chapter 1. Its lessons compare counts: one copy against 1,000 small ones, and
  one copy against one copy for each launch.

Test: a program that copies the same array twice reports 2 copies. A program that copies it once and
launches twice reports 1. Arm it: break the counting so that it adds nothing, and see the test fail
with its own message.

### R2. Pinned and pageable memory (chapter 2)

- Find out first what works today (see the table). If page-locked memory without mapping is refused,
  that is the first change.
- In the report, mark each copy as from pinned or from pageable memory.
- Model what a real driver does with pageable memory, and say in INTERFACE.md that it is a model: the
  data goes first into a page-locked buffer of the driver, and then to the GPU. So a copy from pageable
  memory counts one more copy inside CPU memory. A copy that the program asked to run "async" may wait on a
  real GPU: the CUDA Runtime API says that such a copy "might be synchronous with respect to host"
  ([API synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)).
  In this model it always waits.
- With time (R3): a declared bandwidth for each kind, as in `transportProfiles`. Label the values
  "declared, not measured", as `peer-transport.mjs` does.

Test: the same copy from a pinned and from a pageable array gives two different reports.

### R3. Streams that overlap, in modelled time (chapter 2)

This is the largest change, and the one that has a trap.

- **A modelled timeline.** Each stream is a queue. In this model, a GPU has one engine that copies to it, one
  that copies from it, and the SMs. Real GPUs differ in their number of copy engines. An operation starts when its stream's earlier operations are done and its engine
  is free. The report gives each operation its start and end on the timeline, and the total.
- **The CPU is on the timeline too.** In many real programs the GPU waits for the CPU, which reads, unpacks
  and prepares the data, more often than for the copy. Without the CPU on the timeline, the chapter would
  teach the learner to make the copy faster while the real cause is elsewhere. So:
  - The CPU is one more engine on the timeline. A call of the course, such as `prepare(piece)`, stands for
    the CPU's work on one piece, and takes a declared time for each byte. Say in the Manuals that this call
    is the course's own and stands for reading and unpacking.
  - The report gives, for each engine, how long it was busy and how long it waited. "The GPU waited 70% of
    the time, for the CPU" is the sentence that a lesson needs.
  - A lesson shows a program where more streams change nothing, because the CPU is the slowest part.
- **The declared numbers are set in the program, and a chart shows them all at once.** The page has no
  controls for them: no slider and no list to pick from.
  - The first lines of a program set the numbers, through a module of the course's own, for example
    `from course import model` and `model.copy_cost_us = 10`. They are not under `cuda.`, so they do not
    look like part of Numba. The Manuals say that the module is the course's and is not on a real machine.
    The numbers are each link, the fixed cost of a copy, the CPU's work, and the clock that turns cycles
    into time. The report names the numbers it used. A saved program gives its own result again.
  - A program can name one number to vary, for example `model.vary('copy_cost_us', 0, 50)`. The report
    then gives the total time, and each engine's busy and waiting time, for each value. The page draws it as
    a line chart (total time against the number) and as bars cut into the parts of the time. The value the
    program set is marked on the chart.
  - The simulator runs the program once. The modelled timeline is worked out again from the same record
    of operations for each value, which is cheap, because the results do not depend on the declared numbers
    (see "The results stay in the order of the calls" below). The kernel's cycles do not change with the
    numbers: only the clock turns them into a different time.
  - Why a chart and not a run for each value: after several runs the learner has to remember what each
    gave. A chart shows the whole relationship, and where the slowest step changes, which is what the
    chapter teaches. The lesson asks for a guess of the shape before it shows the chart.
  - The fixed cost and bytes of a copy need no streams. That part of the model could come before the rest
    of R3, for chapter 1, if the course decides chapter 1 shows a time (open question 1). R1 alone gives
    chapter 1 counts and no time.
  - A prototype of chapter 1 in this shape was made by hand, as one page with the charts drawn in advance
    and nothing run. Its kernel time is a number the program sets, which is choice 3 below.
- **The time of a kernel.** Functional mode has no time. Choices:
  1. cycles of the timing model, turned into time with a declared clock. Exact for this model GPU, but slow,
     one GPU only, and the first 64 launches only;
  2. a declared cost for each launch, from the counts (instructions or memory requests). Fast, and works
     with two GPUs, but it is one more model to explain;
  3. a cost that the lesson gives the kernel. Simple, but it teaches nothing about the kernel.

  Choice 1 fits the course best, because the learner has met cycles in part 2. Its limits fit lessons with
  small launches.
- **The results stay in the order of the calls.** The simulator still runs each call when it is made.
  Only the timeline is modelled.
- **The trap: a missing wait.** On a real GPU, a kernel in stream B that reads an array while stream A still
  copies into it may read old values, new ones, or a mix. Here it always reads the new ones, because the copy
  ran first. So the most common fault in this chapter would never show, and a wrong program would look right.
  **The runtime must find it and report it.** The rule is about order, not about the timeline: two
  operations in different streams use the same array, at least one of them writes it, and no event, wait of a
  stream or synchronisation puts them in order. Report it whatever the declared numbers are, so that a learner
  who makes the link fast does not make the fault disappear. Report it as an error with the two lines, like
  the other faults that the runtime finds. Without this, chapter 2 should not be written.

  This makes the course stricter than a real GPU. On a real GPU the fault shows only on some runs, gives
  wrong values without any error, and depends on the timing. The lesson must say so: the course finds it every
  time; a real GPU does not find it, and a program may pass a thousand runs and fail on the next.
- `cudaEventElapsedTime` (in Numba, `cuda.event_elapsed_time`) gives the modelled time between two events.

Tests: a program that varies the fixed cost of a copy runs the simulator once, gives the same results for every value, and its total time grows by the number of copies for each microsecond. Two pieces with two streams take less modelled time than with one stream. With the CPU's work made
slow enough, two streams take the same time as one, and the report says that the GPU waited for the CPU.
The same program without the wait between a copy and the kernel that reads it gets the error, and still
gets it with a link so fast that, on the timeline, the copy ends before the kernel starts. Arm all four.

### R4. A simulated disk, the path through the CPU, and a direct path to switch on (chapter 3)

R4 simulates what the learner measures in step 2 and nothing more. The details of a real direct path
(compatibility mode, alignment, registration) are taught as text in steps 3 and 4, with links to NVIDIA's
documentation, because a simulation of them would only show our own reading of that documentation back to
the learner.

- **The disk.** A few files that the lesson gives, in a folder that the program can read. A declared
  bandwidth and latency, as for the other links, from a rate that NVMe drives are sold at.
- **The path through the CPU, simulated in full.** The program reads the file into CPU memory with plain
  Python, then copies it to the GPU. The report gives each step by itself: the bytes read into CPU memory,
  the CPU's time for the read, and the copy to the GPU (pageable or pinned, from R2). The bytes cross twice,
  and the CPU is on the path. This is the "before" that the learner finds slow.
- **The call that reads into the GPU: `read_into_gpu(path, array)`**, a name of the course's own. It reads
  a file of the simulated disk into a GPU array. What it does depends on one declared setting of the
  model's machine, `direct_path`, which the lesson or the learner can change:
  - **off:** the call goes through CPU memory, with the same report as the path above. Same call, slow path.
  - **on:** the model's direct path. The disk writes into GPU memory, one copy, no byte through CPU memory
    and no CPU stage in the timeline.

  The report says which of the two the model took, labelled "the model's direct path", not GPUDirect
  Storage. That the same call can take either path is the point: on a real machine too, a call of this kind
  works either way, and the program's result does not show which. Step 4 says how to find out on a real
  machine.
- **The name.** Numba has no such call. KvikIO, from RAPIDS, has one with the same shape:
  `kvikio.CuFile(path, "r")` and `.read(buf)` ([quickstart](https://docs.nvidia.com/kvikio/latest/quickstart/)).
  The course does not call its own call `kvikio`: a learner would think KvikIO runs here, and KvikIO's
  Apache License 2.0, section 6, grants no use of its names "except as required for reasonable and customary
  use in describing the origin of the Work" ([LICENSE](https://github.com/rapidsai/kvikio/blob/main/LICENSE)).
  The name holds no NVIDIA name or short form of one (`gds`, `cufile`, `CuFile`), after NVIDIA's
  [brand rules](https://www.nvidia.com/en-us/about-nvidia/legal-info/logo-brand-usage/): "Do not
  appropriate NVIDIA intellectual trademarks (logo, names) with your own names". The test in
  `tests/tree.test.mjs` keeps such names out of the code. The Manuals entry, in the course's words, says
  which KvikIO call it stands for, with a link. KvikIO's examples use CuPy arrays, and its pages do not say
  whether a Numba device array works, so no lesson claims that it does.
- **The report:** for each read, the path, the bytes through CPU memory, the copies, the CPU's time and,
  with R3, the time on the timeline.

**What chapter 3 says in text, not in the simulator** (steps 3 and 4). Each point says what NVIDIA's
documentation says, in the course's words, with the link:

- **Compatibility mode.** For configurations that do not support the direct path, the IO "stages through
  CPU system memory" ([functional overview](https://docs.nvidia.com/gpudirect-storage/overview-guide/functional-overview.html)):
  when the settings ask for it, when the file system does not support it, when the file cannot be opened
  with `O_DIRECT`, or when a driver it needs is missing (not needed for NVMe from CUDA 12.8 on). The result is
  the same, so the program cannot tell. KvikIO has a compatibility mode of its own, which is "not the same as
  the compatibility mode in cuFile" ([runtime settings](https://docs.nvidia.com/kvikio/latest/runtime_settings/)).
- **How to find out on your own machine.** Before reading, KvikIO can say whether the direct path is there
  (`kvikio.cufile_driver.get("is_gds_available")`, [Python API](https://docs.nvidia.com/kvikio/latest/python/)).
  Afterwards, cuFile's user-space counters, read with `gds_stats`, count for each GPU the reads that went
  through POSIX calls and the reads that were not aligned
  ([user-space counters](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/user-space-counters-in-gpudirect-storage.html)).
  The statistics of the `nvidia-fs` driver do not count compatibility mode
  ([troubleshooting](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/basic-troubleshooting.html)).
  The course's report of the path of each read is a view of the model; a real system gives counts.
- **Alignment.** A read whose offset, size or place in GPU memory is not a multiple of 4 KB uses "GPU bounce
  buffers": one more copy inside the GPU, not a path through the CPU
  ([best practices](https://docs.nvidia.com/gpudirect-storage/best-practices-guide/api-usage.html)).
- **Registration.** Registering a GPU array is optional. Without it, a buffer of cuFile's own is used, "and
  there is an extra copy" (best practices). It pays when one array is read into many times.
- **Where the saving shows.** NVIDIA says the direct path can "relieve system bandwidth bottlenecks and
  decrease the latency and utilization load on the CPU", that its latency gains are "most apparent with
  small transfers", that it "does not boost concurrency", and that it suits "coarse-grained streaming
  transfers" ([overview](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html), functional
  overview). NVIDIA's figures for real systems do not go into the course.
- GPUDirect RDMA is the same idea with a network card in place of a disk: one sentence, no more.

Tests: (1) the path through the CPU reports the file's bytes twice, once into CPU memory and once to the
GPU, and a CPU stage; (2) `read_into_gpu` with `direct_path` off reports the same counts as (1); (3) with it
on, no byte through CPU memory, one copy and no CPU stage; (4) with R3, the timeline of (3) has no CPU stage
where (1) has one, and the total time changes by that stage. Arm all four.

## What the course needs besides

Kept here so that it is not forgotten. It is work in gpu-python-lab, not in the runtime.

- A picture of step 3 for one GPU with the CPU and its copies. `content/gpus.mjs` draws the CPU only with two
  GPUs (`gpus: 2`).
- Cards for the new reports, as `src/counts.mjs` has for counts.
- Entries in `content/manuals.mjs` for each new call: `cuda.pinned_array`, `cuda.stream`, `cuda.event`,
  `cuda.event_elapsed_time`, and the call of R4.
- Where the part stands: part 3, after "Faster programs" and before "Two GPUs". A learner meets the copy
  between the CPU and the GPU before the copy between two GPUs, and the part after it can build on it. The
  parts and chapters after it got new numbers in the same change: the two projects that name their part
  (`projects/blur-on-two.mjs`, `projects/next-characters.mjs`), the names of four tests in
  `tests/content.test.mjs`, a comment in `tests/browser.cjs`, and the README. Learners' saved work is kept
  under the names of folders, so none is lost. Words such as "part 1" in the hints of lessons name parts of a
  program, not of the course, and did not change.
- A project at the end of the part, later: a loader that keeps the GPU busy, with two buffers that take turns.
- **Step 4, "On your own machine", in every chapter.** What to look at when the program runs on a real
  computer: the timeline of NVIDIA's profiler, Nsight Systems, where copies, kernels and the CPU's work stand
  in rows as in the picture of the course; for a disk, KvikIO's check of whether the direct path is there,
  and cuFile's counters of which path the reads took. The course's picture keeps its own colours and layout,
  and does not imitate the look of Nsight Systems. The learner measures on their own machine, and the
  course publishes nothing they measure. The rule is in `content/README.md`.
- **Default numbers from published specifications, not from measurements.** The link between CPU and GPU
  gets the rate of a PCI Express generation from its specification; the disk, a rate that NVMe drives are
  sold at. Each is labelled as a specification's figure, not a measurement. The kernel's time is the
  simulator's cycles at the clock its configuration declares. Every number can be changed, and step 2 shows
  both cases, so no lesson depends on the defaults being typical.
- **A check on real GPUs, optional.** Someone with real GPUs may run the programs of chapters 2 and 3 and
  compare the ratios with the model. It is not needed before the part goes online. If it is done: only
  ratios, on NVIDIA GPUs only, no measured figure in the course or this repository, and the GPU and disk not
  named.

  NVIDIA's licences on publishing results, which matter only if that check is done, read on 2026-12-29:
  - The [CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html) (updated January 26, 2026) has no
    clause on benchmarks or on publishing results. It covers cuFile: its Attachment A lists the "CUDA File IO
    Libraries". Its Supplement licenses the SDK "only for use in systems with NVIDIA GPUs". Its section 1.2
    forbids saying that an application made with it is sponsored or endorsed by NVIDIA. No separate licence
    for GPUDirect Storage was found.
  - The [NVIDIA Driver License Agreement](https://www.nvidia.com/en-us/drivers/nvidia-license/) has no such
    clause either. Its section 2.8 licenses GeForce and Titan software only on hardware you own, and not for
    datacenter deployment, which matters if the check runs on a rented GPU with that driver.
  - The licence of [Nsight Systems](https://docs.nvidia.com/nsight-systems/CopyrightAndLicenses/index.html)
    (v2026.6), section 2.11: "You may not distribute or disclose to third parties results of benchmarking,
    competitive analysis, or regression or performance data relating to the Software or NVIDIA GPUs if
    comparing directly with non-NVIDIA platforms unless you have prior written permission from NVIDIA."

  So the check compares ratios on NVIDIA GPUs only, never with another vendor's hardware or a CPU-only
  platform, and uses the public release of Nsight Systems, whose output is not "Confidential Information"
  under that licence (its NDA and Pro versions' output is).

  Read the same day, as well:
  - **The driver's licence as shipped.** Debian's `debian/copyright` for drivers 555.58.02 and 550.163.01
    (identical) reproduces the same "NVIDIA Driver License Agreement": no clause on results. Section 2.1
    limits it to NVIDIA's own processors and GPUs, 2.7 forbids "commercial hosting services", and 2.8 is the
    GeForce and Titan clause above. Driver 470's older "License For Customer Use of NVIDIA Software" has no
    such clause either. The open kernel modules (620.85.02) are MIT, or MIT/GPLv2 once linked.
  - **`nvidia-fs`**, the kernel module of GPUDirect Storage (1.20.0): MIT, no restriction on use or results.
    The cuFile library itself ships with the CUDA Toolkit, under its EULA.
  - **Nsight Compute** (v2026.4.1): the same section 2.11 as Nsight Systems, the same "Pro"/"NDA" rule on
    output, and section 2.8 against implying NVIDIA's sponsorship or endorsement. The plan does not use it.
  - **Older Nsight Systems** (2020.4, 2022.4 and 2023.4, from Debian's packages, all under NVIDIA's software
    licence of November 7, 2017): no clause on benchmarks. But under that licence an educational,
    evaluation or test licence is "for internal use" and gives no right to put the tool's output "in any
    public release", and the output of "Pro" versions is confidential. The clause on non-NVIDIA
    comparisons came in between 2023.4 and 2026; the exact version was not found.

  So the check uses a current public release of Nsight Systems under its general licence, not an
  educational, evaluation or Pro one, and the course publishes only ratios on NVIDIA GPUs. Not read: the
  licence file inside NVIDIA's own driver archive (Debian's copy was read), the Nsight licences of 2024 to
  2026.5 (NVIDIA's archive of them is not reachable from here), and the terms of the cloud provider, if one
  is used: that depends on who runs the check, and where.
- **The notice of independence, before part 3 goes online.** It is fixed text in five places: the README,
  `INDEPENDENT` in `layout.mjs` (on every page), the footer of the home page in `layout.mjs`, the rule for
  authors in `content/README.md`, and the test in `tests/site.test.mjs` that keeps NVIDIA's names out of
  titles. All five change together. A proposal for the text, in the course's style:

  > This is an independent project. NVIDIA did not make, sponsor or endorse it. Your programs run on a
  > simulator, GPGPU-Sim, not on an NVIDIA GPU. NVIDIA, CUDA, GPUDirect, RAPIDS and Nsight are trademarks or
  > registered trademarks of NVIDIA Corporation or its affiliates in the U.S. and other countries. Other
  > names of NVIDIA software, such as cuFile and KvikIO, may be trademarks of NVIDIA too. This course uses
  > the names only to say what it teaches and which programs run here.

  This text is in gpu-python-lab now (pull request 49). An earlier draft said "no NVIDIA software runs here".
  That is not true: Numba, which runs in the browser, holds code copyrighted by NVIDIA under a BSD licence
  (`licences/numba.txt`, the part on numba-cuda). Numba's two headers from the CUDA Toolkit are not shipped:
  the build takes them out (`runtime/recipes/python-packages/`). "Or its affiliates" is there because the
  register lists GPUDirect under Mellanox (question 4).

  The test's pattern grew from `/nvidia|cuda/i` to also catch GPUDirect, cuFile, KvikIO, RAPIDS, Magnum and
  Nsight. A test of its own checks that it catches each name, and the test failed on a planted title. The names stay inside sentences ("what NVIDIA calls
  GPUDirect Storage"), out of titles of chapters, names of folders and headings of Manuals. No NVIDIA logo,
  no NVIDIA green and no imitation of NVIDIA's visual style.
- **A sentence on the model, at the top of part 3**, and in `INDEPENDENT` once times appear anywhere. Part 3
  has no lessons yet, so for now the sentence is a rule in `content/README.md`, for the first lesson that
  shows a time:

  > Times in this course come from a model with numbers we chose. They are not measurements of any GPU, disk
  > or NVIDIA product. The simulated path straight from a disk follows NVIDIA's public documentation; it is not
  > NVIDIA's software and may differ from it. Check NVIDIA's documentation before relying on any behaviour.
- **The summaries in `plan.mjs`** follow the four steps (gpu-python-lab pull request 49). Chapter 1 is "Where
  does the time go?", and chapter 2's summary names the GPU waiting for the CPU.

## Open questions

1. Does the course show a modelled time, or only counts? (Before R3.)
2. Does pinned memory without mapping work today? (Before R2.)
3. Which time for a kernel, choice 1, 2 or 3? (R3.)
4. The names of NVIDIA and RAPIDS in the course. Read on 2026-12-29:
   - Section 17 of the [terms of NVIDIA's website](https://www.nvidia.com/en-us/about-nvidia/legal-info/):
     "You may not use NVIDIA's trademarks without NVIDIA's prior written permission, and nothing in these
     Terms will be construed as granting such permission. Fair use of NVIDIA's trademarks in advertising and
     promotion of NVIDIA products requires proper acknowledgment."
   - NVIDIA's [brand rules](https://www.nvidia.com/en-us/about-nvidia/legal-info/logo-brand-usage/), which are
     mostly about the logo and visual style. On names: "Do not use NVIDIA branding (logo, names, visual style)
     in any way that implies affiliation, endorsements, or sponsorship that isn't approved or where the
     relationship doesn't exist", and the sentence on own names quoted in R4.
   - The [notice](https://docs.nvidia.com/gpudirect-storage/overview-guide/notices.html) of the GPUDirect
     Storage documentation lists "NVIDIA, the NVIDIA logo, CUDA, DGX, DGX-1, DGX-2, DGX-A100, Tesla, and Quadro"
     as trademarks. NVIDIA's own pages also mark "GPUDirect® Storage" and "NVIDIA Magnum IO™"
     ([GPUDirect Storage](https://developer.nvidia.com/gpudirect-storage)), and "RAPIDS™" and "CUDA-X™"
     ([CUDA-X for Data Science](https://developer.nvidia.com/topics/ai/data-science/cuda-x-for-data-science),
     where `rapids.ai` now leads). No page that was read marks cuFile or KvikIO.
   - The [RAPIDS documentation](https://docs.rapids.ai/) and its notices say nothing about the names.
   - The register of the USPTO, searched on 2026-12-29 through
     [its search](https://tmsearch.uspto.gov/search/search-information), for exact word marks:
     | name | what the register shows |
     | --- | --- |
     | NVIDIA | registered to NVIDIA Corporation, many registrations, live |
     | CUDA | registered to NVIDIA Corporation in class 9 (3832278, 3893575), live; other owners hold "CUDA" for unrelated goods |
     | GPUDIRECT | registered to Mellanox Technologies, Ltd. (4190775), class 9, live |
     | RAPIDS, NVIDIA RAPIDS | registered to NVIDIA Corporation (7127484, 7127485), classes 9 and 42, live |
     | CUDA-X AI | registered to NVIDIA Corporation (7231005); no "CUDA-X" alone |
     | NVIDIA MAGNUM IO | registered to NVIDIA Corporation (7495638), classes 9 and 42, live; "MAGNUM IO" alone was an application (90656132), now dead |
     | NSIGHT | nothing of NVIDIA's; other companies hold it for other goods |
     | CUFILE, KVIKIO, GPUDIRECT STORAGE | nothing |

     A second search listed every US mark owned by NVIDIA Corporation (415) and by Mellanox Technologies
     (131) and kept those holding any of the course's names, in any spacing. It found only the rows above,
     all standard character marks: no stylised form of these names is registered.

     Marks need no registration. NVIDIA publishes no list of its marks: its terms name only "NVIDIA and the
     NVIDIA logo". How NVIDIA marks the names on its own pages, read the same day: Nsight™ (the Nsight
     Systems and developer tools pages), GPUDirect® and Magnum IO™ (the GPUDirect Storage and Magnum IO
     pages). cuFile is never marked in the cuFile API reference, nor KvikIO in KvikIO's documentation.

     Outside the US: TMview (EU, UK, many national offices and WIPO's international registrations) refuses
     automated requests. The owner of this repository searched it on 2026-12-29 and saved the first page of
     results (30 rows) for each name. Those lists show office, status, date and classes, but not the owner.
     - **CUFILE, KVIKIO, CUDA-X:** no mark of exactly that name (KVIKIO: no results at all).
     - **MAGNUM IO:** ten filings, all made between 17 and 26 April 2021, in classes 9 and 42: registered in the
       EU, the UK, Canada, Israel, China and Brazil, filed in Korea. One filing date for all offices points to one
       owner; with the US filing of the same week being NVIDIA's (90656132), it is most likely NVIDIA's.
       Not confirmed: the owner is not on the page.
     - **NSIGHT:** many owners for many goods. Live in classes 9 or 42: the US (five), India, Australia, and an
       international registration and a Canadian filing both dated 21 July 2026. Owners not shown, so it is not
       known whether any is NVIDIA's.
     - **RAPIDS:** live in class 9 or 42 in the US (three, one of which matches NVIDIA's of 2019), China and
       Australia (filed November 2026). Owners not shown.
     - **CUDA:** the first page of 2,733 shows registrations in classes 9 or 42 in the US (2007, NVIDIA's) and
       Brazil (2007); the rest are other goods (knives, vehicles, clothes).
     - **GPUDIRECT:** one result in all of TMview: the US registration of 1 February 2012, class 9, live. That
       is Mellanox's (4190775, above). No office outside the US has the mark.

     For the course this changes nothing: it names each of these only as NVIDIA's product, in plain text,
     never as its own name, so a third party's mark for the same word is not something it uses. Not checked:
     the owners of the live marks above, and pages after the first.

   The first two are NVIDIA's terms for its website and its policy for its brand. Naming a product to say
   what a course teaches is a matter of the law on trademarks, not of those pages. The course follows the
   rules in "The notice of independence" above. Whether that is enough is a decision for the owner of the
   course. This draft is not legal advice.
5. ~~Who checks the declared numbers on real GPUs?~~ Answered: the check is optional. The defaults come from
   published specifications, and no lesson depends on them (see "What the course needs besides").
6. ~~May the course have an "On a real GPU" part?~~ Answered: yes, as step 4 of every chapter of part 3,
   "On your own machine".

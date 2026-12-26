# Trial 2: cycles on the small model GPU

A trial on the branch `trial/gpu-cycles`, not for merging. The plan is section 14 of the assessment, "Trial 2".
All numbers are cycles of this model GPU, not times of a real GPU.

## What changed for the trial

- **Driver** (`layer/driver.cc`, `sim_driver.h`): `gpgpusim_timing_mode(mode, limit)` and `gpgpusim_timing_take()`.
  In mode 1 a launch goes to GPGPU-Sim's timing model: the driver runs the reconvergence analysis first (the
  functional launch does that itself), then calls `cycle()` until the kernel is done or the limit is reached.
  A launch where no block fits on an SM returns 701 instead of stopping the simulator. With
  `GPU_TIMING_STATS` set, the simulator's own statistics are printed after the launch (trial only).
- **The model GPU** (`model-gpu.mjs`): the served configuration (2 SMs, 2 memory channels) with no launch latency
  (it was 5,000 cycles), no statistics printouts, and an L2 of 256 KB in place of 2 MB.
- No patch of GPGPU-Sim changed. The functional path is unchanged: driver and patch tests pass 87 of 87.

## The three ways to fail

| Rule | Limit | Result |
|---|---|---|
| A run of 1,024 threads | about 5 s | 0.20 to 0.80 s in Chromium 159, 0.07 to 1.0 s in Node 22, on this 4-core machine. Timing costs 4 to 13 times a functional run |
| Memory | 250 MB | The simulator's memory: 16 MB (20 MB for 4,096 threads). The whole Node process: 134 to 183 MB |
| An effect against the textbook that we cannot explain | none | None. One effect needed a closer look (below) and is explained by measurement |

The 1,024-thread runs: the course's own kernel `double` as Numba compiled it; a chain of 64 and of 512
dependent multiply-adds; a 32 × 32 matrix product, as one block of (32, 32) and as 4 blocks of (32, 8).
For scale: a 64 × 64 product with 4,096 threads took 4.8 s in Chromium.

## Checks

**The same results as functional mode:** every run that compared them, byte for byte (16 runs: 7 chains, 4 reads, 5 at the limits).
**The same run gives the same cycles:** yes, in two fresh simulators, and in Node and Chromium alike.

**Waiting for the instruction before** (`steps.mjs`, `steps-interval.mjs`). Each thread runs a chain of
dependent multiply-adds; one block on one SM; the SM has 4 schedulers, so warps 0, 4, 8 … share one.

| Warps on the SM | 1 | 4 | 16 | 20 | 24 | 32 |
|---|---|---|---|---|---|---|
| Warps for each scheduler | 1 | 1 | 4 | 5 | 6 | 8 |
| Cycles for each step | 8 | 8 | 8 | 10 | 18 | 22 |

By hand: a step waits for the one before (8 cycles: 4 of latency, the rest reading and writing registers),
and the unit takes a new instruction every 2 cycles. So max(8, 2 × warps for each scheduler): 8, 8, 8, 10, 12, 16.
Up to 5 warps for each scheduler it agrees exactly: more warps hide the wait. Above that the model adds about 6
cycles to each round. Changing the unit's interval shows the same rule: interval 1 gives 8 for every row;
interval 4 gives 4 × warps + 5. The simulator's own count says why the scheduler stood still: with 6 warps for
each scheduler it found no warp with its value ready in 6,078 of 10,504 scheduler-cycles, and a busy unit in 61.
That a waiting instruction also holds an operand collector, which delays the round, is my reading (believe):
32 collectors in place of 8 bring 8 warps from 22 to 18.

**Read once, read again** (`caches.mjs`; one warp, 32 neighbouring floats):

| Kernel | Cycles | L1 misses | L1 hits |
|---|---|---|---|
| Read once | 783 | 8 (4 read, 4 write) | 0 |
| Read, then the same address again | 872 | 8 | 4 |
| Read, then a line 16 KB away | 1,328 | 12 | 0 |
| Read with a stride of 32 floats | 807 | 36 (32 lines read, 4 write) | 0 |

A hit costs 89 cycles more, a miss 545. The 32 lines of the stride agree with the counts of stage A.

**Blocks find a place on an SM** (blocks of 1,024 threads; at most 2 fit on an SM, 2,048 threads):

| Blocks | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Cycles | 1,750 | 1,754 | 2,942 | 5,569 |

2 blocks run side by side on the 2 SMs; 4 share them; 8 wait and run in two rounds.

## Found, and needed before a release

1. **Registers.** The driver counts all registers that the PTX declares. In timing mode a block that does not fit
   by that count stopped the whole simulator; it now returns 701. 10 of the course's 106 ready-made kernels
   declare more than 64 registers, so none of them could run a block of 1,024 threads (768 at most). A count of
   the values alive at one time (`live-registers.mjs`, a prototype; checked by hand on two kernels) gives at most
   46 for the 106 kernels, so all fit. It must move into the driver, in C++.
2. **Copies take no time and do not pass the caches.** The driver writes memory directly, so every launch starts
   with an empty L2, and the first read of each line misses. A lesson must say so.
3. **The L1 cache is emptied between kernels** (`-gpgpu_flush_l1_cache 1`). The L2 is not.
4. **A launch stopped at the limit** leaves blocks in the model. The trial then refuses every later timed launch;
   a page must start a new simulator.
5. `-gpgpu_runtime_stat 0` divides by zero in the simulator; a very large interval works.

## Not done in this trial

- Which block went to which SM, and when; which warp issued in each cycle and why the others waited. The trial shows
  both only through cycles and the simulator's totals. Both need a hook in GPGPU-Sim (a patch).
- Two kernels at once; the register count in the driver; the cycles of each Python line.
- Numba and the page: `numba-runtime.py`, the launch report, the 107 old programs in timing mode, `simulated-gpu.so`
  and the browser suite. The trial ran the driver through `cuda-sim.js` only.
- A phone. A phone is slower than this machine; by how much was not measured.
- The clean-room comparison of the changed driver. The driver changed, so a separate agent must repeat it before
  any release. Whoever wrote this trial did not open the three NVIDIA-derived files.

## Run it

```sh
runtime/build.sh gpgpu-sim
node tests/timing-trial/run.mjs                 # chain, reads, blocks, again, limits
NUMBA_DOUBLE_PTX=FILE node tests/timing-trial/run.mjs limits   # with the course's kernel "double"
node tests/timing-trial/steps.mjs; node tests/timing-trial/steps-interval.mjs
node tests/timing-trial/caches.mjs; node tests/timing-trial/registers.mjs
node tests/timing-trial/live-registers.mjs FILE.ptx...
```

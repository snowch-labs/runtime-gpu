# Implementation notes: patches 0001–0013 (clean-room)

These notes record how `recipes/gpgpu-sim/patches/0001-*.patch` to
`0013-*.patch` were rewritten from
[`patches-spec.md`](patches-spec.md): what the implementer read, the choices
the specification left open, where the specification was wrong or unclear,
and how the result was checked.

## Statement

The implementer did not see the earlier patches 0001–0013 in any form: not
their files, not this repository's history before commit `8610f55`, not
other branches or worktrees, not the Python course or the script that
generated them, and not any tree built with them applied. The implementer
did not read GPGPU-Sim's NVIDIA-derived files (`libcuda/cuda_runtime_api.cc`,
`libcuda/cuda_api.h`, `src/cuda-sim/cuda-math.h`) or any NVIDIA header, nor
`docs/clean-room/implementation-notes.md` (the driver's notes). One search
listed file names in a forbidden location; see "Incident" below.

## How the patches were made

- A fresh shallow clone of GPGPU-Sim `c3eeb6d` from GitHub, in a new
  directory. Its first commit deletes the three NVIDIA-derived files with
  `git rm`, before anything else in the tree was opened.
- One commit per section of the specification (0001 to 0013), each written
  by hand against the BSD sources. Each commit message states the problem,
  what changed, and that the patch was written clean-room from the
  specification.
- `git format-patch --zero-commit --no-signature` writes the files, with the
  same author, date and numbering (`NN/16`) as the existing 0014–0016, so the
  series looks the same as before and is reproducible.
- 0014–0016 apply unchanged after the new patches (`git apply --check`, and
  every build below). They were not regenerated.

## Files read

- `docs/clean-room/patches-spec.md` (all of it, including §0 and D-1 to
  D-5).
- In this worktree, at `8610f55` or later: `recipes/gpgpu-sim/build.sh`,
  `recipes/gpgpu-sim/driver/` (`CMakeLists.txt`, `include/sim_driver.h`,
  `include/gpgpu_context.h`, `layer/driver.cc`), patches 0014–0016,
  `recipes/inputs.sh`, `recipes/libm/build.sh`, `recipes/nvptx/build.sh`,
  `recipes/python-packages/README.md` and `remove_nvidia_headers.py` (read
  only, not changed), `scripts/build.sh`, `check.mjs`, `manifest.mjs`,
  `assemble.mjs`, `test.sh`, `provenance-check.sh`, `tests/driver.test.mjs`,
  `tests/driver/kernels.ptx`, `tests/manifest.test.mjs`, `tests/host/`,
  `tests/numba-docs/`, `docs/clean-room/driver-spec.md` (its opening lines),
  and, to update them, `README.md`, `recipes/gpgpu-sim/README.md`,
  `recipes/gpgpu-sim/NOTICE` and `manifest.json`.
- GPGPU-Sim BSD sources in the fresh clone (and the identical files in the
  build trees this work created): `src/gpgpusim_entrypoint.cc`,
  `src/stream_manager.cc/.h`, `src/abstract_hardware_model.cc/.h`,
  `src/accelwattch/CMakeLists.txt`, `src/CMakeLists.txt`,
  `src/gpgpu-sim/gpu-sim.cc/.h`, `src/cuda-sim/cuda-sim.cc/.h`,
  `ptx_loader.cc`, `ptx_parser.cc`, `ptx.l`, `ptx.y`, `opcodes.def`,
  `opcodes.h`, `instructions.cc`, `ptx_ir.cc/.h`, `ptx_sim.cc/.h`,
  `memory.h`, `cuda_device_printf.cc/.h`, and `libcuda/gpgpu_context.h`.
- The spec-writer's clone `<work>/cleanroom/gpgpu-sim`:
  listed only.
- emsdk 3.1.58 (`emsdk_env.sh`, the compiler).
- the C course: `dist/cuda/worker.js` and `runner.js`, and in the scratch copy
  `<work>/runtime/cf` the `tools/run-lessons.mjs` script, the
  `site/cuda/worker.js`, `runner.js` and `runtime/runtime.json` files, and the
  lessons. The older module in `cf/site/cuda/sim` was not opened.
- The PTX ISA, for `copysign`, `neg`, `setp`, `cvta` and `%dynamic_smem_size`.
- Numba's sources were not needed and were not read.

## Choices left to the implementer

- **D-1 (0001): default.** The inline drain in `synchronize()` omits the
  max-cycle/instruction/CTA stop and `print_simulation_time()`.
- **D-2 (0009): default.** Warps waiting at the grid barrier are not
  counted against a CTA `bar.sync` among the block's other warps.
- **D-3 (0009): improved.** The intrinsics' return value (1 for
  `cudaCGGetIntrinsicHandle`, 0 for `cudaCGSynchronize`, with the size of
  the callee's return variable) is written at the return symbol's address
  plus the thread's local-memory stack pointer. In a kernel entry the stack
  pointer is 0, so the result is identical to the default there; inside a
  non-inlined device function the following `ld.param` now reads the value.
- **D-4 (0010): default.** The argument buffer is copied with length equal
  to the calling function's local frame size + 64.
- **D-5 (0010): default.** `%hd`/`%hhd` print the full 4-byte int.

## Where the specification was wrong or unclear

1. **0010, `%c` with a long modifier.** The specification formats long
   `d i o u x X c` "with the `ll` modifier". `%llc` is undefined in C. The
   patch reads the 8-byte value as specified but formats `c` with plain
   `%c`, passing the value as an int.
2. **0010, `vprintf` inside a device function.** The specification reads the
   two parameters of `vprintf` at their symbol addresses without the
   local-memory stack pointer, which is right when `printf` is called from a
   kernel entry (stack pointer 0) but not from a non-inlined device
   function. The patch follows the specification; the same reasoning as
   D-3 would apply. No test covers the device-function case.
3. **0002, suggested test.** `lookup_function("k")` asserts when the name is
   absent, so it cannot be used to show that a name is missing. The unit
   test uses the symbol table's `lookup()` instead. With
   `-save_embedded_ptx 1` the unpatched loader also writes and reads the
   file, so the "keep" check passes with or without the patch; only the
   default-mode check (stdin not read, file removed) separates them.
4. **0009, divergent-sync test.** A test that has each thread read a value
   written by a thread of the same branch in another block passes even
   without the pending-path move of 0007, because the branch already on top
   of the stack reaches the barrier. The test in `tests/patches.test.mjs`
   reads the value written by the other branch, and fails without the move.
5. **0011-b, flagged register construction.** The specification flags the
   way the test builds a `.b32` register with the high bit set as
   unverified. It was verified: without the fix, `setp.eq/ne` on `.b32`
   gives `[0,1,0]`, with it `[1,0,1]`, so the fallback was not needed.
6. **0012, the "no chatter" check.** A pattern containing "heap" matched the
   simulator's configuration output, so the test looks only for allocator
   failure messages (`double free`, `free(): invalid`, `heap corruption`,
   `Aborted`).
7. **0004.** The specification checks "no SSE flags under `emcmake`" but
   AccelWattch is not built by the recipe. `tests/sim-units/
   accelwattch-flags.sh` configures `src/accelwattch` on its own with
   CMake and counts the compile commands with SSE options.
8. Not a spec error: the pinned prebuilt `llvmlite-ir.zip` and Numba wheel
   (`recipes/python-packages`) were not available in this environment; see
   "Not verified".

## Verification

All on Ubuntu 24.04 x86_64 with emsdk 3.1.58.

- **Reproducibility.** `scripts/build.sh gpgpu-sim` in two new work
  directories (`pc-build1`, `pc-build2`) gives byte-identical outputs
  (`cmp`), and a third build (`pc-variant`) is identical too:

  | file | sha256 |
  |---|---|
  | `cuda-sim.js` | `a2d5f70094c435bf70441752417e86497fabb9ad78549b01a78019148bb851c5` |
  | `cuda-sim.wasm` | `4cec164c233523437cca5a1ad9353b4fd8175b92dda8e7f1229922a22a3ec2e7` |
  | `libcuda.so` | `c30b3eee07edb3667dcec520e5d85ddda6a9340c7faba81a72f7015e5aec75f8` |
  | `gpgpusim.config` | `fa8c9ed9c7e8f4982c7f3cb651e07bfcf68accc2861bc108e12ea5c7393971f5` |

- **`scripts/provenance-check.sh WORKDIR/gpgpu-sim`**: PASS.
- **`tests/driver.test.mjs`** (T-1 to T-29): 29/29 pass.
- **`tests/patches.test.mjs`** (new, through the driver): 17/17 pass.
- **`tests/sim-units.test.mjs`** (new, a harness linked with the
  simulator's libraries): 10/10 pass.
- **Each test fails without its patch.** Variant builds removed one patch's
  change at a time (or the named part of it) and reran the tests:

  | removed | result |
  |---|---|
  | 0001 | the inline-synchronise and stream-0 unit checks hang |
  | 0002 | the string loader parses the PTX on stdin; "keep" passes (item 3) |
  | 0003 | the stream-0 push check hangs; inline synchronise passes |
  | 0004 | under `emcmake`, 33 of 33 AccelWattch compile commands carry SSE options (patched: 0; native: 33) |
  | 0005 | the build fails (`uint64_t` overload redeclared, `execinfo.h` not found) |
  | 0006 lexer rules | `.common`, double literal, `copysign`, `%dynamic_smem_size` tests fail; T-9 prints `7 0.000000 text 0` |
  | 0007 pending-path move | divergent grid sync and the `simt_stack` unit check fail |
  | 0008 | one "PDOM analysis already done" line |
  | 0009 | all four 0009 tests, T-11 and T-12 fail |
  | 0009 slots (all blocks slot 0) | separate shared memory, divergent sync and early exit fail |
  | 0010 | every 0010 test, T-9 and T-25 abort the simulator |
  | 0011 | `neg` of +0 gives `0x0`; `setp` on `.b32`/`.b16` gives `[0,1,0]`; the `CmpOp` unit check fails |
  | 0012 | repeated `.param` calls give wrong values at the first launch; the `arg_buffer_t` unit check fails |
  | 0013 | the harness does not compile (`set_heap_base` missing) |

  A build without all of 0007 was not attempted: the driver sets
  `m_cooperative`, which 0007 adds, so it would not compile.
- **the C course.** The new `cuda-sim.js`/`cuda-sim.wasm`, copied into a scratch
  the site of the C course with its `runtime.json` checksums updated, pass the six
  lessons with `tools/run-lessons.mjs`.
- **The whole test suite, Numba documentation examples included.** With
  the nvptx and libm artifacts built in the same work directory (both
  match `manifest.json`), every `tests/*.test.mjs` was run the way
  `scripts/test.sh` runs them, with `NUMBA_DOCS_ALL=1` and an installed
  Chromium: 96 of 96 tests pass, among them all 26 documentation examples
  (the slow `test_montecarlo.py` and `random_pi.py` too), `kernel_print.py`
  and `memory_dynshared.py` with their exact output, and `test_cg.py` and
  `cg_max_blocks.py`. The only difference from `scripts/test.sh` is the
  checksum override described below.

## Not verified

- The pinned Numba wheel and `llvmlite-ir.zip` of `recipes/python-packages`
  are not in this environment. Rebuilt ones differ in bytes, so
  `scripts/assemble.mjs` (and therefore `scripts/test.sh`) refuses them as
  they stand (`Unexpected checksum for llvmlite-ir.zip`). The suite was run
  with a copy of `scripts/test.sh` that, in the staged copy only, records
  their sha256 (and that of the `llvmlite.zip` assembled from the zip) in
  `manifest.json` before assembling; the repository's `manifest.json` was
  not changed for them. The rebuilt Numba wheel is 0.68.1 without NVIDIA's
  `cuda_fp16` headers, as the pinned one is; the rebuilt `llvmlite-ir.zip`
  has 13 members where the pinned one has 14. A run with the pinned files
  remains to be done.
- Behaviour on a native (non-Emscripten) build, apart from the AccelWattch
  CMake check.
- `printf` and the cooperative-groups intrinsics called from a non-inlined
  device function (spec item 2 above).

## Incident

While looking for the prebuilt Python wheels, a `find` over `/` (pruning
every forbidden location by name) listed file names under this session's
scratch directory, where an earlier session had left a Python course
checkout and some `dist-*` directories. Only names were printed (for
example `vendor/llvmlite-ir.zip`); no file there was opened, read or used,
and none of the names relate to the patches. Later searches excluded that
directory.

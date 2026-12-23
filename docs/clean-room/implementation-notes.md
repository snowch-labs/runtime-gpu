<!-- SPDX-License-Identifier: MIT -->
<!-- Written clean-room from docs/clean-room/driver-spec.md (the implementer's record). -->

# Clean-room driver: implementation notes

This file records how `recipes/gpgpu-sim/driver/`, patches 0014 to 0016,
`scripts/provenance-check.sh` and `tests/driver.test.mjs` were written: what
the implementer read, the decisions taken on the specification's OPEN items,
the gaps found in the specification, and the provenance statement.

The implementer worked only from [`driver-spec.md`](driver-spec.md) and the
sources the task allowed.

## Provenance statement

The implementer did not open, read, grep, diff or copy from any of these:

- GPGPU-Sim's `libcuda/cuda_runtime_api.cc`, `libcuda/cuda_api.h` and
  `src/cuda-sim/cuda-math.h`, in any copy. Every GPGPU-Sim checkout the
  implementer made deleted these three files in the same command that checked
  the commit out, before anything in the tree was read. GPGPU-Sim's own
  `libcuda/gpgpu_context.h` and the rest of `libcuda/` and `libopencl/` were
  not read either; `build.sh` deletes them and the driver supplies its own
  `gpgpu_context.h`.
- Any NVIDIA CUDA header or toolkit file (`cuda.h`, `cuda_runtime*.h`,
  `driver_types.h`, `vector_types.h`, `cuda_fp16*` and so on) and any
  `nvidia-*` wheel. None was installed. The driver's `driver_types.h`,
  `vector_types.h` and `builtin_types.h` are written from the specification
  and from what GPGPU-Sim's BSD sources use.
- The earlier driver and its surroundings: `platform/devices/gpu/recipes/gpgpu-sim/cuda-interface/`,
  `platform/docs/extraction-gpu.md` and the history of `platform/devices/gpu`
  in the shared repository; `<work>/gpu/`; the work
  folder's `probe/` directory; the Python course's `tools/gpgpu-sim/` and `vendor/`;
  `<work>/ref/`.
- In the C course: `tools/cuda/`, `dist/cuda/sim/` and the contents of
  `dist/cuda/notices/`. In `<work>/scan/cuda-sim-wasm`: `experiment/patches/`.

No forbidden file was opened, and none was read in a way that showed its
content. One incident is recorded: while looking for CUDA lesson programs, a
recursive `grep -rl "__global__"` was run over the C course's `dist/`, which
also scanned `dist/cuda/sim/` and `dist/cuda/notices/`. The matches were
filtered out of the output before display (only paths outside those two
directories could print, and none did), so no name or content from them was
seen. No file was written after it that could depend on it. Later searches
excluded those directories. The work-in-progress directories of other
sessions found under `<work>/` were not opened.

Patches 0001 to 0013 were already in this repository and were explicitly
allowed. Their commit messages named the earlier driver's directory; those
message lines were reworded without changing any diff.

## What the implementer read

**Specification:** `docs/clean-room/driver-spec.md`, all of it.

**GPGPU-Sim `c3eeb6d`** (BSD), in clones under `<work>/runtime/`
with the three files deleted first:

- `src/cuda-sim/`: `ptx.y`, `ptx.l` (directive and literal rules),
  `ptx_ir.h`, `ptx_ir.cc` (symbol tables, `type_decode`, `ptx_version`),
  `ptx_parser.cc`, `ptx_loader.h`, `ptx_loader.cc`, `ptx_sim.h`,
  `cuda-sim.h`, `cuda-sim.cc` (memory functions, `main_func`, `init_grid`),
  `instructions.cc` (conversions, `call_impl`, `shfl_impl`, `mma`, `match`),
  `cuda_device_runtime.h`, `cuda_device_runtime.cc`, `memory.h`,
  `CMakeLists.txt`;
- `src/`: `abstract_hardware_model.h`, `abstract_hardware_model.cc`,
  `gpgpusim_entrypoint.h`, `gpgpusim_entrypoint.cc`, `stream_manager.cc`,
  `option_parser.h`, `CMakeLists.txt`;
- `src/gpgpu-sim/`: `gpu-sim.h`, `gpu-sim.cc` (accessors, `functional_launch`,
  power-model sites), `shader.cc` (grep), `power_stat.h` (includes),
  `CMakeLists.txt`; `src/intersim2/CMakeLists.txt`; `src/accelwattch/`
  (CMake and the `MAX` definition);
- top level: `CMakeLists.txt`, `gpgpusim_check.cmake`, `version`,
  `configs/tested-cfgs/SM80_A100/gpgpusim.config`.

**Numba 0.68.1** source (`<work>/cleanroom/numba-src/`):
`numba/cuda/cudadrv/driver.py`, `drvapi.py`, `enums.py` (signatures and
constants the specification cites).

**This repository:** `src/` (in particular `numba-runtime.py`,
`wasm-compiler.mjs`), `tests/` (in particular `numba-docs.test.mjs`),
`presets/`, `scripts/`, `package.json`, `recipes/inputs.sh`, the nvptx,
libm and python-packages recipes, `recipes/gpgpu-sim/patches/*`,
`recipes/gpgpu-sim/build.sh`; and, only to rewrite their passages about the
earlier driver, `README.md`, `recipes/gpgpu-sim/README.md`,
`recipes/gpgpu-sim/NOTICE`, `licenses/NOTICES.md` and `manifest.json`. They
were not used as a design source.

**the C course:** `dist/cuda/worker.js`, `dist/cuda/runner.js`,
`docs/gpu/cuda-runtime.md`, and a directory listing of `dist/`. Its
`dist/cuda/include/cuda_runtime.h` (allowed) was not needed and not read.

**Toolchain:** Emscripten 3.1.58's own system headers (to check that
`math.h` declares what `cuda-math.h` uses), and the PTX ISA.

## Decisions on the OPEN items

The specification's recommendation was followed in every case; where the
recommendation left a choice, the choice is given.

| Item | Decision |
| --- | --- |
| O-1 | Five parameters; the flags are ignored. |
| O-2 | `links` bits are visible ordinals: bit (a·2 + b) means ordinal a can access ordinal b. |
| O-3 | Counters start at 0, except two that start at 1 because GPGPU-Sim treats 0 as "none": the symbol uid (asserted above 0 when registers are set) and the kernel uid (the stream manager ignores uid 0). |
| O-4 | 12020. |
| O-5 | `cuInit` returns SUCCESS with zero visible devices; the count is 0. |
| O-6 | `GPGPU-Sim`. |
| O-7 | The ASCII bytes `sim-gpu-slot` followed by `00 00 00 0N` for slot N (`GPU-73696d2d-6770-752d-736c-6f7400000000` for slot 0). |
| O-8 | Bus = slot + 1, domain 0, device 0. |
| O-9 | L2 = channels × sub-partitions per channel × lines × line size of the L2 configuration; bus width from the configuration (`-gpgpu_n_mem` × bus width × 8); precision ratio 2; opt-in shared memory equal to attribute 8. |
| O-10 | Every device value is read through the simulator's accessors or the configuration; the shipped configuration is SM80_A100 without its comment lines, so the SM80 values of the tests apply unchanged. |
| O-11 | Yes: releasing the primary context to zero frees its allocations and modules. |
| O-12 | INVALID_CONTEXT. |
| O-13 | The abort on a PTX syntax error is accepted; no simulator change. |
| O-14 | No reclaiming on unload. |
| O-15 | The sum of the `.reg` declaration counts of each entry, capped at 255. |
| O-16 | SUCCESS. |
| O-17 | The requested size. |
| O-18 | SUCCESS unless the simulator detects a fault. |
| O-19 | `-gpgpu_occupancy_sm_number` from the configuration if present, else 80. |
| O-20 | Patches 0007 and 0009 (cooperative launches run with every block resident and a grid barrier); the driver sets `m_cooperative` on the kernel. |
| O-21 | Host monotonic clock (`std::chrono::steady_clock`). |
| O-22 | Peer access is not enforced for kernel loads and stores; only copies check it. |
| O-23 | NOT_SUPPORTED. |
| O-24 | Fresh allocations read as zero; only 4 KB blocks that hold a non-zero byte are written, so untouched simulator pages stay unallocated. |
| O-25 | The limit is checked; the size is passed to the kernel (`m_dynamic_smem`). T-10 passes. |
| O-26 | No enumerators beyond those the specification lists were needed. |
| O-27 | Patch 0014: guard the power-model call sites in the BSD source, define `MAX` where the power headers used to supply it, and leave AccelWattch out of the build. |
| O-28 | The configuration is embedded at build time at `/sim/gpgpusim.config` (`--embed-file`). |
| O-29 | Memory growth allowed (`-sALLOW_MEMORY_GROWTH=1`). |
| O-30 | Accepted: PTX 6.0 `sm_70` from clang 18 (`tests/driver/kernels.ptx`) and from LLVM 23.1.0's NVPTX backend (this repository's nvptx build) for six C-course style programs run through the C course's unmodified worker (see Verification). |
| O-31 | `cuCtxSetCurrent` replaces the top of the stack; NULL pops; with an empty stack it pushes. |
| O-32 | Covered by T-26 with atomics and `shfl.sync` written for the tests (`tests/driver/cuda-lite.h`), not with the C course's `cuda_runtime.h`, which was not read. |

## Gaps found in the specification

Each was resolved from GPGPU-Sim's BSD sources, not from memory of any other
implementation.

1. **PTX version lookup.** `symbol_table::get_ptx_version()` and
   `get_sm_target()` consult the root table of the chain. A per-module table
   under a shared base table therefore reports the base table's version,
   which is unset (`ptx_version::ver()` asserts). The driver reads the
   `.version` and `.target` directives of each image itself and sets them on
   the base table before `set_kernel_info` and before each launch.
   `ptx_version::set_target` scans an unsigned number, so the driver passes
   the digits only (`70`).
2. **Functional launch.** In functional mode, `gpgpu_sim::functional_launch`
   must be called before `gpgpu_opencl_ptx_sim_main_func` and
   `finish_functional_sim` after it; without them `shfl.sync` and `mma`
   assert that the warp is not empty (T-26).
3. **Negative decimal floating-point literals.** GPGPU-Sim's lexer rejects
   `-2.0` in an initialiser such as `{1.5, -2.0}` and aborts (T-16).
   Patch 0016 accepts an optional minus sign.
4. **cvt saturation of NaN.** `.sat` must give +0.0 for NaN; GPGPU-Sim tested
   for NaN first. Patch 0015 applies `.sat` first for f2f and d2d.
5. **Validity of a copy.** The specification's rule ("within the requested
   size of one allocation") was applied literally: the 256-byte rounding of
   an allocation is not part of it.
6. **Configuration comments.** The driver's own reader of
   `gpgpusim.config` strips `#` comments and takes the last occurrence of an
   option, as GPGPU-Sim's option parser does. The shipped configuration has
   its comment lines removed (they hold prose and links only).
7. **Kernel names.** GPGPU-Sim's lexer treats instruction names (`add`,
   `vadd`…) as opcodes, so a kernel cannot be called that. This is a
   simulator limitation, not a driver one; the tests avoid such names.

## Verification

- Two clean builds in different directories gave byte-identical outputs
  (`libcuda.so` `f5561dec…`, `cuda-sim.js` `a2d5f700…`, `cuda-sim.wasm`
  `c7b94fdc…`, `gpgpusim.config` `fa8c9ed9…`); `scripts/check.mjs gpgpu-sim`
  and `scripts/provenance-check.sh` pass.
- `tests/driver.test.mjs`: T-1 to T-29 pass. The repository's whole suite,
  including `tests/numba-docs.test.mjs` with `NUMBA_DOCS_ALL=1`, passes (69
  tests) against a runtime assembled from these builds; the Numba wheel and
  `llvmlite-ir.zip` were rebuilt locally, so the stage copy of
  `manifest.json` took their checksums (the pinned containers were not
  reproducible, as `manifest.json` already notes).
- the C course: a scratch copy of its `dist/` (without `cuda/sim/` and
  `cuda/notices/`), with `cuda-sim.js`/`cuda-sim.wasm` as the simulator,
  ran six lesson-style programs (printf, vector add, atomicAdd,
  `__shfl_down_sync`, shared-memory tiles with `__syncthreads`, and an
  out-of-bounds write) with the expected output. Its NVPTX asset was this
  repository's nvptx build behind a small adapter that writes the kernel
  parameter list the worker expects, because the C course's pinned NVPTX build
  could not be fetched. `dist/` holds no CUDA lessons yet, so the programs
  were written for the check.

## Deviations

- File headers: CMake and shell files carry the copyright and clean-room
  lines with `#`, Markdown files in HTML comments; C and C++ files use `//`.
- The commits were made in logical steps, but a harness process on the
  machine committed and pushed periodic "Work in progress: clean-room driver
  snapshot" commits that took in some of the changes before the logical
  commit was made.

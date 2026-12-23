<!-- SPDX-License-Identifier: MIT -->
<!-- Written clean-room from docs/clean-room/patch-0017-spec.md (the implementer's record). -->

# Patch 0017 (`wmma.mma` with FP16 operands): implementation notes

This file records how
`recipes/gpgpu-sim/patches/0017-wmma.mma-decode-FP16-fragment-elements-from-their-bits.patch`
and its tests in `tests/patches.test.mjs` were written: the provenance
statement, what the implementer read, the cause found, the choices made, the
forms of `wmma` checked and the verification.

The implementer worked only from [`patch-0017-spec.md`](patch-0017-spec.md),
section 0 of [`patches-spec.md`](patches-spec.md), this repository and the
sources the specification allows.

## Provenance statement

The implementer did not open, read, grep, diff or copy from any of these:

- GPGPU-Sim's `libcuda/cuda_runtime_api.cc`, `libcuda/cuda_api.h` and
  `src/cuda-sim/cuda-math.h`, in any copy, nor the rest of GPGPU-Sim's
  `libcuda/` and `libopencl/`. The GPGPU-Sim trees read were the build
  trees `recipes/gpgpu-sim/build.sh` makes, from which those files are
  deleted in the same step that checks the commit out
  (`BUILD-A/gpgpu-sim/gpgpu-sim`, built earlier by the same recipe, and
  `BUILD-0017/gpgpu-sim/gpgpu-sim`, built for this patch). A `git
  status --short` and a `git diff --stat` in the first tree listed the
  names of the deleted files (no content); a scratch copy of the second
  tree, used to produce the patch with `git diff`, was committed with
  `git add -A`, which only records those files as absent.
- Any NVIDIA CUDA header or toolkit file (`cuda.h`, `mma.h`, `cuda_fp16*.h`,
  `crt/`…) or `nvidia-*` package. None is installed or was looked for.
- Any earlier simulator build or its patches: the older private copies of
  this project, two other working copies, and the other worktrees
  beside this one (the C course, an older C++ course, the Python course,
  another course, the shared repository, the other
  earlier runtime checkout), other sessions' scratch files, and
  `BUILD-A/stage` and `BUILD-A/inputs`.

No forbidden file was opened, and no search ran over a directory that holds
one. No incident to record.

## What the implementer read

**Specifications:** `docs/clean-room/patch-0017-spec.md` (all),
`docs/clean-room/patches-spec.md` (the introduction and section 0, and the
start of the patch 0001 section that follows it on the same screen),
`docs/clean-room/implementation-notes.md` (all, for the form of this record).

**This repository:** `recipes/gpgpu-sim/build.sh`, `patches/0014`–`0016`
(format), `NOTICE`, `README.md` (the patch list),
`recipes/gpgpu-sim/driver/layer/driver.cc` (the launch function, to see
that the driver always runs kernels in functional mode), `scripts/build.sh`,
`scripts/manifest.mjs` (header), `scripts/test.sh`,
`scripts/assemble.mjs` (header), `scripts/provenance-check.sh` (header),
`tests/patches.test.mjs`, `tests/sim-units.test.mjs` and
`tests/driver.test.mjs` (headers), `tests/device-config.test.mjs` and
`tests/browser-support.mjs` (to see why one test could not run),
`manifest.json`, the top-level `README.md` (patch paragraph) and
`licenses/NOTICES.md` (its list of notices).

**GPGPU-Sim `c3eeb6d`** (BSD), in the build trees named above:

- `src/cuda-sim/instructions.cc`: the include block,
  `thread_group_offset`, `acc_float_offset`,
  `ptx_thread_info::set_wmma_vector_operand_values`, `mapping`,
  `mma_impl`, `mma_st_impl`, `mma_ld_impl`, `f2f` and the FP16 case of
  `f2x`, and a grep for `f16` and for `reinterpret_cast<half`;
- `src/cuda-sim/ptx_sim.h`: the `GCC_VERSION` macro and `union ptx_reg_t`;
- `src/cuda-sim/half.h` (half 1.12.0, MIT, Christian Rau): its licence
  header, and greps and short excerpts for `float2half`, `half2float`,
  `binary_t`, `uint16` and `HALF_ROUND_TIES_TO_EVEN`;
- `src/cuda-sim/cuda-sim.cc`: a grep for `PTX_SIM_MODE_FUNC` (one line).

**Toolchain:** Emscripten 3.1.58's predefined macros (`em++ -dM -E`), for
`__GNUC__`, `__GNUC_MINOR__` and `__GNUC_PATCHLEVEL__`.

**Other:** the baseline module `BUILD-A/artifacts/cuda-sim.js` and
`cuda-sim.wasm` (this repository's own build output), run by the tests; its
`libcuda.so` checksum.

The PTX ISA and IEEE 754 binary16 were used from the implementer's own
knowledge; no document was fetched.

## The cause

Two faults in `mma_impl` (`src/cuda-sim/instructions.cc`), both in how it
turns the bits of FP16 fragment elements into values:

1. **The bits were used as an address.** For each 16-bit element of an A, B
   (or FP16 C) fragment, `mma_impl` put the element's bits in an `int` and
   then cast that integer, not its address, to `half *` and read through it.
   So 1.0 (`0x3C00`) read whatever was stored at address `0x3C00`. Natively
   such a low address faults; in wasm32 it is valid linear memory (the data
   and stack region), so the product silently used unrelated bytes: 0.0
   (address 0) gave 0, every other value gave garbage, exactly the
   specification's table. The C fragment in FP32 does not go through this
   path, which is why C was applied exactly. Scalar `cvt.f32.f16` decodes the
   bits with `half2float` (in `f2f`), which is why it was right.
2. **`ptx_reg_t::f16` is a float under clang.** `ptx_sim.h` declares the
   member as `half` only when `GCC_VERSION`, computed from `__GNUC__`,
   `__GNUC_MINOR__` and `__GNUC_PATCHLEVEL__`, is 40700 or more; otherwise
   as `float`. Emscripten's clang reports GCC 4.2.1 (40201), so in this build
   `f16` is a 32-bit float. `mma_impl` kept the matrices in `.f16` and built
   an FP16 result (`.f16.f16`, `.f16.f32`) by masking the low 16 bits of the
   member's storage: in this build those are low mantissa bits of a float,
   not binary16 bits. (It also summed in `half` arithmetic where `f16` is a
   `half`.)

A third, separate inconsistency was found and fixed in the same place,
because the FP16-accumulator forms depend on it: `mma_ld_impl` packed FP16
element 2i in the high half of a register and 2i+1 in the low half, and
`mma_impl` read A, B and C that way; but `mma_impl` packed its FP16 result
with element 2i in the low half, the order `mma_st_impl` reads. So an FP16
result fed back as the accumulator of another `wmma.mma` (the usual loop),
or an FP16 C loaded with `wmma.load.c` and stored with `wmma.store.d`, had
the two elements of each register swapped.

## The patch

One file, `src/cuda-sim/instructions.cc`:

- Two helpers before `mma_impl`: `wmma_f16_element` takes element n of a
  fragment from its register (bits 0–15 for even n, 16–31 for odd n) and
  decodes it with `half_float::detail::half2float<float>`;
  `wmma_f16_bits` encodes an FP32 value with
  `half_float::detail::float2half<std::round_to_nearest>`.
- `mma_impl` holds A, B, C and D as `float` matrices. A, B and an FP16 C are
  decoded with `wmma_f16_element`; an FP32 C is taken from `.f32` as before.
  Each element of D is the sum over k (0 to 15, in order) of
  `A[i][k] * B[k][j]` in FP32, plus `C[i][j]`. An FP32 D is written to
  `.f32`; an FP16 D is rounded once with `wmma_f16_bits` and packed with
  element 2i in the low half, as before. The debug prints
  (`debug_tensorcore`) print the same matrices from the floats. The fragment
  mapping (`mapping`), the per-thread loops and the choice of warp for
  functional and performance mode are unchanged.
- `mma_ld_impl` packs FP16 elements with 2i in the low half and 2i+1 in the
  high half, the order `mma_impl` and `mma_st_impl` now share; its debug
  print decodes the element with `half2float` instead of reading `.f16`.

`ptx_reg_t` itself is not changed: every other instruction keeps its
behaviour (specification section 2).

## Choices

| Item | Choice |
| --- | --- |
| Where to fix | In `mma_impl` and `mma_ld_impl`, decoding from bits, rather than changing `GCC_VERSION` or `ptx_reg_t`, which every FP16 instruction uses. |
| Accumulation | FP32, k in increasing order, C added last; an FP16 result is rounded once at the end (the specification asks for FP32 products and sums). |
| Rounding to FP16 | `float2half<std::round_to_nearest>` of GPGPU-Sim's half library. With the library's default `HALF_ROUND_TIES_TO_EVEN 0`, exact ties round away from zero, not to even; the same library and default serve the rest of the simulator. The tests use exact values only. |
| Register order of FP16 fragments | Element 2i in bits 0–15, 2i+1 in bits 16–31, as for the PTX `.f16x2` type and as `wmma.mma`'s FP16 result and `wmma.store.d` already used. Only `wmma.load` changed order; fragment contents are opaque in PTX. |
| Patch subject and header | `[PATCH 17/17]`, same author line and date as 0014–0016. |

## Forms of `wmma` checked

All `m16n16k16`, A and B `.f16`, in functional mode through the driver
(`tests/patches.test.mjs`, tests named `0017`); every one failed before the
patch and passes after it:

| Form | Layouts (A.B) | `ldm` | Test |
| --- | --- | --- | --- |
| `.f32.f32`, LLVM's tile kernel (C zero in `.b32` registers from local memory) | row.row | 16 | spec table: a = 0, 1, 2, 3, 0.5, −1 |
| same kernel, A/B registers `.f16x2` and C/D `.f32` | row.row | 16 | checked by hand once (not kept as a test) |
| `.f32.f32`, C = 0 | row.row | 16 | spec test 2 |
| `.f32.f32`, C[i][j] = i − j via `wmma.load.c…f32` | row.row, row.col, col.row, col.col | 16 | spec tests 3, 4 |
| `.f32.f32` | row.row, col.col | 32 (padding 5.0; D's padding checked untouched) | spec test 5 |
| `.f16.f16` (C via `wmma.load.c…f16`, D via `wmma.store.d…f16`) | row.row (`ldm` 16); row.col and col.row (`ldm` 32) | 16, 32 | spec test 6 |
| `.f32.f16` and `.f16.f32` (mixed) | row.row | 16 | extra |
| result fed back as C: `.f32.f32` then `.f32.f32`; `.f16.f16` then `.f16.f16` | row.row | 16 | extra (would catch the element-order swap) |

A, B = ((3i + k) mod 7) − 3 and ((2k + 3j) mod 5) − 2; expected values are
computed in the test and compared bit for bit (FP32 bits, or binary16 bits
for an FP16 D). The `.f16x2` declaration check was run once with a copy of
the test file and then deleted.

Performance mode: the driver always launches in functional mode
(`driver.cc` calls `functional_launch`), so it is not reachable through the
module. A copy of the tests with `PTX_SIM_MODE_FUNC=0` passed, but it still
ran functionally. The patch does not touch the code that depends on the mode
(the warp index and the timing addresses).

## Verification

- Baseline: a build of the unpatched recipe in `BUILD-0017` reproduced
  the recorded artifacts byte for byte (`libcuda.so` `c30b3eee…`,
  `cuda-sim.js` `a2d5f700…`, `cuda-sim.wasm` `4cec164c…`). The 14 new tests
  all fail against it.
- After the patch (`scripts/build.sh gpgpu-sim BUILD-0017`, with
  `EMSDK_DIR` naming an emsdk the same recipe installed, checked against the
  pins):

  | Artifact | sha256 |
  | --- | --- |
  | `libcuda.so` | `719f2535542668d5eff36c08bf271726bb78355d997d2d35596761011bc7b70f` |
  | `cuda-sim.js` | `a2d5f70094c435bf70441752417e86497fabb9ad78549b01a78019148bb851c5` (unchanged) |
  | `cuda-sim.wasm` | `f912fce48ec711f37daeb678a0f05edaceee9229f64ae21314db6be6cd59b32a` |
  | `gpgpusim.config` | `fa8c9ed9c7e8f4982c7f3cb651e07bfcf68accc2861bc108e12ea5c7393971f5` (unchanged) |

  A second build gave the same bytes. `scripts/check.mjs gpgpu-sim` and
  `scripts/provenance-check.sh` pass; 0001–0016 apply unchanged.
- `tests/patches.test.mjs` with `PATCHES_TEST_ONLY=0017`: 14 pass.
- Every test file except `tests/numba-docs.test.mjs`, from a stage copy
  as `scripts/test.sh` makes it, with `GPGPUSIM_ARTIFACTS` and
  `GPGPUSIM_WORKDIR` set: 78 tests, 77 pass, including T-1 to T-29 and the
  sim-unit tests. The one failure, and `tests/numba-docs.test.mjs`, need the
  assembled runtime (`scripts/assemble.mjs`), which needs the prebuilt
  Python packages (`WORKDIR/inputs`) and, for the browser test, Chromium; the
  implementer was not allowed to use the existing prebuilt inputs and did
  not rebuild them, so these were not run. Neither uses `wmma`.

## Found and not changed

Because `ptx_reg_t::f16` is a float in this build (cause 2), scalar FP16
arithmetic that goes through `.f16` is wrong too: before and after this
patch, `add.f16` of 2.0 and 2.0 gives `0x8000` and `mul.f16` gives `0x0000`
(both should be `0x4400`). It is outside this specification, which requires
every other instruction to behave as before, and is left for a separate
change.

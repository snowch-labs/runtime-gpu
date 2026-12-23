<!-- SPDX-License-Identifier: MIT -->

# Behavioural specification of GPGPU-Sim patch 0018: scalar and packed FP16 arithmetic

Clean-room specification for a new patch, `recipes/gpgpu-sim/patches/0018-…`,
in the `earlier runtime` repository. It follows
[`patches-spec.md`](patches-spec.md): the same base, the same constraints
(its section 0) and the same rules for the implementer.

- This document holds no code from GPGPU-Sim and no diff lines. It was
  written from black-box runs of the built module (below), without reading
  GPGPU-Sim's sources.
- "Before" means GPGPU-Sim `c3eeb6d` with patches 0001–0017, as built by
  `recipes/gpgpu-sim/build.sh` at earlier runtime `61b70ac`
  (`cuda-sim.wasm` sha256 `f912fce4…`). "After" means the behaviour the new
  patch must produce.

## 1. The fault

PTX instructions that compute on FP16 values (`.f16` and the packed `.f16x2`)
give wrong results or abort the module. Observed through the driver API, in
functional mode (`PTX_SIM_MODE_FUNC=1`), with one thread. Each kernel loads two
FP16 values `a` and `b` with `ld.global.b16`, applies one instruction, and
stores one 16-bit result with `st.global.b16`:

```
.visible .entry k(.param .u64 a, .param .u64 o) {
  .reg .b64 %rd<3>; .reg .f16 %h<5>; .reg .f32 %f<2>; .reg .b32 %r<3>; .reg .pred %p<2>;
  ld.param.u64 %rd1, [a]; ld.param.u64 %rd2, [o];
  ld.global.b16 %h1, [%rd1]; ld.global.b16 %h2, [%rd1+2];
  add.f16 %h3, %h1, %h2;            // the instruction under test
  st.global.b16 [%rd2], %h3; ret;
}
```

For the packed forms the kernel packs `{a, b}` with `mov.b32 %r1, {%h1, %h2}`,
applies the instruction to `%r1`, and unpacks the low (or high) half with
`mov.b32 {%h3, %h4}, %r2`.

The results are the same whether the 16-bit registers are declared `.f16` or
`.b16` (LLVM's NVPTX back end declares `.b16`). Results as FP16 bits, for the
pairs (a, b) = (2, 2), (1, 0.5) and (−3, 1):

| Instruction | Expected | Observed |
|---|---|---|
| `add.f16` and `add.rn.f16` | `4400` `3E00` `C000` | `8000` `7400` `FE00` |
| `sub.f16` | `0000` `3800` `C400` | `0000` `0400` `8600` |
| `mul.f16` | `4400` `3800` `C200` | `0000` `0000` `0000` |
| `fma.rn.f16 d, a, b, a` | `4600` `3E00` `C600` | `4000` `3C00` `C200` (returns `a`) |
| `neg.f16` | `C000` `BC00` `4200` | `4000` `3C00` `C200` (returns `a`) |
| `abs.f16` | `4000` `3C00` `4200` | aborts: assertion failed in `abs_impl` |
| `min.f16` | `4000` `3800` `C200` | aborts: assertion failed in `min_impl` |
| `max.f16` | `4000` `3C00` `3C00` | aborts: assertion failed in `max_impl` |
| `setp.lt.f16` then `selp.b16 …, 1, 0` | `0` `0` `1` | aborts: assertion failed in `CmpOp` |
| `cvt.f32.f16` then `cvt.rn.f16.f32` (round trip of `a`) | `4000` `3C00` `C200` | `0000` `0000` `0000` |
| `cvt.rn.f16.f32` of `0f3EAAAAAB` (1/3) | `3555` | `A000` |
| `add.f16x2` (a+a, low half) | `4400` `4000` `C600` | `4000` `3C00` `C200` (returns the input) |
| `add.f16x2` (b+b, high half) | `4400` `3C00` `4000` | `4080` `3880` `3C80` |
| `mul.f16x2` (a×a, low half) | `4400` `3C00` `4880` | `8020` `781C` `8526` |
| `fma.rn.f16x2` (a×a+a, low half) | `4600` `4000` `4600` | `A020` `3D01` `C50A` |
| `neg.f16x2` (low half) | `C000` `BC00` `4200` | `4000` `3C00` `C200` (returns the input) |

Instructions that work before, and must keep working:

- `mov.b16`, `ld.global.b16`, `st.global.b16` (the bits pass through
  unchanged).
- `cvt.f32.f16` of the same bit patterns, stored as FP32 (0, 1, 2, 3, 0.5, −1
  are exact).
- `wmma` with FP16 operands, as fixed by patch 0017.

The aborts end the whole module (`Aborted(Assertion failed …)`), so a
learner's program that uses `__half` comparisons, `__hmin`, `__hmax` or
`__habs` stops instead of running.

Where the faults come from is for the implementer to find. They may share a
cause with patch 0017 (see `patch-0017-implementation-notes.md`, which the
implementer may read) or have others. The patch must fix the causes, not the
symptoms: no special case for particular values.

## 2. Required behaviour (After)

The PTX ISA defines each instruction below. An FP16 value is an IEEE 754
binary16 value held in the low 16 bits of a register (or, for `.f16x2`, two
such values, the first operand of `mov.b32 {lo, hi}` in bits 0–15 and the
second in bits 16–31, each lane computed independently).

| Instructions | Required result |
|---|---|
| `add`, `sub`, `mul` `.f16` / `.f16x2`, with no rounding modifier or `.rn` | The exact result rounded once to binary16, round to nearest, ties to even |
| `fma.rn.f16` / `.f16x2` | `a × b + c` computed exactly and rounded once to binary16, nearest even |
| `neg.f16` / `.f16x2` | `a` with its sign bit inverted |
| `abs.f16` / `.f16x2` | `a` with its sign bit cleared |
| `min.f16` / `max.f16` (and `.f16x2`) | The smaller or larger operand. If exactly one operand is NaN, the other operand. If both are NaN, a NaN. `min(−0, +0)` is −0 and `max(−0, +0)` is +0 |
| `setp.CmpOp.f16` (and `.f16x2` with two predicates, if the parser accepts it) | The IEEE comparison for every `CmpOp` the ISA lists for floating point: `eq ne lt le gt ge`, the ordered tests, and `equ neu ltu leu gtu geu num nan`. Ordered comparisons with a NaN operand are false, unordered ones true |
| `cvt.rn.f16.f32`, `cvt.rn.f16.f64` | Round once to binary16, nearest even; overflow to ±infinity; values below the normal range become subnormals or ±0 |
| `cvt.f32.f16`, `cvt.f64.f16` | Exact (as before for `cvt.f32.f16`) |
| `cvt` between `.f16` and the integer types (`.rni`, `.rzi`, `.rmi`, `.rpi` for float to integer, `.rn` for integer to `.f16`) | As the ISA defines, with saturation to the integer range for float to integer |

For all of these:

- Infinities, subnormals and signed zeros give the IEEE results. A NaN result
  is any NaN (the tests check only that the bits are a NaN, except for `neg`
  and `abs`, which keep the payload).
- `.ftz` and `.sat` forms, where the parser accepts them for `.f16`, follow
  the ISA: `.ftz` flushes subnormal inputs and results to sign-preserving
  zero; `.sat` clamps the result to [0.0, 1.0], NaN becoming +0.
- No instruction in the table aborts the module for any input.
- `.bf16` and `.bf16x2` forms are out of scope. If the parser accepts them,
  they must not get worse.
- Every other instruction behaves as before. Performance mode is not required
  to change, but must not break if it shares the code.

If an instruction in the table is not accepted by the parser at all, the
implementer records it in the implementation notes, and the patch does not
need to add it. An instruction that is accepted must behave as above.

## 3. Acceptance tests

Add them to `tests/patches.test.mjs`, named for patch 0018, using its
existing `newSim` helper and PTX given inline in the test file (written by
the implementer or produced by the repository's LLVM, not copied from
anywhere else). Expected values are computed in the test on the CPU:

- For `add`, `sub`, `mul` and `fma`, decode the binary16 inputs to JavaScript
  numbers (doubles). Compute the result in double, which is exact for these
  inputs. Then round once to binary16, nearest even, with a helper written in
  the test.
- For `cvt.rn.f16.f32`, round the FP32 value once to binary16 in the same
  way.

Tests:

1. The table in section 1: every row gives the expected value, with `.f16`
   and with `.b16` register declarations.
2. For each of `add`, `sub`, `mul`, `fma.rn` (`.f16`, and both lanes of
   `.f16x2`), a set of at least 200 input pairs (or triples). The set
   includes ±0, the smallest and largest subnormal, the smallest normal, 1.0,
   the largest finite value (65504), ±infinity and a NaN. It also includes
   pairs whose exact result is halfway between two binary16 values (to test
   ties to even), results that overflow to infinity, results that underflow
   to subnormals, and a deterministic pseudo-random sample of other bit
   patterns. Each result must match the CPU result bit for bit, or both must
   be NaN.
3. `neg`, `abs`, `min`, `max` over the same special values (`.f16` and
   `.f16x2`), including the NaN and signed-zero rules of section 2.
4. `setp` with every `CmpOp` over pairs drawn from the special values,
   including NaN on either side; the predicate is stored through `selp`.
5. `cvt.rn.f16.f32` for FP32 values that are exact in FP16, halfway cases,
   values that overflow (for example 65520.0, which must give +infinity) and
   subnormal results. `cvt.rn.f16.f64` for a few of the same values.
   `cvt.f32.f16` round trips for every finite FP16 bit pattern (or a sample
   of at least 2,000 that includes all exponents).
6. `cvt` between `.f16` and `.s32`/`.u32` for the modifiers the parser
   accepts, including saturation (65504 to `.s32` is 65504; infinity to
   `.s32` is 2147483647; NaN to `.s32` is 0).
7. A kernel in the form LLVM 23.1.0's NVPTX back end emits for CUDA C++
   `__half` arithmetic: `__hadd`, `__hmul`, `__hfma`, `__hlt`, `__hmin` and
   `__float2half_rn`, produced with the repository's LLVM from a source file
   in the test that declares those functions itself (no CUDA header). Its
   results match the CPU.
8. The patch 0017 tests still pass.

The repository's whole suite must still pass (`scripts/test.sh WORKDIR`, the
driver tests T-1 to T-29 and the sim-unit tests). `scripts/check.mjs` and
`scripts/provenance-check.sh` must pass on the new build.

## 4. Packaging and records

- One patch file, `recipes/gpgpu-sim/patches/0018-<subject>.patch`, in the
  format of 0014–0017 (same author line and date style; numbering `18/18`
  is acceptable). It may change only GPGPU-Sim's own BSD files and must
  leave 0001–0017 applying unchanged.
- Rebuild with `scripts/build.sh gpgpu-sim WORKDIR`, which updates
  `libcuda.so`, `cuda-sim.js` and `cuda-sim.wasm`. Regenerate
  `manifest.json` with `node scripts/manifest.mjs`, updating its
  hand-written "how" fields where they list the patches.
- Update `recipes/gpgpu-sim/NOTICE` and the READMEs where they list the
  patches, to say how patch 0018 was written.
- Record the work in `docs/clean-room/patch-0018-implementation-notes.md`.
  It holds:
  - a provenance statement (what was not read, in the form of
    `implementation-notes.md`);
  - every file read;
  - the causes found and the choices made;
  - which instructions of section 2 the parser accepts, and which were
    checked;
  - the verification, with the artifacts' new checksums.

## 5. What the implementer may read

- This specification, `patches-spec.md` section 0, and the
  earlier runtime repository (its recipes, patches, driver, scripts,
  tests and docs, including patch 0017 and its notes).
- GPGPU-Sim `c3eeb6d`'s BSD sources, in a checkout from which the three
  NVIDIA-derived files were deleted in the same command that checked it out.
  The build tree `recipes/gpgpu-sim/build.sh` makes qualifies.
- The PTX ISA documentation, and the IEEE 754 definition of binary16.
- Emscripten's and LLVM's own documentation and sources, if needed.

It must not open, read, grep, diff or copy from:

- GPGPU-Sim's `libcuda/cuda_runtime_api.cc`, `libcuda/cuda_api.h` and
  `src/cuda-sim/cuda-math.h`, in any copy, nor the rest of GPGPU-Sim's
  `libcuda/` and `libopencl/`.
- Any NVIDIA CUDA header or toolkit file (`cuda.h`, `mma.h`,
  `cuda_fp16*.h`, `cuda_bf16*.h`, `crt/`…) or `nvidia-*` package.
- Any third-party FP16 library or header (for example the `half` C++
  library that GPGPU-Sim may carry). If GPGPU-Sim's own BSD tree includes
  one, the implementer may use it as GPGPU-Sim does, but writes any new
  rounding code from the IEEE definition. The notes record which applies.
- Any earlier simulator build or its patches, in any repository: the
  older private copies of this project, an older C++ course's former workbench page and its
  embedded simulator, `platform/devices/gpu` in the shared repository and
  its history, the C course's `tools/cuda/` and `dist/cuda/`, and
  the Python course's `tools/` and `vendor/`.

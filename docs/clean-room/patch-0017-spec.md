<!-- SPDX-License-Identifier: MIT -->

# Behavioural specification of GPGPU-Sim patch 0017: `wmma.mma` with FP16 operands

Clean-room specification for a new patch, `recipes/gpgpu-sim/patches/0017-…`,
in the `earlier runtime` repository. It follows
[`patches-spec.md`](patches-spec.md): the same base, the same constraints
(its section 0) and the same rules for the implementer.

- This document holds no code from GPGPU-Sim and no diff lines. It was
  written from black-box runs of the built module (below), without reading
  GPGPU-Sim's sources.
- "Before" means GPGPU-Sim `c3eeb6d` with patches 0001–0016, as built by
  `recipes/gpgpu-sim/build.sh` at earlier runtime `07c485c`
  (`cuda-sim.wasm` sha256 `4cec164c…`). "After" means the behaviour the new
  patch must produce.

## 1. The fault

A warp-level matrix multiply-accumulate with FP16 inputs and FP32
accumulation gives wrong results. Observed through the driver API, in
functional mode (`PTX_SIM_MODE_FUNC=1`), with one block of 32 threads:

```
wmma.load.a.sync.aligned.row.m16n16k16.global.f16  A (16×16 FP16, row-major, stride 16)
wmma.load.b.sync.aligned.row.m16n16k16.global.f16  B (16×16 FP16, row-major, stride 16)
C fragment: eight .b32 registers holding FP32 values
wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32    D = A × B + C
wmma.store.d.sync.aligned.row.m16n16k16.global.f32 D (row-major, stride 16)
```

With every element of A equal to `a`, every element of B equal to 1.0 and C
zero, every element of D must be `16 × a`. Before:

| `a` (FP16 bits) | Expected D | Observed D (all 256 elements equal) |
|---|---|---|
| 0 (`0x0000`) | 0 | 0 |
| 1.0 (`0x3C00`) | 16 | 17.015625 |
| 2.0 (`0x4000`) | 32 | 15699.75 |
| 3.0 (`0x4200`) | 48 | 7792.125 |
| 0.5 (`0x3800`) | 8 | 18546 |
| −1.0 (`0xBC00`) | −16 | 416.3671875 |

Further observations:

- A row-0-only input (A and B both 1.0 in row 0, zero elsewhere) gives
  1.0634765625 in row 0 of D instead of 1.0, and 0 elsewhere.
- C is applied exactly: with C filled with 4.0 and A = B = 1.0, D is
  21.015625 (17.015625 + 4).
- The same values result when the A and B fragment registers are declared
  `.f16x2` and the C and D registers `.f32`, instead of `.b32` as LLVM's
  NVPTX back end declares them. So the fault is not in how the registers are
  declared.
- A scalar `ld.global.b16` followed by `cvt.f32.f16` converts the same six
  bit patterns correctly (0, 1, 2, 3, 0.5, −1). So FP16 decoding in general
  works; the fault is in the matrix path (the fragment loads, the
  multiply-accumulate, or how the one passes values to the other).

The kernel used, as LLVM 23.1.0's NVPTX back end emits it for
`fill_fragment(sum, 0.0f); load_matrix_sync(left, a, 16);
load_matrix_sync(right, b, 16); mma_sync(sum, left, right, sum);
store_matrix_sync(c, sum, 16, mem_row_major);` (parameters: A, B, D):

```
.version 6.0
.target sm_70
.address_size 64
.visible .entry _Z4tilePKDF16_S0_Pf(
	.param .u64 .ptr .align 1 _Z4tilePKDF16_S0_Pf_param_0,
	.param .u64 .ptr .align 1 _Z4tilePKDF16_S0_Pf_param_1,
	.param .u64 .ptr .align 1 _Z4tilePKDF16_S0_Pf_param_2
)
{
	.local .align 4 .b8 	__local_depot0[32];
	.reg .b64 	%SP;
	.reg .b64 	%SPL;
	.reg .pred 	%p<2>;
	.reg .b32 	%r<34>;
	.reg .b64 	%rd<7>;
	mov.b64 	%SPL, __local_depot0;
	ld.param.b64 	%rd5, [_Z4tilePKDF16_S0_Pf_param_2];
	ld.param.b64 	%rd4, [_Z4tilePKDF16_S0_Pf_param_1];
	ld.param.b64 	%rd3, [_Z4tilePKDF16_S0_Pf_param_0];
	add.u64 	%rd1, %SPL, 0;
	mov.b64 	%rd6, 0;
$L__BB0_1:
	.pragma "nounroll";
	add.s64 	%rd2, %rd1, %rd6;
	st.local.b32 	[%rd2], 0;
	add.s64 	%rd6, %rd6, 4;
	setp.ne.b64 	%p1, %rd6, 32;
	@%p1 bra 	$L__BB0_1;
	mov.b32 	%r1, 16;
	wmma.load.a.sync.aligned.row.m16n16k16.global.f16 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%rd3], %r1;
	wmma.load.b.sync.aligned.row.m16n16k16.global.f16 {%r10,%r11,%r12,%r13,%r14,%r15,%r16,%r17}, [%rd4], %r1;
	ld.local.b32 	%r18, [%rd1];
	ld.local.b32 	%r19, [%rd1+4];
	ld.local.b32 	%r20, [%rd1+8];
	ld.local.b32 	%r21, [%rd1+12];
	ld.local.b32 	%r22, [%rd1+16];
	ld.local.b32 	%r23, [%rd1+20];
	ld.local.b32 	%r24, [%rd1+24];
	ld.local.b32 	%r25, [%rd1+28];
	wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32 {%r26,%r27,%r28,%r29,%r30,%r31,%r32,%r33}, {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, {%r10,%r11,%r12,%r13,%r14,%r15,%r16,%r17}, {%r18,%r19,%r20,%r21,%r22,%r23,%r24,%r25};
	wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%rd5], {%r26,%r27,%r28,%r29,%r30,%r31,%r32,%r33}, %r1;
	ret;
}
```

Where the fault comes from is for the implementer to find. It may be in
GPGPU-Sim itself or in how it behaves when compiled for wasm32 with
Emscripten (for example a type whose size differs from x86-64). The patch
must fix the cause, not the symptom: no special case for particular values.

## 2. Required behaviour (After)

For `wmma.mma.sync.aligned` with shape `m16n16k16`, A and B of type `.f16`
and an FP32 accumulator (`.f32.f32`), every element of D is
`sum over k of A[i][k] × B[k][j]`, plus `C[i][j]`, where A, B and C are the
matrices held by the fragments as the PTX ISA defines them for the layouts
and strides given to `wmma.load`, and D is written by `wmma.store.d` as the
PTX ISA defines. The FP16 inputs take their IEEE binary16 values. Products
and sums are formed in FP32 (bit-exact agreement with a CPU reference is
required for the tests below, whose values are chosen so every product and
partial sum is exact in FP32, whatever the summation order).

- Both layouts (`.row` and `.col`) for A and for B, in all four `mma`
  layout combinations, and a stride (`ldm`) other than 16.
- Any other `wmma` form GPGPU-Sim supports that shares the cause (for
  example an FP16 accumulator, `.f16.f16`) must be fixed too, and must not
  get worse. The implementer records which forms were checked.
- Every other instruction behaves as before. Performance mode is not
  required to change, but must not break if it shares the code.

## 3. Acceptance tests

Add them to `tests/patches.test.mjs`, named for patch 0017, using its
existing `newSim` helper and PTX given inline in the test file (written by
the implementer or produced by the repository's LLVM, not copied from
anywhere else). Expected values are computed in the test on the CPU.

1. The table in section 1: every element of D is `16 × a` for each `a`.
2. Integer-valued matrices: A[i][k] = ((3i + k) mod 7) − 3 and
   B[k][j] = ((2k + 3j) mod 5) − 2, C = 0; D equals the CPU product
   exactly. (Any similar choice of small integers in [−3, 3] is
   acceptable; the point is distinct values in every position, so a
   transposition or a wrong lane mapping fails.)
3. As 2 with C[i][j] = i − j (FP32), loaded with `wmma.load.c…f32` or set
   by the kernel; D = A × B + C exactly.
4. As 2 for each of the four layout combinations (`row.row`, `row.col`,
   `col.row`, `col.col`), with the memory of A and B arranged to match each
   layout.
5. As 2 with matrices stored inside a 32-wide buffer (`ldm` 32), the other
   16 columns holding a value that would change the result if read.
6. If the FP16-accumulator form is supported: its result for test 2,
   rounded to FP16, matches the CPU result.

The repository's whole suite must still pass (`scripts/test.sh WORKDIR`, the
driver tests T-1 to T-29 and the sim-unit tests), and `scripts/check.mjs`
and `scripts/provenance-check.sh` must pass on the new build.

## 4. Packaging and records

- One patch file, `recipes/gpgpu-sim/patches/0017-<subject>.patch`, in the
  format of 0014–0016 (same author line and date style; numbering `17/17`
  is acceptable). It may change only GPGPU-Sim's own BSD files and must
  leave 0001–0016 applying unchanged.
- Rebuild with `scripts/build.sh gpgpu-sim WORKDIR` (this updates
  `libcuda.so`, `cuda-sim.js` and `cuda-sim.wasm`) and regenerate
  `manifest.json` with `node scripts/manifest.mjs`, updating its
  hand-written "how" fields where they list the patches.
- Update `recipes/gpgpu-sim/NOTICE` to say how patch 0017 was written.
- Record the work in `docs/clean-room/patch-0017-implementation-notes.md`:
  a provenance statement (what was not read, in the form of
  `implementation-notes.md`), every file read, the cause found, the choices
  made, the forms of `wmma` checked, and the verification (with the
  artifacts' new checksums).

## 5. What the implementer may read

- This specification, `patches-spec.md` section 0, and the
  earlier runtime repository (its recipes, patches, driver, scripts,
  tests and docs).
- GPGPU-Sim `c3eeb6d`'s BSD sources, in a checkout from which the three
  NVIDIA-derived files were deleted in the same command that checked it out
  (the build tree `recipes/gpgpu-sim/build.sh` makes qualifies).
- The PTX ISA documentation, and the IEEE 754 definition of binary16.
- Emscripten's and LLVM's own documentation and sources, if needed.

It must not open, read, grep, diff or copy from:

- GPGPU-Sim's `libcuda/cuda_runtime_api.cc`, `libcuda/cuda_api.h` and
  `src/cuda-sim/cuda-math.h`, in any copy, nor the rest of GPGPU-Sim's
  `libcuda/` and `libopencl/`.
- Any NVIDIA CUDA header or toolkit file (`cuda.h`, `mma.h`,
  `cuda_fp16*.h`, `crt/`…) or `nvidia-*` package.
- Any earlier simulator build or its patches, in any repository: the
  older private copies of this project, an older C++ course's former workbench page and its
  embedded simulator, `platform/devices/gpu` in the shared repository and
  its history, the C course's `tools/cuda/` and `dist/cuda/`, and
  the Python course's `tools/` and `vendor/`.

<!-- SPDX-License-Identifier: MIT -->
<!-- Written clean-room from docs/clean-room/patch-0018-spec.md (the implementer's record). -->

# Patch 0018 (scalar and packed FP16 arithmetic): implementation notes

This file records how
`recipes/gpgpu-sim/patches/0018-Compute-.f16-and-.f16x2-arithmetic-from-their-bits.patch`
and its tests in `tests/patches.test.mjs` were written: the provenance
statement, what the implementer read, the causes found, the choices made,
the instructions the parser accepts and which were checked, and the
verification.

The implementer worked only from [`patch-0018-spec.md`](patch-0018-spec.md),
section 0 of [`patches-spec.md`](patches-spec.md), this repository and the
sources the specification allows.

## Provenance statement

The implementer did not open, read, grep, diff or copy from any of these:

- GPGPU-Sim's `libcuda/cuda_runtime_api.cc`, `libcuda/cuda_api.h` and
  `src/cuda-sim/cuda-math.h`, in any copy, nor the rest of GPGPU-Sim's
  `libcuda/` and `libopencl/`. The GPGPU-Sim trees read were build trees
  that `recipes/gpgpu-sim/build.sh` makes, from which those files are
  deleted in the same step that checks the commit out:
  `BUILD-0017/gpgpu-sim/gpgpu-sim` (built earlier for patch 0017) and
  `<work>/gpgpu-sim/gpgpu-sim` (built for this patch). A `git status
  --short` in the first listed the names of the deleted files (no
  content). A copy of the second, used to produce the patch with `git diff`,
  was committed with `git add -A`, which only records those files as absent.
  Every search ran over `src/` or `src/cuda-sim/` of these trees, which hold
  none of the forbidden files.
- Any NVIDIA CUDA header or toolkit file (`cuda.h`, `mma.h`, `cuda_fp16*.h`,
  `cuda_bf16*.h`, `crt/`…) or `nvidia-*` package. None is installed or was
  looked for. The CUDA C++ source of test 7 declares the `__half` functions
  itself and was compiled with `-nocudainc -nocudalib`.
- Any third-party FP16 library outside GPGPU-Sim's own BSD tree. GPGPU-Sim's
  tree carries the `half` library (half 1.12.0, MIT, Christian Rau) as
  `src/cuda-sim/half.h` and `half.hpp`. The patch keeps using it as GPGPU-Sim
  does (`ptx_reg_t::f16` is a `half`, as in GCC builds); it does not use the
  library's conversions or arithmetic for the instructions it fixes. The
  binary16 rounding (`f16_round`) and decoding (`f16_to_double`) are new
  code written from the IEEE 754 definition of binary16. Of the library
  the implementer read only its licence header, the first lines of each
  file, and grep lines for `HALF_ROUND_STYLE` and `HALF_ROUND_TIES_TO_EVEN`
  (to see their defaults: `-1`, truncation, and `0`, ties away from zero).
- Any earlier simulator build or its patches: the older private copies of
  this project, two other working copies, and the other worktrees
  beside this one (the C course, an older C++ course, the Python course,
  another course, the shared repository, the other
  earlier runtime checkouts), other sessions' scratch files, and
  `BUILD-A/stage`, `BUILD-A/inputs`, `BUILD-0017/stage`,
  `BUILD-0017/inputs` and `BUILD-0017/patchwork`.

No forbidden file was opened, and no search ran over a directory that holds
one. No incident to record.

## What the implementer read

**Specifications:** `docs/clean-room/patch-0018-spec.md` (all),
`docs/clean-room/patches-spec.md` (introduction and section 0, and the start
of the patch 0001 section on the same screen),
`docs/clean-room/implementation-notes.md` (the first 120 lines: the
provenance statement and the list of what was read, for the form of this
record), `docs/clean-room/patch-0017-implementation-notes.md` (all).

**This repository:** `recipes/gpgpu-sim/build.sh`, `patches/0016` (header)
and `patches/0017` (all), `NOTICE`, `README.md` (patch list),
`recipes/nvptx/compile.cpp` (grep for the CPU and PTX version) and
`recipes/nvptx/build.sh` (header), `scripts/build.sh`, `scripts/check.mjs`
(header), `scripts/manifest.mjs` (header), `src/wasm-compiler.mjs` (how
`nvptx.js` is called), `tests/patches.test.mjs`, `manifest.json`, the
top-level `README.md` (patch paragraph), and the scripts and test headers
named under Verification. Also the commit `f1b2485` (patch 0017), for which
fields of `manifest.json` it updated.

**GPGPU-Sim `c3eeb6d`** (BSD), in the build trees named above:

- `src/cuda-sim/ptx_sim.h`: the includes, `GCC_VERSION` and `union
  ptx_reg_t`;
- `src/cuda-sim/instructions.cc`: a grep for `f16`, `F16` and `half`, and
  `set_reg`, `get_reg`, `get_operand_value`, `get_operand_nbits`,
  `sign_extend`, both `set_operand_value`, the `MY_*` macros, `abs_impl`,
  `add_impl`, `set_rounding_mode`, `chop` to `zext`, `f2x`, `d2x`, `s2f`,
  `u2f`, `f2f`, `d2d`, `g_cvt_fn`, `ptx_round`, `ptx_saturate`, `cvt_impl`,
  `mad_def`, `max_impl`, `copysign_impl`, `min_impl`, `mul_impl`,
  `neg_impl`, `isFloat`, `CmpOp`, `setp_impl`, `set_impl`, `sub_impl`, and
  the function list (`grep` for definitions);
- `src/cuda-sim/ptx.l` (type, option and literal rules), `ptx.y` (token
  list, `scalar_type`, `instruction`, `opcode_spec`, `option_list`),
  `ptx_parser.cc` (`init_directive_state`, `init_instruction_state`,
  `add_instruction`, `set_variable_type`, `add_scalar_type_spec`,
  `add_option`, the token-name table), `ptx_ir.h` (the accessors and
  members of `ptx_instruction`), `ptx_ir.cc` (`type_decode`,
  `check_operands`, the `ptx_instruction` constructor's option switch),
  `cuda-sim.cc` (the operand classification around its `F16_TYPE` lines),
  `ptx_sim.cc` and `src/cuda-sim/CMakeLists.txt` (greps);
- `src/cuda-sim/half.h` and `half.hpp`: as said in the provenance statement;
- a grep of `src/` for `.f16`, `GCC_VERSION`, `__clang__`, `ptx_round`,
  `ptx_saturate`, `set_reg(`, `FTZ_OPTION` and `V2_TYPE`.

**Toolchain:** the emsdk at `BUILD-A/gpgpu-sim/emsdk-3.1.58` (installed by
this recipe, checked against its pins; its `upstream/bin` listing and
`clang --print-targets`); the host's clang 18.1.3 (`clang-18 --version`,
`llc --version`) to produce LLVM IR for test 7; this repository's
`nvptx.js`/`nvptx.wasm` (copied from `BUILD-A/artifacts`, a build of
`recipes/nvptx`, LLVM 23.1.0) to turn that IR into PTX.

**Other:** the baseline module `BUILD-0017/artifacts/cuda-sim.js` and
`cuda-sim.wasm` (this repository's own build output) and the checksums of
its artifacts.

The PTX ISA and IEEE 754 binary16 were used from the implementer's own
knowledge; no document was fetched.

## The causes

1. **`ptx_reg_t::f16` is a `float` in this build** (`ptx_sim.h`). The
   member is a `half` only when `GCC_VERSION` is 40700 or more. Emscripten's
   clang reports GCC 4.2.1 (40201), so `f16` was a 32-bit float sharing the
   union's low bytes. Every `.f16` instruction (`add_impl`, `sub_impl`,
   `mul_impl`, `mad_def` for `fma`, `neg_impl`) read the low 32 bits of the
   register as a float and wrote float bits back; the 16-bit store then took
   their low half. This explains the specification's table exactly: 2.0 is
   `0x00004000`, a tiny float subnormal; their sum is `0x00008000`, so
   `add.f16` gave `0x8000`; the product underflows to 0; `fma` returned `c`
   (a × b is 0); `0.0f - x` flips bit 31 and leaves the low half, so `neg`
   returned its input. `cvt.rn.f16.f32` (`f2x`) built a correct `half` but
   assigned it to the float member, storing the float's low bits (2.0 →
   `0x0000`, 1/3 → `0xA000`).
2. **`.f16x2` was lexed as `.f16`** (`ptx.l`: "TODO: figure out what this
   should really be"), so a packed instruction computed one float from the
   whole 32-bit register. `add.f16x2` of {2, 2} = `0x40004000` (2.0000153 as
   a float) doubled to `0x40804000`: the low half came back as the input
   and the high half as `0x4080`, as observed.
3. **No FP16 case in `abs_impl`, `min_impl`, `max_impl` and `CmpOp`**
   (`CmpOp` had an explicit `assert(0)`), hence the aborts.
4. **Conversions:** `cvt.rn.f16.f64` reached `assert(0)` in `d2x`; `cvt` from
   an integer to `.f16` reached `assert(0)` in `s2f`/`u2f`; `cvt` from `.f16`
   to an integer or `.f64` went through `f2x`, which reads the source as
   `.f32`.
5. **Rounding.** Even with `f16` a `half`, the `half` library's arithmetic
   rounds with `HALF_ROUND_STYLE` -1 (truncation) and its explicit
   round-to-nearest breaks ties away from zero; the PTX ISA requires round to
   nearest, ties to even, and `fma` requires a single rounding.
6. **`.ftz` was ignored** by the `ptx_instruction` constructor.

Cause 1 is the one patch 0017 found; patch 0017 worked around it inside
`wmma` only.

## The patch

Seven files, all under `src/cuda-sim/`:

- `ptx_sim.h`: `f16` is a `half` when `GCC_VERSION >= 40700` or the compiler
  is clang, as on a native GCC build.
- `ptx.l`, `ptx.y`: a token `F16X2_TYPE` for `.f16x2`.
  `ptx_parser.cc` (`add_scalar_type_spec`): in a declaration `.f16x2` is
  `.b32` (32 bits wide); in an instruction it is `.f16` plus the option
  `F16X2_TYPE`.
- `ptx_ir.h`, `ptx_ir.cc`: `ptx_instruction::is_ftz()` and `is_f16x2()`, set
  from the `.ftz` and `F16X2_TYPE` options.
- `instructions.cc`: helpers before `abs_impl`. `f16_to_double` decodes the
  bits exactly; `f16_round` rounds a double once to binary16 (nearest even by
  default, or toward zero, −∞ or +∞ for `.rz/.rzi`, `.rm/.rmi`, `.rp/.rpi`;
  gradual underflow; overflow to ∞ or to 65504 as the direction says; NaN →
  `0x7FFF`); `f16_flush` (`.ftz`), `f16_saturate` (`.sat`: [0, 1], NaN → +0);
  `f16_compute` applies add, sub, mul, fma, neg, abs, min or max to one lane
  or to both lanes of `.f16x2`. `add_impl`, `sub_impl`, `mul_impl`,
  `mad_def` (`fma`), `neg_impl`, `abs_impl`, `min_impl` and `max_impl` call it
  for `F16_TYPE`. `CmpOp` compares two `.f16` values as their exact doubles
  through the `F64_TYPE` case. `setp_impl` handles `.ftz` and, for
  `setp.CmpOp.f16x2 p|q`, sets `p` from lane 0 and `q` from lane 1.
  `set_impl` handles `.f16`/`.f16x2` sources and `.f16` destinations (1.0 or
  0.0; all-ones per 16-bit lane for an integer destination of `.f16x2`).
  `cvt_impl` sends every conversion to or from `.f16` except `cvt.f32.f16`
  (unchanged, in `f2f`) to the new `cvt_f16`: to `.f16` from `.f32`, `.f64`,
  any integer and `.f16` (integer rounding with `.rni` etc.), and
  `cvt.rn.f16x2.f32 d, a, b` (b in lane 0, a in lane 1); from `.f16` to `.f64`
  (exact) and to integers (rounded as the modifier says, toward zero without
  one, NaN → 0, clamped to the destination's range).

## Choices

| Item | Choice |
| --- | --- |
| Where to fix | At the cause: `ptx_reg_t::f16` is a `half` again, `.f16x2` is its own token. The arithmetic itself is computed from the bits, so that its rounding does not depend on the `half` library's configuration. |
| Arithmetic | Decode to double (exact); add, sub, mul are exact in double; round once. `fma` uses `std::fma` in double: a × b is exact (22 bits), and the one rounding of a × b + c to double can only be inexact when the operands' exponents are far apart, when the result either overflows binary16 or lies far closer than a binary16 half-ulp to c, away from every halfway point; so the binary16 result is the correctly rounded one. The tests check this against an exact reference (twoSum). |
| NaN results | `0x7FFF` (any NaN is allowed); `neg` and `abs` keep the payload. |
| `.sat` | Clamp after rounding; NaN → +0; −0 stays −0 (as the existing `.f32` code does). |
| `.ftz` | Subnormal inputs and results flushed to a zero of the same sign, for the arithmetic, `neg`, `abs`, `min`, `max`, `setp`, `set` and `cvt` from `.f16`; for `cvt` to `.f16` from `.f32`, a subnormal `.f32` input is flushed. |
| Rounding modifiers other than `.rn` on `.f16` arithmetic | The parser accepts them (its options are generic); they round in the named direction. The ISA defines only `.rn` for these. |
| float to integer | Always saturating, as the ISA says; no modifier means toward zero (as `f2x` does). |
| `cvt.f32.f16` | Unchanged (`f2f`, which already decoded the bits). |
| Other `half` uses | `div`, `ptx_round`, `ptx_saturate` (unused), the ptxplus `addp` and operand negation, the debug print: unchanged; with `f16` a `half` they now behave as on a native GCC build. |
| Patch subject and header | `[PATCH 18/18]`, same author line and date style as 0014–0017. |

## Instructions of section 2: accepted and checked

All in functional mode through the driver, one thread per test case.
"Test" means a test in `tests/patches.test.mjs` named `0018`; "probe" means a
one-off kernel run by hand during the work (not kept).

| Instruction | Parser | Checked |
| --- | --- | --- |
| `add`, `sub`, `mul` `.f16` / `.f16x2`, no modifier and `.rn` | accepts | test: section 1 table; ≥ 200 cases each (all pairs of 18 special values, overflow and subnormal pairs, 40 halfway cases, 120 pseudo-random), both lanes; registers `.b16` and `.f16` |
| `fma.rn.f16` / `.f16x2` | accepts | test, as above |
| `neg`, `abs` `.f16` / `.f16x2` | accepts | test, bit for bit including NaN payloads |
| `min`, `max` `.f16` / `.f16x2` | accepts | test: special values, NaN on either side, both NaN, ±0 |
| `min.NaN`, `max.NaN` | not accepted (syntax error, before and after) | — |
| `setp.CmpOp.f16`, all 14 `CmpOp`s | accepts | test, over all pairs of special values |
| `setp.CmpOp.f16x2 p|q` | accepts | test, all 14 `CmpOp`s |
| `.ftz` on add, mul, fma, min; `.sat` on add, sub, mul, fma | accepts | test (scalar and packed) |
| `.ftz` on neg, abs, setp; `set.CmpOp.{u32,f16}.f16`, `set.CmpOp.{u32,f16x2}.f16x2` | accepts | probes |
| `cvt.rn.f16.f32` | accepts | test: exact, halfway, overflow (65520 → ∞), subnormal, ±0, ∞, NaN, 400 random; all finite binary16 round trips |
| `cvt.rn.f16.f64` | accepts | test (10 values, incl. a double just above a tie) |
| `cvt.{rz,rm,rp}.f16.f32`, `cvt.rn.sat.f16.f32`, `cvt.rn.f16x2.f32`, `cvt.rni.f16.f16` | accepts | probes |
| `cvt.f32.f16` | accepts | test: every finite binary16 value |
| `cvt.f64.f16` | accepts | test: 4096 values |
| `cvt.{rni,rzi,rmi,rpi}.{s32,u32}.f16` | accepts | test, incl. 65504, ±∞, NaN |
| `cvt.rzi.s16.f16`, `cvt.rni.s64.f16` | accepts | test (s16 saturation), probe (s64) |
| `cvt.rn.f16.{s32,u32}` | accepts | test; `cvt.rn.f16.s64`: probe |
| `.bf16`, `.bf16x2` | not accepted by the lexer (syntax error, before and after) | — |

The LLVM kernel of test 7 (`add.f16`, `mul.f16`, `fma.rn.f16`,
`setp.lt.f16`, `selp.b16`, `cvt.f32.f16`, `min.f32`, `cvt.rn.f16.f32` on
`.b16` registers) passes. At sm_70 LLVM lowers `__hmin` to `min.f32` of the
converted values, so for (−0, +0) the zero's sign is `min.f32`'s, which this
patch does not change; the test accepts either zero there.

**Test 7's PTX.** The repository's LLVM (`nvptx.js`) is a back end only, so
the CUDA C++ source in the test was first compiled to LLVM IR by the host's
clang 18.1.3 (`-x cuda --cuda-device-only -nocudainc -nocudalib
--cuda-gpu-arch=sm_70 -O2 -emit-llvm`). clang 18 refuses `_Float16` for
NVPTX without a CUDA installation (it assumes PTX 4.2), so the source uses
`typedef __fp16 __half` with `-fnative-half-type
-fnative-half-arguments-and-returns`, which make clang emit `half`
arithmetic (`fadd half`, `llvm.fma.f16`, `fcmp olt half`, `llvm.minnum.f16`,
`fptrunc float to half`). `nvptx.js` (LLVM 23.1.0, sm_70, PTX 6.0) turned the
IR into the PTX kept inline in the test, unchanged.

Found and not changed: `ex2.approx.f16` (not in section 2) is accepted and
aborts in `ex2_impl`, before and after the patch.

Performance mode: the driver always launches in functional mode, so it is
not reachable through the module. The patch changes only the instruction
implementations both modes share, and the parser.

## Verification

- Baseline: a build of the unpatched recipe (0001–0017) in `BUILD-0018`
  reproduced the recorded artifacts byte for byte (`libcuda.so`
  `719f2535…`, `cuda-sim.js` `a2d5f700…`, `cuda-sim.wasm` `f912fce4…`). All
  18 new tests fail against the baseline module.
- After the patch (`scripts/build.sh gpgpu-sim BUILD-0018`, with
  `EMSDK_DIR` naming the emsdk the same recipe installed, checked against
  the pins); two builds gave the same bytes:

  | Artifact | sha256 |
  | --- | --- |
  | `libcuda.so` | `662a706345840bf4ec76764b9c31cfe9437d7a4d7149753643736423ba9ea934` |
  | `cuda-sim.js` | `a2d5f70094c435bf70441752417e86497fabb9ad78549b01a78019148bb851c5` (unchanged) |
  | `cuda-sim.wasm` | `440c2e454b1ef465fa5a12b6cb61e04f4cad30792349bb49d27827ae202b4b41` |
  | `gpgpusim.config` | `fa8c9ed9c7e8f4982c7f3cb651e07bfcf68accc2861bc108e12ea5c7393971f5` (unchanged) |

  0001–0017 apply unchanged; the compiler reports the same warnings as for
  the baseline (102 lines with "warning" in `build.log`, none new).
- `node scripts/check.mjs gpgpu-sim BUILD-0018`: every check matches,
  including `scripts/provenance-check.sh` (also run on its own: PASS).
- `tests/patches.test.mjs` with `PATCHES_TEST_ONLY=0018`: 18 pass (all fail
  against the baseline); with `PATCHES_TEST_ONLY=0017`: 14 pass. A copy of
  the 0017 tile-kernel test with its fragment registers declared `.f16x2`
  (now 32-bit `.b32` registers) passed before and after, and was then
  deleted.
- `scripts/test.sh BUILD-0018` stops in `scripts/assemble.mjs`: it needs
  the prebuilt Python packages (`WORKDIR/inputs`), which the implementer was
  not allowed to copy and did not rebuild. So, as for patch 0017, every test
  file except `tests/numba-docs.test.mjs` was run from the stage copy that
  `scripts/test.sh` made, with `GPGPUSIM_ARTIFACTS=<work>/artifacts`
  and `GPGPUSIM_WORKDIR=<work>/gpgpu-sim`: 96 tests, 95 pass,
  including the driver tests T-1 to T-29 (29 of 29) and the sim-unit tests
  (10 of 10), and all 49 tests of `tests/patches.test.mjs`. The one failure
  (`tests/device-config.test.mjs`, "course wording is configuration") needs
  Chromium for Playwright, which is not installed; it does not use the
  simulator. `tests/numba-docs.test.mjs` needs the assembled runtime and was
  not run. The nvptx and libm artifacts were copied from `BUILD-A/artifacts`
  for these runs.

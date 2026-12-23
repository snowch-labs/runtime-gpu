# Behavioural specification of GPGPU-Sim patches 0001–0013

Clean-room specification for re-implementing patches 0001–0013 of
`recipes/gpgpu-sim/patches/` in the `earlier runtime` repository.

- Base: GPGPU-Sim `c3eeb6d` (BSD). The three NVIDIA-derived files
  (`libcuda/cuda_runtime_api.cc`, `libcuda/cuda_api.h`,
  `src/cuda-sim/cuda-math.h`) are deleted before anything is built. The
  rewritten patches must not touch them or depend on them.
- This document holds no code and no diff lines. Names of files, classes,
  functions, members, macros, numbers and PTX syntax are given where needed.
- "Before" means GPGPU-Sim `c3eeb6d` as built by `recipes/gpgpu-sim/build.sh`
  without the patch. "After" means the behaviour the rewritten patch must
  produce.
- Paths are relative to the GPGPU-Sim tree unless they begin with
  `recipes/`, `tests/` or `docs/` (those are in `earlier runtime`).

## 0. Constraints shared by all patches

### 0.1 Packaging

- Produce 13 patch files, applied in order by `recipes/gpgpu-sim/build.sh`
  with `git apply "$HERE"/patches/*.patch`. They must sort before the
  existing `0014-…`, `0015-…` and `0016-…` files, so keep the `0001`–`0013`
  prefixes. Keep the split per patch described below; each patch has the
  same purpose as the one it replaces.
- Each patch may change only GPGPU-Sim's own BSD files.
- The build does not use GPGPU-Sim's top-level `CMakeLists.txt`,
  `src/CMakeLists.txt`, `libcuda/` or `libopencl/`. It uses
  `recipes/gpgpu-sim/driver/CMakeLists.txt`, which compiles:
  - `src/abstract_hardware_model.cc`, `debug.cc`, `gpgpusim_entrypoint.cc`,
    `option_parser.cc`, `statwrapper.cc`, `stream_manager.cc`, `trace.cc`
    and `utils.cc`;
  - `src/cuda-sim/` through its own CMake file, including the flex and
    bison sources `ptx.l` and `ptx.y`;
  - `src/gpgpu-sim/` and `src/intersim2/`.
  
  AccelWattch (`src/accelwattch/`) is not built.
- Every target is compiled with the macros `GPGPUSIM_NO_THREADS`,
  `DEBUG=0`, `TRACING_ON=1` and `CUDART_VERSION=<driver value>`, with
  assertions on (no `NDEBUG`). The compiler is Emscripten 3.1.58 (wasm32,
  musl libc), so `__EMSCRIPTEN__` is defined in C and C++. CMake sets
  `EMSCRIPTEN` to true under `emcmake`.

### 0.2 Patches 0014–0016 must still apply

0014–0016 are already clean and must not change. They are applied after the
rewritten 0001–0013 by `git apply`, which matches context lines and
tolerates line offsets. The rewritten patches must therefore leave these
regions textually unchanged:

- 0014:
  - `src/gpgpu-sim/CMakeLists.txt`: the `list(REMOVE_ITEM …)` line and the
    three lines around it.
  - `src/gpgpu-sim/gpu-sim.cc`: the region around the commented-out
    `// #define MAX(a, b) …` line near the includes, and the body of
    `gpgpu_sim::get_scaling_coeffs()` with its neighbours
    `clear_mbarrier_trywait_stats` and `print_stats`.
  - `src/gpgpu-sim/l2cache.cc`: the include block.
- 0015: `src/cuda-sim/instructions.cc`, the NaN and saturation tails of
  `f2f()` and `d2d()`.
- 0016: `src/cuda-sim/ptx.l`, the lines from the two IDENTIFIER rules down to
  the octal and binary integer rules. Patch 0006 below changes the
  `0[dD]…` rule, which is outside 0016's context, and adds rules elsewhere.
  Do not reorder or reformat the lines 0016 touches.

The simplest check is that `build.sh` completes (its `git apply` step fails
loudly otherwise).

### 0.3 Names the clean-room driver depends on (must not change)

`recipes/gpgpu-sim/driver/` must not be modified. It relies on these names
introduced by 0001–0013:

| Name | Introduced by | How the driver uses it |
|---|---|---|
| macro `GPGPUSIM_NO_THREADS` | 0001, 0003 | `driver/CMakeLists.txt` defines it for every target. |
| `kernel_info_t::m_dynamic_smem` | 0006 | `driver.cc` `launch()` assigns the launch's dynamic shared-memory byte count to it. It must be a public, assignable data member of an unsigned integer type at least 32 bits wide (the original is `size_t`, default 0). |
| `kernel_info_t::m_cooperative` | 0007 | `driver.cc` `launch()` assigns `true` for `cuLaunchCooperativeKernel` and `false` otherwise. It must be a public, assignable `bool` data member (default `false`). |
| `gpgpusim_printf_take` | 0010 | `driver/include/sim_driver.h` declares it as `const char *gpgpusim_printf_take(void)` inside an `extern "C"` block. `driver.cc` does not define it. `build.sh` exports it from the standalone module, and `src/numba-runtime.py` calls it through ctypes. The patch must provide the one definition, with C linkage and that signature. |

The driver also relies on the following:

- It runs kernels through `cuda_sim::gpgpu_opencl_ptx_sim_main_func(kernel)`.
  That function calls `cuda_sim::gpgpu_cuda_ptx_sim_main_func(kernel, true)`,
  so the cooperative path of 0009 must sit in
  `gpgpu_cuda_ptx_sim_main_func`, or somewhere both reach. The driver calls
  `gpgpu_sim::functional_launch(kernel)` before it and
  `finish_functional_sim(kernel)` after it.
- It never calls `start_sim_thread`, `gpgpu_context::synchronize`,
  `stream_manager::push`, `gpgpu_ptx_sim_load_ptx_from_string` or
  `gpgpu_t::set_heap_base`. It loads PTX with
  `gpgpu_ptx_sim_load_ptx_from_filename` from a file it writes under `/tmp`.
  It hands out device addresses itself, from `0xC0000000 + slot ×
  0x20000000`. So 0001, 0002, 0003 and 0013 are not exercised by the
  driver's tests. They must still be implemented as specified.
- It rejects cooperative launches with more than 80 blocks (configuration
  `-gpgpu_occupancy_sm_number`, default 80) before 0009's code runs. 80 is
  below SM80_A100's 108 shader cores, which 0009's per-block slot numbering
  depends on (see 0009).

---

## Patch 0001: run stream work on the calling thread (`GPGPUSIM_NO_THREADS`)

**Problem.** Browsers allow threads only on cross-origin-isolated pages, and
the wasm build has no pthreads. In GPGPU-Sim's stream-manager mode, a
simulation thread created by `gpgpu_context::start_sim_thread(api)` runs
all work queued in the stream manager. `gpgpu_context::synchronize()`
busy-waits for that thread to go idle.

- Before: with no working `pthread_create`, no thread runs. Any
  synchronisation with pending work spins forever: the page hangs.
- After (when `GPGPUSIM_NO_THREADS` is defined): no thread is created, and
  `synchronize()` runs the pending work itself, on the calling thread,
  before returning.

**Files and functions.** `src/gpgpusim_entrypoint.cc`:
`gpgpu_context::synchronize()` and `gpgpu_context::start_sim_thread(int)`.
The existing loop `gpgpu_sim_thread_concurrent` in the same file is the
reference for what draining the work means. Members used: those of
`GPGPUsim_ctx` (`g_stream_manager`, `g_the_gpu`, `g_sim_active`,
`g_sim_done`), plus `stream_manager::operation`,
`stream_manager::empty_protected`, the `gpgpu_sim` methods `init`,
`active`, `is_functional_sim`, `get_functional_kernel`,
`finish_functional_sim`, `cycle`, `deadlock_check`, `print_stats`,
`update_stats` and `last_streamID`, and
`cuda_sim::gpgpu_cuda_ptx_sim_main_func`.

**Required behaviour.** Only when `GPGPUSIM_NO_THREADS` is defined. Without
it, both functions behave exactly as at `c3eeb6d`.

1. `start_sim_thread(api)` sets `g_sim_done` to false and returns. It
   creates no thread, ignores `api` and does not branch on SST mode.
2. `synchronize()` prints none of its usual "waiting for inactive GPU
   simulation" or "detected inactive" messages, and does not dump the
   stream manager. Instead it repeats the following while the stream
   manager is not empty (`empty_protected()` false) and `g_sim_done` is
   false:
   1. Set `g_sim_active`, call `g_the_gpu->init()` and clear a
      "cycles were simulated" flag.
   2. Loop:
      - Ask the stream manager to start or finish the next operation
        (`operation(&cycles_flag)`). If that reports a completed kernel and
        the GPU is no longer active, leave the loop.
      - If the GPU is in functional-simulation mode, take its functional
        kernel. Assert that one exists, run it to completion with
        `gpgpu_cuda_ptx_sim_main_func` (the CUDA form, not the OpenCL
        one), and call `finish_functional_sim` on it.
      - If the GPU is active, simulate one cycle, set the "cycles
        simulated" flag and run the deadlock check.
      - Continue while the GPU is active or the stream manager still holds
        work, and `g_sim_done` is false.
   3. If any cycles were simulated, print the GPU statistics for
      `last_streamID` and update the statistics.
   4. Clear `g_sim_active`.
3. These are left out compared with the thread loop: the max
   cycle/instruction/CTA check (`cycle_insn_cta_max_hit`, which would stop
   all kernels and set `g_sim_done`) and `print_simulation_time()`. The
   original patch omits both, and a re-implementation may do the same. The
   other differences from the thread loop are the absence of locking and
   spinning.
4. `synchronize()` returns at once when there is no pending work.

**Tests.**

- No repository test reaches this code (0.3). `tests/driver.test.mjs` T-1
  to T-29 must still pass, which shows the macro does not break the build.
- Suggested native or wasm harness, outside the driver:
  1. Initialise with `gpgpu_ptx_sim_init_perf()` and call
     `start_sim_thread(1)`. Expected: returns at once, no thread created.
  2. Push a kernel-launch `stream_operation` on a non-null stream with
     `CUDA_LAUNCH_BLOCKING` unset, then call `synchronize()`. Expected: on
     return the kernel's global-memory results are present, the stream
     manager is empty, and `g_sim_active` is false.
  3. Call `synchronize()` with nothing queued. Expected: returns at once.

---

## Patch 0002: `gpgpu_ptx_sim_load_ptx_from_string` parses its text once

**Problem.** `gpgpu_context::gpgpu_ptx_sim_load_ptx_from_string(text, n)`
in `src/cuda-sim/ptx_loader.cc` builds the file name `_<n>.ptx`. At
`c3eeb6d`:

1. It writes the text to that file only when the option
   `-save_embedded_ptx` is on (`g_save_embedded_ptx`).
2. It calls `init_parser("_<n>.ptx")` (in `ptx_parser.cc`), which itself
   opens and parses the named file. If the file is missing, `fopen` gives
   NULL and the lexer reads standard input instead. In a browser this
   blocks or prompts, and natively it waits on the terminal.
3. It then lexes and parses the string a second time with a string
   scanner. That re-declares every symbol or, with the option on, parses
   the module twice.

Before: loading PTX from a string reads stdin, or defines the module twice.
After: the module is parsed exactly once, from a file holding the text.

**Required behaviour.**

1. Always write the text to `_<n>.ptx` in the current directory.
2. Parse it once through `init_parser("_<n>.ptx")` and use the symbol table
   it returns. Error handling is `init_parser`'s own: on a syntax error it
   prints `GPGPU-Sim PTX: parser error in <file>, exiting.` and aborts.
3. Remove the second, string-based parse and its separate error path, which
   copied the text to `_ptx_errors_XXXXXX` and aborted.
4. After parsing, delete `_<n>.ptx` unless `-save_embedded_ptx` is on, in
   which case the file is kept, as before.
5. Keep the rest of the function: the `g_debug_execution >= 100` call to
   `print_ptx_file`, the final "finished parsing EMBEDDED .ptx file"
   message, and the returned symbol table.

**Tests.**

- No repository test (the driver uses the filename loader; 0.3 and
  driver-spec 4.2 step 3).
- Suggested: with a writable current directory, call
  `gpgpu_ptx_sim_load_ptx_from_string` on a valid module
  (`.version 7.0`, `.target sm_70`, `.address_size 64` and one
  `.visible .entry k()` holding `ret;`), with `n` = 7 and stdin closed or
  empty.
  - Expected: returns without reading stdin; the table contains `k`
    (`lookup_function("k")` is non-null); `_7.ptx` no longer exists.
  - With `-save_embedded_ptx 1`: `_7.ptx` exists afterwards and holds the
    text.

---

## Patch 0003: `stream_manager::push` synchronises inline without a simulation thread

**Problem.** `stream_manager::push(stream_operation)` in
`src/stream_manager.cc` has two waits for the simulation thread:

- before enqueuing: when the operation is for stream 0 or launch blocking is
  on, it spins until all concurrent streams are empty;
- after enqueuing, in the same cases (and not in SST mode): it sleeps in a
  loop with `usleep` until the manager is empty.

Without a simulation thread (0001), nothing empties the queues, so both
waits hang forever.

**Required behaviour.** Only when `GPGPUSIM_NO_THREADS` is defined:

1. Skip the pre-enqueue wait entirely.
2. Enqueue exactly as before, under the lock, including the "maximum
   cycle, instruction, or CTA count hit" skip path and the debug print.
3. After unlocking, if launch blocking is on (`m_cuda_launch_blocking`) or
   the operation's stream is null (stream 0), call `synchronize()` on the
   simulator's `gpgpu_context` (`m_gpu->gpgpu_ctx`). With 0001 that runs
   all pending work inline. Then return.
4. Otherwise return at once: the operation stays queued until the next
   `synchronize()`.
5. Never execute the `usleep` loop, whether or not SST mode is on.

Without the macro the function is unchanged.

**Tests.** No repository test (the driver bypasses the stream manager).
Suggested, using the 0001 harness:

- Push a kernel launch on stream 0 (null stream). Expected: `push` returns
  only after the kernel has run, and its results are visible at once.
- With `CUDA_LAUNCH_BLOCKING` unset and a non-null stream, push a kernel.
  Expected: `push` returns at once with the kernel still queued.
  `synchronize()` then runs it.

**Interdependence.** 0003 calls the inline `synchronize()` of 0001. Apply
0001 before 0003.

---

## Patch 0004: AccelWattch does not force x86 SSE flags under Emscripten

**Problem.** `src/accelwattch/CMakeLists.txt` adds the compile options
`-msse2` and `-mfpmath=sse` to the `accelwattch` target outside Debug
builds. Its `if($<CONFIG:Debug>)` test is a generator expression evaluated
at configure time, so in practice the else branch always applies. Emscripten
rejects or ignores x86 options, so building GPGPU-Sim's own CMake tree with
`emcmake` fails, or warns, for AccelWattch.

**Required behaviour.** In that else branch, add the two SSE options only
when the CMake variable `EMSCRIPTEN` is not true. Leave everything else in
the file as is: the `NTHREADS` definition, the link options, and the missing
newline at the end of the file.

**Tests.**

- The repository build does not compile AccelWattch (0.1). The patch only
  has to apply cleanly.
- Suggested: configure GPGPU-Sim's own top-level CMake with `emcmake cmake`
  and `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`. Expected: no compile command for
  an `src/accelwattch/` source contains `-msse2` or `-mfpmath=sse`. With a
  native (non-Emscripten) configure, both are still present.

---

## Patch 0005: port to wasm32 and musl

**Problem.** Three constructs in the BSD sources stop the build under
Emscripten (wasm32, musl):

1. In `src/abstract_hardware_model.h`, class `warp_inst_t` has two
   overloads of `set_tma_access_addrs`. One takes a const reference to a
   vector of `new_addr_type` (`unsigned long long`); the other takes a const
   reference to a vector of `uint64_t` and appends each element. On glibc
   x86-64, `uint64_t` is `unsigned long`, so the two differ. On wasm32,
   `uint64_t` is `unsigned long long`, so the two signatures are identical:
   a redefinition error.
2. `src/gpgpu-sim/gpu-sim.cc` includes `<execinfo.h>`, which musl lacks. The
   file-local `crash_handler(int)` calls `backtrace` and
   `backtrace_symbols_fd`, and `install_crash_handlers()` installs it for
   SIGSEGV and SIGABRT. The `gpgpu_sim` constructor calls
   `install_crash_handlers()`.
3. `sst_gpgpu_sim::SST_cycle()` in the same file uses x86 inline assembly (a
   software breakpoint, `int 3`) when the `g_single_step` cycle is reached.
   It does not assemble for wasm.

**Required behaviour.** When `__EMSCRIPTEN__` is defined:

1. Leave out the `uint64_t`-vector overload of
   `warp_inst_t::set_tma_access_addrs`. Callers that pass such a vector
   resolve to the remaining `new_addr_type`-vector overload, which assigns
   the vector. Its contents are identical on wasm32.
2. Do not include `<execinfo.h>`. Do not define the backtrace crash handler.
   `install_crash_handlers()` must still exist, because the constructor
   calls it, and must do nothing: no signal handlers installed. A crash or
   `abort()` then behaves as Emscripten's default (an abort or trap
   reported to the embedder) instead of printing `=== CRASH: … ===` and
   calling `_exit(1)`.
3. Where the single-step breakpoint fires, call `abort()` instead of the
   inline assembly.

Without `__EMSCRIPTEN__` all three are unchanged.

Out of scope: the original commit message mentions an edit to the
NVIDIA-derived `src/cuda-sim/cuda-math.h`. That file is deleted, and the
driver's `recipes/gpgpu-sim/driver/include/cuda-math.h` replaces it. The
rewritten patch must not mention or touch it.

**Tests.**

- `recipes/gpgpu-sim/build.sh WORKDIR` completes. Without the patch the
  compilation of `abstract_hardware_model.h` users and of `gpu-sim.cc`
  fails.
- `scripts/provenance-check.sh` passes.
- All of `tests/driver.test.mjs` passes, which needs a working simulator.
- Suggested: a kernel load that hits a PTX syntax error (driver O-13)
  aborts the module without `=== CRASH` or `Backtrace:` lines in the
  module's printErr output.

---

## Patch 0006: accept LLVM NVPTX output (`.common`, double literals, `copysign`, `%dynamic_smem_size`)

Four independent fixes, all needed for PTX emitted by LLVM's NVPTX backend
(Clang for the C course, Numba through NVVM/llvmlite for the lab).

### 0006-a: the `.common` linkage directive

- Problem: `src/cuda-sim/ptx.l` has no rule for `.common`. PTX such as
  `.common .global .align 4 .u32 g;` fails to parse, and the abort comes
  from `init_parser`.
- Required: the lexer recognises `.common` and consumes it without
  producing a token. The declaration is then parsed as if the directive
  were absent (`.global .align 4 .u32 g;`). Treat `.common` as linkage
  only, with no effect on storage, alignment or initial value. The rule
  sits with the other directive rules (`.visible`, `.weak`,
  `.address_size`), before the generic identifier rules.

### 0006-b: hexadecimal double literals (`0d` + 16 hex digits)

- Problem: the lexer rule for `0[dD][0-9a-fA-F]{16}` reads the 16 hex
  digits with a `scanf` conversion meant for `long double`. On glibc x86-64
  this happens to fill the 64-bit value. Under musl it stores nothing
  usable, so every double literal such as `0d400C000000000000` reads as 0.0
  (or garbage).
- Required: read the 16 hex digits as a 64-bit unsigned integer and use
  those 64 bits, unchanged, as the IEEE-754 bit pattern of the
  `DOUBLE_OPERAND`'s value. Examples: `0d400C000000000000` is 3.5;
  `0dBFF0000000000000` is -1.0; `0d7FF8000000000000` is a quiet NaN.
  Single-precision `0f…` literals are unchanged.

### 0006-c: the `copysign` instruction

- Problem: `copysign` is not a known opcode, so
  `copysign.f32 %f3, %f1, %f2;` (or `.f64`) fails to parse.
- Required:
  - Add an opcode `COPYSIGN_OP`, mnemonic `copysign`, to
    `src/cuda-sim/opcodes.def`, with implementation function
    `copysign_impl`, one destination and the same operand-class flags as
    `max`/`min` (1, 1). The original places it right after `MIN_OP`. The
    position only affects enumerator numbering, and no driver code depends
    on it.
  - Add a lexer rule in `ptx.l` returning `OPCODE` with `COPYSIGN_OP` for
    `copysign`, alongside the other opcode rules.
  - Semantics (PTX ISA): `copysign.type d, a, b` sets `d` to the magnitude
    of `b` with the sign of `a`, for `.f32` and `.f64`. Any other type
    asserts. Read `a` and `b` with the instruction's type, and write `d`
    with that type. NaNs keep their payload, and only the sign bit is
    taken from `a`. Examples:
    - `copysign.f32 d, -0.0, 2.5` gives -2.5;
    - `copysign.f32 d, 1.0, -3.0` gives 3.0;
    - `copysign.f64 d, -1.0, 0.0` gives -0.0.
  - In `ptx_instruction::set_opcode_and_latency()` (`src/cuda-sim/cuda-sim.cc`),
    give `COPYSIGN_OP` the same latency and initiation-interval
    classification as `MAX_OP`/`MIN_OP`: the floating-point entries for
    `.f32`, the double-precision entries for `.f64`.

### 0006-d: the `%dynamic_smem_size` special register

- Problem: `mov.u32 %r2, %dynamic_smem_size;` fails to lex. The register is
  unknown, and nothing in the simulator records a launch's dynamic shared
  memory size.
- Required:
  - In `class kernel_info_t` (`src/abstract_hardware_model.h`), add the
    public data member `m_dynamic_smem` (unsigned, original `size_t`,
    default 0) and a const getter returning it (original name
    `get_dynamic_smem`). The driver writes the member directly (0.3).
  - In `src/cuda-sim/opcodes.h`, enum `special_regs`, add the enumerator
    `DYNAMIC_SMEM_SIZE_REG`. The original appends it after `WARPSZ_REG`.
  - In `ptx.l`, add a rule mapping the exact text `%dynamic_smem_size` to
    `SPECIAL_REGISTER` with that enumerator. Place it among the other
    `%…` special-register rules, which come before the generic
    `[$%][a-zA-Z0-9_$]+` identifier rule.
  - In `ptx_thread_info::get_builtin()` (`src/cuda-sim/ptx_sim.cc`), return
    the dynamic shared-memory size of the thread's kernel
    (`m_dynamic_smem` of the thread's `kernel_info_t`) for that register,
    whatever the dimension selector.

**Tests.**

- `tests/driver.test.mjs`:
  - T-9 "printf": uses `mov.f64 %fd1, 0d400C000000000000` and expects
    `7 3.500000 text 0\n7 3.500000 text 1\n`. Without 0006-b the middle
    field is `0.000000`. It also needs 0010.
  - T-25 "printf packing": the Clang PTX in `tests/driver/kernels.ptx`.
  - T-10 "dynamic shared memory": launches with 8 bytes of dynamic shared
    memory and expects the third output word (from `%dynamic_smem_size`) to
    be 8, the float to read `3.140000`, and the int view `1078523331`.
- `tests/numba-docs.test.mjs`: `kernel_print.py` (exact output
  `7 3.500000 text 0\n7 3.500000 text 1\n`) and `memory_dynshared.py`
  (output starting `3.140000\n1078523331\n3.140000\n1\n`).
- Suggested new tests:
  - A module containing `.common .global .align 4 .u32 g;` and a kernel
    storing 5 to `g` and copying it to an output buffer. Expected: loads,
    and the output is 5.
  - Kernels evaluating the three `copysign` examples above. Expected: the
    stated results, bit-exact (check the sign of -0.0 with `Object.is`).
  - `mov.u32 %r1, %dynamic_smem_size` with dynamic shared size 0 and with
    256. Expected: 0 and 256.

---

## Patch 0007: mark cooperative launches; let a diverged warp reach a grid barrier

This patch only adds infrastructure. 0009 uses it, and the two must be
reviewed together. The driver calls this design decision O-20.

**Problem.** For grid synchronisation the simulator must know which
launches are cooperative. It must also let a warp whose threads diverged
bring all its threads to a grid barrier. At `c3eeb6d` nothing marks a
launch as cooperative, and the SIMT reconvergence stack (`simt_stack`)
only runs the path on its top.

**Required behaviour.**

1. `kernel_info_t` (`src/abstract_hardware_model.h`) gets the public `bool`
   data member `m_cooperative`, default `false`. The driver sets it (0.3).
2. Class `core_t` (`src/abstract_hardware_model.h`) gets a virtual hook
   that a thread calls when it arrives at a grid barrier, taking the
   thread's hardware thread id within the core (original:
   `grid_barrier_arrive(unsigned hw_tid)`). Its base implementation does
   nothing, so the performance model's `shader_core_ctx` and any other core
   ignore grid barriers.
3. Class `simt_stack` (`src/abstract_hardware_model.h` and `.cc`) gets an
   operation (original: `run_pending_path(const simt_mask_t &waiting)`,
   returning `bool`). Given the mask of the warp's lanes that wait at the
   grid barrier, it does this:
   - Examine the stack entries below the top, nearest first.
   - If an examined entry is a call entry (`STACK_ENTRY_TYPE_CALL`), stop
     and return false. Never look past a function-call boundary.
   - Otherwise, if an entry has at least one active lane that is not in
     `waiting`, and its reconvergence PC equals the top entry's
     reconvergence PC (it is a sibling path of the same divergence), move
     that entry to the top of the stack. The former top and the other
     entries keep their relative order. Return true.
   - Return false if no such entry exists.
   
   The entry is moved, not copied: the stack size does not change. A short
   comment in the header should state the contract.

**Tests.**

- Through 0009: T-11, T-12 and the Numba cooperative tests (see 0009).
- Suggested unit test of the stack operation, with warp size 4:
  - Set up the stack as: bottom, a normal entry with mask 1111 and
    reconvergence PC R0; above it, a normal entry for lanes 0011 at PC P1
    and reconvergence PC R; on top, a normal entry for lanes 1100 at PC P2
    and reconvergence PC R.
  - With `waiting` = 1100: returns true. The top is now the 0011 entry,
    and the 1100 entry sits directly below it.
  - With `waiting` = 1111: returns false and the stack is unchanged.
  - With a call entry directly below the top: returns false.

---

## Patch 0008: stop printing "PDOM analysis already done" on every call

**Problem.** In `call_impl` (`src/cuda-sim/instructions.cc`), each executed
`call` whose target function already had its post-dominator analysis
prints `GPGPU-Sim PTX: PDOM analysis already done for <callee>`. This
happens per thread, per call, including every `vprintf` call. It floods
the simulator's stdout (the module's `print` callback in the C course, the
console in the lab) and slows large runs.

**Required behaviour.**

- In `call_impl`, when the callee's PDOM analysis is already set, print
  nothing.
- When it is not set, behave exactly as before:
  - print `GPGPU-Sim PTX: finding reconvergence points for '<callee>'...`;
  - run `do_pdom()` only if the callee has a body (function size > 0);
  - mark it set.
- Leave the similar kernel-level message in
  `cuda_sim::gpgpu_cuda_ptx_sim_main_func` (`PDOM analysis already done
  for <kernel>`, printed once per launch) unchanged.

**Tests.**

- Suggested: run T-9's kernel (`show`, 2 threads, each calling `vprintf`)
  in a fresh simulator and collect the module's print/printErr lines.
  - Expected: no line contains `PDOM analysis already done for vprintf`.
    Before the patch there is at least one, for the second thread's call.
  - Expected: exactly one line contains
    `finding reconvergence points for 'vprintf'`.
- `tests/driver.test.mjs` collects these lines in `lastChatter` but does
  not assert them, so it still passes either way.

---

## Patch 0009: run cooperative launches with every block resident (grid synchronisation)

**Problem.** Numba's `cuda.cg.this_grid().sync()` and Clang's cooperative
groups compile to calls to two external device-runtime functions:

- `cudaCGGetIntrinsicHandle` (`.param .b32` in, `.param .b64` result);
- `cudaCGSynchronize` (`.param .b64` handle and `.param .b32` flags in,
  `.param .b32` result).

The functional simulator (`cuda_sim::gpgpu_cuda_ptx_sim_main_func`) runs
the CTAs of a grid one after another, each to completion, so a grid-wide
barrier can never be honoured. `call_impl` treats both names as ordinary
calls to functions with no body.

Before: a cooperative kernel crashes or misbehaves when it calls a
bodiless function. Even with no-op stubs, blocks read data that other
blocks have not written yet. T-11 fails.

After: all CTAs of a cooperative launch are resident at once, and a call
to `cudaCGSynchronize` holds every thread of the grid until all non-exited
threads of the grid have reached a grid barrier.

**Files and functions.**

- `src/cuda-sim/ptx_ir.cc`: the `ptx_instruction` constructor (call
  classification).
- `src/cuda-sim/instructions.cc`: `call_impl`.
- `src/cuda-sim/cuda-sim.h` and `cuda-sim.cc`: class `functionalCoreSim`
  (constructor, destructor, `initializeCTA`, `executeWarp`, new members),
  and `cuda_sim::gpgpu_cuda_ptx_sim_main_func`.
- Uses 0007: `kernel_info_t::m_cooperative`, `core_t`'s grid-barrier hook,
  and the `simt_stack` pending-path operation.

**Required behaviour.**

1. **Call classification** (`ptx_instruction` constructor). A `call` whose
   target is named `cudaCGGetIntrinsicHandle` or `cudaCGSynchronize` is
   flagged like a call to `vprintf` (`m_is_printf` set). As a result,
   `set_opcode_and_latency` classifies it as `ALU_OP`, not `CALL_OPS`, and
   the SIMT stack does not push a call frame waiting for a `ret` that never
   comes.
2. **Intrinsics in `call_impl`.** After the existing PDOM and
   argument-count checks, and before the generic call path, handle the two
   names. The `vprintf` and CDP branches keep their behaviour.
   - `cudaCGSynchronize`: call the executing thread's core's grid-barrier
     hook (`thread->get_core()`) with the thread's hardware thread id
     (`get_hw_tid()`).
   - Both: if the call has a return operand, store a value of the callee's
     declared return size into it: 1 for `cudaCGGetIntrinsicHandle` (any
     non-zero handle is valid), 0 (success) for `cudaCGSynchronize`. The
     store must be visible to the `ld.param.b64` / `ld.param.b32` of the
     return parameter that follows the call. The original writes the value
     into the thread's local memory at the address of the return operand's
     symbol, which is where those `ld.param` instructions read in a
     kernel-level call.
   - Return without entering the callee: no frame pushed, the PC advances
     normally.
   - For a non-cooperative launch, `cudaCGSynchronize` is accepted, does
     not block, and returns 0.
3. **Per-thread arrival** (`functionalCoreSim`).
   - The core keeps two flag arrays, zero-initialised at construction and
     freed in the destructor:
     - "thread at grid barrier", one flag per hardware thread
       (warp count × warp size);
     - "warp at grid barrier", one flag per warp.
   - Its override of the grid-barrier hook sets the thread's flag, only
     when the core's kernel has `m_cooperative` set.
4. **Warp waiting rule.** A warp with live threads counts as waiting at
   the grid barrier when all of these hold:
   - at least one of its lanes has the thread flag set;
   - every lane in the active mask of the SIMT stack's top entry has the
     flag set;
   - the 0007 pending-path operation, given the flagged lanes, finds no
     sibling path with unflagged threads to bring to the top.
   
   When the top path is fully flagged but such a sibling exists, the
   sibling is moved to the top and the warp keeps executing, so lanes on
   other branches of a divergence also reach the barrier. Once the rule
   holds, set the warp's "warp at grid barrier" flag.
5. **`executeWarp(i, allAtBarrier, someOneLive)`.** At the start, if warp
   `i` is already flagged at the grid barrier, or has live threads and now
   meets the waiting rule:
   - execute no instruction;
   - set `someOneLive` if it has live threads;
   - leave `allAtBarrier` untouched, so a warp waiting at the grid barrier
     does not prevent the release of a CTA-level `bar.sync` among the
     block's other warps;
   - return.
   
   Otherwise behave exactly as before.
6. **Slot per block.** `functionalCoreSim` gets a slot number, default 0.
   `initializeCTA` passes it as the SM id (`sid`, third argument) to
   `ptx_sim_init_thread`, where `c3eeb6d` passes the constant 0.
   - Effect: `ptx_sim_init_thread` keys each CTA's shared memory, sstarr
     memory, `ptx_cta_info` and per-thread local memory by
     `hw_cta_id × gpgpu_param_num_shaders + sid`, with `hw_cta_id` 0 here,
     and by `sid`. Distinct slots therefore give simultaneously resident
     blocks distinct shared and local memories.
   - This relies on the slot count (at most 80, enforced by the driver)
     staying below the shader count (108 for SM80_A100). Otherwise the
     keys collide.
   - Non-cooperative launches keep slot 0, so their behaviour is unchanged.
7. **Block control** (new `functionalCoreSim` operations; original names
   `start(slot)`, `run_to_grid_barrier()`, `open_grid_barrier()`):
   - Start: record the slot and initialise the CTA, taking the kernel's
     next CTA, as `execute` does at its start.
   - Run to grid barrier: repeat rounds over all warps, using
     `executeWarp`, with the same CTA-barrier release rule as `execute`:
     when all live warps are at `bar.sync` (or waiting at the grid
     barrier), clear the `bar.sync` flags. Stop:
     - with result "finished" (false) when no warp has live threads;
     - with result "at barrier" (true) after a round in which every warp
       with live threads is flagged at the grid barrier.
   - Open the barrier: clear all "warp at grid barrier" and "thread at grid
     barrier" flags.
8. **Main function.** In `gpgpu_cuda_ptx_sim_main_func`, after the
   existing set-up (PDOM, `max_cta`, checkpoint variables), when the
   kernel's `m_cooperative` is set:
   1. Create one `functionalCoreSim` per remaining CTA, each started with
      slot 0, 1, 2, … in creation order, until the kernel has no more CTAs.
      CTA order is the kernel's usual x, then y, then z.
   2. Repeat rounds while at least one block stopped "at barrier" in the
      previous round:
      - run every block, in slot order, to its grid barrier or to
        completion;
      - then open the barrier in every block.
      
      A block that has finished reports "finished" at once.
   3. Delete all the blocks.
   
   The kernel then has no CTAs left. The existing sequential CTA loop runs
   zero times, and the rest of the function (checkpoint store, finished
   kernel registration, statistics) proceeds as before. Device-side launches
   (`launch_all_device_kernels`) are not run for cooperative grids.
   Non-cooperative kernels take the unchanged sequential path.
9. **Ordering.** Within a round, blocks run in slot order and warps in warp
   order. So device `printf` (0010) from a cooperative kernel appears grouped
   per barrier phase, then per block.

**Tests.**

- `tests/driver.test.mjs`:
  - T-11 "grid sync": kernel `gridsync`, cooperative launches of 2×16 and
    32×32. Each thread writes `index+1` to `marks[index]`, calls
    `cudaCGGetIntrinsicHandle(4)` and `cudaCGSynchronize(handle, 0)`, then
    reads `marks[(index + blockDim) mod n]` into `out[index]`. Expected:
    `out[i] = ((i + block) mod n) + 1` for every i. Without 0009, blocks
    read zeros from later blocks.
  - T-12 "cooperative limit": 81 blocks are rejected by the driver with
    720 and nothing runs; 80 blocks of 32 run (return 0), and the marks
    are non-zero.
- `tests/numba-docs.test.mjs`: `doc_examples/test_cg.py` (Numba's own
  cooperative-groups example) and `tests/numba-docs/cg_max_blocks.py`
  (`sequential_rows` on 32×32 with `g.sync()` in a loop, expecting
  `A == arange(32)[:, None]`, then printing `PASS`).
- Suggested new tests:
  - **Divergent sync.** Odd and even lanes take different branches, and
    each branch calls `cudaCGSynchronize` at its own call site. Each branch
    writes a mark before its call and, after it, reads a mark written by a
    thread of another block. Launch 4 blocks of 32 cooperatively. Expected:
    every read sees the other thread's mark. This exercises the
    pending-path move of 0007.
  - **Separate shared memory.** Each block's thread 0 stores the block
    index in a `.shared` word, then `bar.sync 0`, grid sync, and every
    thread copies the shared word to `out[global index]`. Launch 8 blocks
    cooperatively. Expected: `out[i] = i / blockDim`. With a constant slot
    all blocks would share one shared memory.
  - **Early exit.** Threads with odd block index return before the sync;
    the others sync and then read. Expected: no hang; the results of the
    syncing blocks are correct.
  - **Non-cooperative call.** A normal `cuLaunchKernel` of `gridsync` with
    1 block. Expected: returns 0; `cudaCGSynchronize` returns 0 to the
    kernel.

---

## Patch 0010: device `printf` formats every C conversion and buffers the text; `cvta.const`

### 0010-a: `vprintf`

**Problem.** `src/cuda-sim/cuda_device_printf.cc` at `c3eeb6d`
(`my_cuda_printf`, called from `gpgpusim_cuda_vprintf`):

- understands only `%u`, `%d` and `%f`, and aborts with "printf parsing
  support is limited to %u, %f, %d" on anything else (`%lld`, `%s`, `%x`,
  `%%`, …);
- uses a fragile alignment heuristic for doubles;
- writes straight to the process stdout, which the lab does not capture
  (driver-spec 3.6).

Before: Numba's `print(x, 3.5, "text", tid)` (which lowers to
`%lld %f %s %lld`) aborts the simulator.

After: every common conversion is formatted as C's `printf` would format
it, and the text is buffered and returned by `gpgpusim_printf_take()`.

**Required behaviour.**

1. **Buffer.**
   - Keep one process-wide output buffer (a growing string), initially
     empty. Each `vprintf` call appends its formatted text. Nothing is
     written to stdout.
   - Define `gpgpusim_printf_take()` with C linkage, no parameters,
     returning `const char *`.
   - Each call returns a NUL-terminated pointer to all text appended since
     the previous call, in production order, and leaves the buffer empty.
   - With nothing pending it returns a pointer to an empty string, never
     NULL.
   - The returned memory stays valid until the next call. The original
     swaps the buffer into a second static string that the function owns.
   - The buffer persists across launches until taken. The driver never
     clears it; the lab calls the function after each launch.
2. **Reading the two `vprintf` arguments** (`gpgpusim_cuda_vprintf`,
   called from `call_impl`):
   - Assert that the callee declares exactly 2 arguments.
   - The actual parameters are the call operands at positions
     `n_return + 1` and `n_return + 2`. Each is a `.param` symbol in the
     calling thread's local memory.
   - Read 8 bytes from each at its symbol address: the generic address of
     the format string, and the generic address of the argument buffer.
   - Format string: decode the generic address with the simulator's
     `decode_space` (generic space, so it resolves to global, shared or
     local memory). Read bytes until a NUL or at most 4096 bytes.
   - Argument buffer: if its address is 0, there are no argument bytes.
     Otherwise decode it the same way and copy `L` bytes, where `L` is the
     calling thread's current function's local frame size
     (`thread->get_finfo()->local_mem_framesize()`) plus 64.
   - The `vprintf` return value is not written. As before, the
     `ld.param.b32` after the call reads whatever the return parameter
     holds.
3. **Formatting.** Walk the format string:
   - Characters other than `%` are copied unchanged.
   - `%%` produces `%`.
   - Otherwise parse a specification:
     - zero or more flags from `- + space # 0`;
     - an optional decimal width;
     - an optional `.` followed by an optional decimal precision;
     - zero or more length modifiers from `h l L j z t`;
     - one conversion character.
     
     `*` (width from an argument) is not supported. It is treated as the
     conversion character and falls under "anything else" below.
   - The argument is "long" if the modifiers include any of `l`, `L`, `j`,
     `z` or `t`. `h` and `hh` do not make it long. They are dropped, and the
     value is formatted as a plain int.
   - Each argument is read from the argument buffer at a running offset
     that starts at 0:
     1. Round the offset up to a multiple of the argument's size.
     2. Read the value. If the bytes lie past the end of the copied buffer,
        the value is 0.
     3. Advance the offset by the size.
   - Conversions:
     - `d i o u x X c`, long: 8-byte integer, formatted by the host C
       library with the same flags, width and precision and the `ll`
       modifier.
     - `d i o u x X c`, not long: 4-byte int, formatted with the same flags,
       width and precision and no length modifier.
     - `f F e E g G a A`: 8-byte double, formatted with the same flags,
       width and precision.
     - `s`: an 8-byte generic address. Read the string as for the format:
       generic decode, up to NUL or 4096 bytes. Format it with the same
       flags, width and precision.
     - `p`: an 8-byte value, printed as `0x` followed by lowercase hex with
       no padding. Flags and width are ignored.
     - Anything else: the specification text, from `%` up to and including
       that character, is copied literally, and no argument is consumed.
   - If the format ends in the middle of a specification (no conversion
     character), stop. The partial specification is not output.
   - Each single conversion's output is limited to 511 bytes and truncated
     beyond that. This includes long `%s` strings.
   - Consequences of the alignment rule:
     - Numba's packing (all integers 64-bit with `ll`, doubles, 8-byte
       string addresses, 8-byte slots) is read correctly.
     - Clang's natural packing (a 4-byte int followed by an 8-aligned
       double) is also read correctly: `%d` at 0, `%f` at 8, `%s` at 16,
       `%lld` at 24 in `tests/driver/kernels.ptx`.
4. **Ordering.** Calls append in simulation order: within a CTA, warps in
   order and lanes ascending; CTAs in launch order (see 0009 for
   cooperative grids).
5. Remove the old `my_cuda_printf` and its abort. The declaration of
   `gpgpusim_cuda_vprintf` in `cuda_device_printf.h` is unchanged.

### 0010-b: `cvta.const` / `cvta.to.const`

- Problem: `cvta_impl` (`src/cuda-sim/instructions.cc`) handles only
  shared, local and global spaces and aborts on `const`. PTX such as
  `cvta.const.u64 %rd2, $str;` (a string literal placed in `.const`) aborts
  the run.
- Required: in both directions (to generic and from generic), treat
  `const_space` exactly like `global_space`. The address maps through the
  global/generic identity mapping, which is valid because the simulator
  keeps `.const` variables in global memory. Other spaces are unchanged.

**Tests.**

- `tests/driver.test.mjs`:
  - T-9 "printf": Numba-style packing, 2 threads. Expected
    `gpgpusim_printf_take()` = `7 3.500000 text 0\n7 3.500000 text 1\n`;
    a second call returns `""`.
  - T-25 "printf packing": Clang `printf("%d %f %s %lld\n", 7, 3.5, "x",
    9LL)` from lanes 0 and 1 of a 32-thread block. Expected
    `7 3.500000 x 9\n7 3.500000 x 9\n`.
- `tests/numba-docs.test.mjs`: `kernel_print.py` (stdout exactly
  `7 3.500000 text 0\n7 3.500000 text 1\n`); `memory_dynshared.py` (prints
  floats and ints from kernels).
- Suggested new tests:
  - Format `[%5d|%-5d|%05.1f|%x|%X|%o|%c|%%|%e|%g|%10s|%.2s|%hd|%q]` with
    arguments packed naturally: int 42, int 42, double 3.14159, int 255,
    int 255, int 8, int 65, double 1234.5, double 0.0001, address of
    "abc", address of "xyz", int 70000. Expected:
    `[   42|42   |003.1|ff|FF|10|A|%|1.234500e+03|0.0001|       abc|xy|70000|%q]`.
  - Fewer arguments than conversions: `%d %d` with one int 5. Expected
    `5 0`.
  - The format string in `.const`, reached with `cvta.const.u64`. Expected:
    printed correctly, no abort.
  - `%p` with address 0x10. Expected `0x10`.

---

## Patch 0011: `neg.f32`/`neg.f64` of +0, and `setp.eq/ne` on `.b16`/`.b32`

Both in `src/cuda-sim/instructions.cc`.

### 0011-a: `neg_impl`

- Problem: `neg.f32` and `neg.f64` compute zero minus the operand. That
  gives +0.0 for +0.0, where the PTX ISA (sign flip) requires -0.0. LLVM
  emits `neg` for unary minus and relies on the sign of zero (for example
  `copysign` and division by -0.0 giving -inf).
- Required: for `F32_TYPE`, and for `F64_TYPE`/`FF64_TYPE`, the result is
  the operand with its sign bit inverted, for every input including ±0,
  ±inf and NaN. Integer and `F16_TYPE` cases are unchanged; f16 keeps its
  "zero minus x" behaviour.
- Examples:
  - `neg.f32` of +0.0 gives -0.0 (bits `0x80000000`); of -0.0 gives +0.0;
    of 1.5 gives -1.5.
  - `neg.f64` of +0.0 gives bits `0x8000000000000000`.

### 0011-b: `CmpOp`

- Problem: in `CmpOp(type, a, b, cmpop)` the `B16_TYPE` and `B32_TYPE`
  cases have no `break` after their inner switch. Control falls through to
  the `B64_TYPE` case and overwrites the result with a comparison of the
  full 64-bit register contents. When two `.b32` (or `.b16`) operands are
  equal in their low 32 (or 16) bits but differ in the upper bits of the
  simulator's 64-bit register storage, `setp.eq.b32` gives false and
  `setp.ne.b32` true.
- Required: for `B16_TYPE`, compare only the low 16 bits; for `B32_TYPE`,
  only the low 32 bits. The result is final for that type (no fall-through).
  `B64_TYPE` and all other types are unchanged. Only `EQ` and `NE` are
  valid for these types, as before (others assert).

**Tests.**

- No existing test isolates these. LLVM PTX in the Numba doc examples
  (`tests/numba-docs.test.mjs`) may exercise them indirectly.
- Suggested `neg` test: a kernel with `neg.f32 %f2, %f1` on input +0.0 that
  stores `%f2`. Expected bits `0x80000000`; before the patch `0x00000000`.
  Likewise `.f64`.
- Suggested `setp` test: register A from an immediate `mov.b32 %r1, -1;`
  (literal operands are 64-bit, so the upper storage bits may be set);
  register B from `ld.global.u32 %r2` of `0xFFFFFFFF`. Then
  `setp.eq.b32 %p1, %r1, %r2;` and `selp.u32` 1/0 into the output.
  - Expected: 1. Repeat with `setp.ne.b32`, expected 0, and with
    `.b16`/`ld.global.u16` of `0xFFFF`.
  - Unverified: that this register construction actually leaves differing
    upper bits at `c3eeb6d`. Before relying on the test, the implementer
    must confirm that it fails without the fix. If it does not, find
    another producer of a `.b32` register with non-zero upper storage bits,
    or test `CmpOp` directly with hand-built `ptx_reg_t` values whose low
    halves match and upper halves differ.

---

## Patch 0012: `arg_buffer_t` gets a deep copy constructor and a correct assignment

**Problem.** Class `arg_buffer_t` (`src/cuda-sim/ptx_ir.h`) holds the
argument values of a `call` between `copy_args_into_buffer_list` and
`copy_buffer_list_into_frame` (`ptx_ir.cc`). When the callee's formal
parameter is a `.param` (not a register), the object owns a heap buffer
(`m_param_value`, `m_is_param` true) and frees it in its destructor.

At `c3eeb6d`:

- the only copying constructor takes an extra `gpgpu_context *` argument;
- the compiler-generated copy constructor copies the pointer;
- the assignment operator returns `void`, deep-copies over the old buffer
  without freeing it (a leak), and is not safe against self-assignment.

`arg_buffer_list_t` is a `std::list<arg_buffer_t>`. Pushing a temporary
into it copies the object, so two objects free the same buffer: a double
free and heap corruption. LLVM's NVPTX output passes device-function
arguments as `.param`, so any non-inlined device-function call with
arguments corrupts the heap. Under Emscripten that is an abort or random
failures later.

**Required behaviour.**

1. A one-argument copy constructor makes an independent deep copy:
   - same destination symbol, source operand, register flag and value;
   - same param flag and byte count;
   - when it holds a param, a newly allocated buffer with the same bytes.
   
   The source operand (`m_src_op`, an `operand_info`) is copy-constructed
   from the other object's.
2. Copy assignment:
   - does nothing on self-assignment;
   - otherwise frees this object's own param buffer if it holds one, then
     deep-copies as above;
   - returns a reference to this object.
3. The destructor and the other constructors are unchanged. Each object
   frees exactly the buffer it owns.

**Tests.**

- Suggested: a module with a non-entry function and an entry that calls it
  through LLVM-style `.param` passing:
  - the function is `.func (.param .b32 r) add2(.param .b32 a, .param .b32 b)`
    and returns `a + b`;
  - the entry calls it in a `{ .param .b32 p0; .param .b32 p1;
    .param .b32 rv; … call.uni (rv), add2, (p0, p1); ld.param.b32 … }`
    block, with 2 and 40, and stores the result.
  
  Launch 64 threads in a loop of 100 launches. Expected: every result is
  42; no abort and no `free()` or heap error.
- `tests/numba-docs.test.mjs` (`device_functions.py` and the doc examples)
  may reach this path if Numba does not inline the device function. That is
  not guaranteed.

---

## Patch 0013: `gpgpu_t::set_heap_base`

**Problem.** `gpgpu_t::gpu_malloc` and `gpu_mallocarray`
(`src/cuda-sim/cuda-sim.cc`) hand out addresses from the member
`m_dev_malloc`. It starts at `GLOBAL_HEAP_START` (`0xC0000000`), set in
the `gpgpu_t` constructor in `src/abstract_hardware_model.cc`, and grows by
each size rounded up to 256. A driver that wants each simulated device to
allocate from its own address range has no way to move the cursor.

**Required behaviour.**

- Add a public method on `gpgpu_t` (`src/abstract_hardware_model.h`) named
  `set_heap_base`, taking one `unsigned long long` and returning nothing.
- It sets the address that the next `gpu_malloc` / `gpu_mallocarray`
  returns. Later allocations continue from there with the usual 256-byte
  rounding.
- Nothing else changes, and the simulator never calls it itself.

**Interdependence.** The clean-room driver does not use it (it allocates
from `0xC0000000 + slot × 0x20000000` with its own allocator, driver-spec
2.2 and 3.5). The method is kept only as an API for other drivers.

**Tests.** No repository test. Suggested unit test:

- after `set_heap_base(0xE0000000)`, `gpu_malloc(100)` returns
  `0xE0000000` and a following `gpu_malloc(1)` returns `0xE0000100`;
- `set_heap_base(0xC0000000)` followed by `gpu_malloc(256)` returns
  `0xC0000000`.

---

## Summary of acceptance

| Patch | Existing tests that exercise it | Suggested new tests |
|---|---|---|
| 0001 | none (build only) | inline `synchronize`, `start_sim_thread` creates no thread |
| 0002 | none | string loader parses once, no stdin, temp file removed |
| 0003 | none | `push` on stream 0 completes inline |
| 0004 | none (AccelWattch not built) | no SSE flags under `emcmake` |
| 0005 | `build.sh`; all of `tests/driver.test.mjs` | abort path without crash banner |
| 0006 | T-9, T-10, T-25; `kernel_print.py`, `memory_dynshared.py` | `.common`, `copysign`, `%dynamic_smem_size` values |
| 0007 | T-11, T-12; `test_cg.py`, `cg_max_blocks.py` (with 0009) | `simt_stack` pending-path unit test |
| 0008 | none asserted | count of "PDOM analysis already done for vprintf" = 0 |
| 0009 | T-11, T-12; `test_cg.py`, `cg_max_blocks.py` | divergent sync, separate shared memory, early exit, non-cooperative call |
| 0010 | T-9, T-25; `kernel_print.py`, `memory_dynshared.py` | conversion table, missing args, `cvta.const`, `%p` |
| 0011 | none isolated | `neg` of +0, `setp.eq.b32` high-bit case |
| 0012 | possibly the Numba doc examples | repeated `.param` device-function calls |
| 0013 | none | `set_heap_base` unit test |

How to run:

- `GPGPUSIM_ARTIFACTS=DIR node --test tests/driver.test.mjs`, after
  `scripts/build.sh gpgpu-sim WORKDIR` (see `recipes/gpgpu-sim/README.md`).
- `tests/numba-docs.test.mjs` needs the assembled browser runtime; set
  `NUMBA_DOCS_ALL=1` for the slow examples.
- `scripts/provenance-check.sh WORKDIR/gpgpu-sim` must still pass.

## Choices left to the implementer (not OPEN items)

These are places where the original behaviour may be accidental. Each is
fully described above. The implementer may keep the original behaviour, as
the default, or improve it, provided the listed tests still pass:

- D-1 (0001): the inline drain omits the max-cycle/instruction/CTA stop and
  `print_simulation_time()`.
- D-2 (0009): warps waiting at the grid barrier do not block the release of
  a CTA `bar.sync` among the block's other warps.
- D-3 (0009): the return value of the two intrinsics is written at the
  return symbol's address without adding the local-memory stack pointer.
  This is correct for calls made directly from a kernel entry. If either
  intrinsic is called from inside a non-inlined device function, make sure
  the following `ld.param` sees the value.
- D-4 (0010): the argument buffer is copied with length equal to the
  calling function's local frame size + 64. A larger copy is harmless if
  the source memory is readable.
- D-5 (0010): `%hd`/`%hhd` print the full 4-byte int, without truncation to
  short or char.

## OPEN items

None. Every behaviour of patches 0001–0013 could be stated without quoting
code. The one unverified point, the register construction in the 0011-b
test, is a test-design caveat, not a behaviour gap. It is flagged in place
with a fallback.

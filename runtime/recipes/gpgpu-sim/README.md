# GPGPU-Sim WebAssembly build

`build.sh` rebuilds GPGPU-Sim with this component's CUDA driver layer from
pinned sources, and links the same objects twice:

| Output | Form | Client |
| --- | --- | --- |
| `simulated-gpu.so` | Pyodide side module (Emscripten 3.1.58) | Numba's own CUDA target, through `ctypes`, in place of NVIDIA's driver  |
| `cuda-sim.js`, `cuda-sim.wasm` | standalone modularised Emscripten module, factory `createCudaSim`, `gpgpusim.config` embedded at `/sim/gpgpusim.config` | not in a release; `tests/driver.test.mjs` |
| `gpgpusim.config` | the SM80_A100 configuration without its comment lines, with 2 cores and 2 memory channels, no wait before each kernel and an L2 of 256 KB (`build.sh` says why) | the worker, which places it at `/sim` |

```sh
runtime/build.sh gpgpu-sim           # from the root of the repository
runtime/tools/provenance-check.sh build/gpgpu-sim
```

It needs git, cmake, make, flex and bison, and network access to GitHub
(sources, emsdk) and the Emscripten release mirror. `EMSDK_DIR` may name an
emsdk directory to reuse; it is checked against the same pins. A clean build
takes about two minutes on four cores. Two clean builds, in different
directories, give identical bytes.

## Inputs

| Input | Pin | Why |
| --- | --- | --- |
| GPGPU-Sim | `gpgpu-sim/gpgpu-sim_distribution` @ `c3eeb6d` | simulator (BSD) |
| GPU config | `configs/tested-cfgs/SM80_A100` | A100, compute capability 8.0 |
| zlib | 1.3.1 | GPGPU-Sim dependency |
| Emscripten | 3.1.58 (emsdk 7.0.5) | the ABI of Pyodide 0.27.7 |
| Driver layer | `driver/` in this directory | the component's own driver API, interface headers, math helpers and build glue |

**No NVIDIA files are used in the build.** No CUDA toolkit, CUDA header or
NVIDIA package is fetched. The source archive that `build.sh` unpacks never
holds GPGPU-Sim's three NVIDIA-derived files (`libcuda/cuda_api.h`,
`libcuda/cuda_runtime_api.cc`, `src/cuda-sim/cuda-math.h`), the rest of
`libcuda/` or `libopencl/`. `build.sh` stops if it does. It then places `driver/include/gpgpu_context.h` at
`libcuda/gpgpu_context.h`, the one path there the simulator's sources
include. `runtime/tools/provenance-check.sh` checks a build: no output contains
`nvidia`, `proprietary`, `confidential`, `cuda_api` or `cuda_runtime_api`,
the three files are absent, and every compiler dependency file lists only
files of the patched GPGPU-Sim tree, zlib, `driver/` and Emscripten.

## The driver layer (`driver/`)

Written clean-room from `docs/clean-room/driver-spec.md`, whose author read
GPGPU-Sim's BSD sources and Numba's driver binding but none of the
NVIDIA-derived files. `docs/clean-room/implementation-notes.md` lists what
the implementer read and the decision taken for each open item.

| File | What it is |
| --- | --- |
| `layer/driver.cc` | the driver API (section 1.2 of the specification) over GPGPU-Sim |
| `layer/sim_context.cc` | the `gpgpu_context` constructor and the definitions GPGPU-Sim expects from a CUDA frontend |
| `include/sim_driver.h` | the C interface both clients call |
| `include/gpgpu_context.h` | the simulator-wide context class GPGPU-Sim's sources use |
| `include/cuda-math.h` | the conversion and math helpers in place of GPGPU-Sim's NVIDIA-derived `cuda-math.h` |
| `include/vector_types.h`, `driver_types.h`, `builtin_types.h` | the few CUDA type names GPGPU-Sim's sources use, written from the specification's names and values |
| `cmake/FindCUDAToolkit.cmake` | stands in for CMake's module: the "toolkit" is `include/`, the version gives `CUDART_VERSION` |
| `CMakeLists.txt` | builds the simulator libraries and the layer, without `libcuda/`, `libopencl/` or the power model |

What the layer does, in brief (the specification is the reference):

- **Devices.** Two simulated device slots behind one simulator; one visible
  device by default. `gpgpusim_set_visible_devices(count, first, second,
  links)` maps ordinals to slots and declares directed peer links (bit
  `to * 2 + from`, by ordinal); `gpgpusim_set_device_uuid(slot, bytes)`
  sets a slot's UUID.
- **Memory.** A 64 MiB pool per slot at `0xC0000000 + slot × 0x20000000`,
  256-byte units, first fit with coalescing; fresh allocations read as zero.
  Copies must stay inside one allocation (its requested size) or one static
  symbol of a loaded module. A copy between slots needs peer access enabled
  from the destination's context to the source's.
- **Modules.** PTX text only. Each module gets its own symbol table under a
  shared base table, so modules never alias each other's globals. Before
  parsing, the layer routes every `ret` of a function with several to one
  final `ret` and splits vector stores of immediates into scalar stores
  (GPGPU-Sim's reconvergence analysis and parser need both), so Numba's and
  a CUDA C course's PTX get the same treatment. A PTX syntax error aborts (O-13).
- **Launches** run synchronously in functional mode, unless
  `gpgpusim_timing_mode(1, limit)` asks for the timing model (driver spec
  4.7). Cooperative launches
  (at most 80 blocks, from the configuration) run every block resident, with
  grid synchronisation. Device `printf` output is buffered and returned by
  `gpgpusim_printf_take()`.
- **Streams and events** are accepted; all work completes in the call that
  issues it. IPC, managed and mapped memory and the linker return
  `NOT_SUPPORTED` (801).
- Both names of the five memory functions (`cuMemAlloc` and
  `cuMemAlloc_v2`, and so on) are exported; a CUDA C course needs the `_v2` ones.

Kernels run in functional mode (`PTX_SIM_MODE_FUNC=1`): results are exact,
cycle counts are not modelled, unless `gpgpusim_timing_mode(1, limit)` asks
for the timing model (driver spec 4.7, patch 0023).

## Using it

```python
os.environ.update(NUMBA_DISABLE_CUDA="0",          # Numba disables CUDA on 32-bit by default
                  NUMBA_CUDA_USE_NVIDIA_BINDING="0",
                  NUMBA_CUDA_DRIVER="/usr/lib/simulated-gpu.so",
                  PTX_SIM_MODE_FUNC="1")
os.chdir("/sim")                                   # holds gpgpusim.config
from numba import cuda
d_a = cuda.to_device(a)                            # cuMemAlloc_v2 + cuMemcpyHtoD_v2
```

`runtime/python/numba-runtime.py` does this, plus the Numba patches the browser needs.
A CUDA C course creates a fresh `createCudaSim` instance per run, calls
`FS.chdir('/sim')` and the `_cu*` exports directly.

## What the patches change

`build.sh` applies `patches/` to GPGPU-Sim. They modify only GPGPU-Sim's
own BSD files.

- **0001-0013** were written clean-room from
  [`docs/clean-room/patches-spec.md`](../../../docs/clean-room/patches-spec.md),
  a behavioural specification of the changes, and GPGPU-Sim's BSD sources,
  one commit per section of the specification, by an implementer who
  states that they did not see the earlier patches;
  [`docs/clean-room/patches-implementation-notes.md`](../../../docs/clean-room/patches-implementation-notes.md)
  records what was read and how they were checked. They:
  1. run stream work on the calling thread (`GPGPUSIM_NO_THREADS`): browsers
     only allow threads with cross-origin isolation (0001, 0003);
  2. parse PTX loaded from a string once, from a file, without reading
     stdin (0002; the layer loads from a file and does not depend on it);
  3. port to wasm32/musl: `backtrace`, an x86 `int 3`, SSE flags in
     AccelWattch, a duplicate `uint64_t` overload (0004, 0005);
  4. fix simulator bugs that LLVM's PTX exposes: `.common` linkage, double
     literals that musl's `%Lx` read as 0.0, `copysign`, `neg.f32/f64` of +0,
     `setp.eq/ne.b16/b32` comparing 64 bits, a shallow copy of call
     arguments, `%dynamic_smem_size`, `cvta.const`, and a message printed for
     every call (0006, 0008, 0010-0012);
  5. grid synchronisation: cooperative launches keep every block resident
     and `cudaCGGetIntrinsicHandle`/`cudaCGSynchronize` are simulator
     builtins; the barrier waits per thread, and a diverged warp brings its
     other branches to the barrier (0007, 0009);
  6. device printf: every C conversion, each argument at its own alignment,
     buffered for `gpgpusim_printf_take()` (0010);
  7. `gpgpu_t::set_heap_base` (0013; the layer does not need it).

  `tests/patches.test.mjs` (through the driver) and
  `tests/sim-units.test.mjs` (calling the simulator directly; set
  `GPGPUSIM_WORKDIR` to the work directory of this recipe) check them.
- **0014-0016** were written with the clean-room driver:
  - 0014 builds without the power model (specification O-27): guards
    `get_scaling_coeffs`, defines `MAX`, guards an unused AccelWattch
    include, and fixes the CMake line that never removed
    `power_interface.cc`;
  - 0015 makes `cvt` with `.sat` turn NaN into +0.0, as the PTX ISA says;
  - 0016 lets the lexer read negative decimal floating-point literals, as in
    `.const .f32 c[2] = {1.5, -2.0}`.
- **0017** was written clean-room from
  [`docs/clean-room/patch-0017-spec.md`](../../../docs/clean-room/patch-0017-spec.md)
  ([`docs/clean-room/patch-0017-implementation-notes.md`](../../../docs/clean-room/patch-0017-implementation-notes.md)
  records what was read): `wmma.mma` decodes the FP16 elements of its
  fragments from their bits (it read memory at the address the bits
  formed), forms products and sums in FP32, and `wmma.load` packs FP16
  elements in the order `wmma.mma` and `wmma.store` use.
  `tests/patches.test.mjs` checks it.
- **0018** computes FP16 numbers from their bits
  ([`docs/clean-room/patch-0018-spec.md`](../../../docs/clean-room/patch-0018-spec.md)).
- **0019** mends integer, half and double values: loads of 8, 16 and 64 bits,
  bit fields, division at the limits, signed zeros, conversions that
  saturate, carry, `rsqrt.approx.f64` and `vote.uni`.
- **0020** mends the corner cases that differed from the PTX ISA manual 9.5
  when somebody compared them: NaN to an integer, subnormals in `cvt`, large
  shift amounts, `rsqrt` of -0.0, `atom.add.f32` and `div.approx.f32`, and
  `.ftz` of the approximate instructions.
- **0021** gives `bar.warp.sync` its own instruction, and `vote.sync` its
  mask. The threads of a warp do not wait for each other: that is right when
  all threads of the mask come together. If threads that should have met at
  `bar.warp.sync`, `shfl.sync`, `vote.sync` or `match.sync` come on different
  paths, the launch returns 801.
- **0022** counts, for each PTX instruction of a launch, how often a warp
  executed it, the threads that executed it, the live threads of the warp
  that waited meanwhile, the threads that its guard switched off, and for
  global and constant memory the different 32-byte pieces and 128-byte
  lines that the threads of one step touched. It is off until
  `gpgpusim_counts_mode(1)`; `gpgpusim_counts_take()` gives the counts as
  JSON. They are counts in this model GPU, not times. Loads and stores in
  generic memory are not counted as memory.
- **0023** records a launch in the timing model: which block ran on which
  SM, from which cycle to which; for each warp, in how many cycles of its
  scheduler it issued, waited for a value, waited for memory or its
  atomics, was ready while another warp of its scheduler issued, was ready
  while its unit took nothing, waited at a barrier, had no decoded
  instruction, or had issued its last instruction while its block went on;
  a timeline of the first 16 warps of the SM that got the first block; and
  the L1 and L2 accesses, hits and misses. It only reads
  the model's state. `gpgpu_sim::invalidate_caches()` empties the caches.
  The driver turns it on for launches after `gpgpusim_timing_mode(1, limit)`
  (driver spec 4.7); `gpgpusim_timing_take()` gives the record as JSON.
  They are cycles of this model GPU, not times of a real GPU.
- **0024** replaces a short function of `src/gpgpu-sim/addrdec.cc`, the next power of two, whose text
  came from a web site that states no terms, with one of our own. With 2 memory channels both give 2.
  `tests/patches.test.mjs` checks 0018 and 0020 to 0023; `tests/instructions` checks
  0019 and all instructions that Numba programs may use.

## Licences

GPGPU-Sim is BSD-licensed (UBC), with AccelWattch, which is not
compiled, under BSD-2-Clause and further third-party parts listed in `NOTICE`. zlib is under the zlib licence.
The files in `driver/` are the component's own, under the repository's MIT
licence. The patches modify only GPGPU-Sim's own files; none touches an
NVIDIA-derived file, and those files are not compiled. The notices for what
`simulated-gpu.so` and `cuda-sim.wasm` contain are in
`licences/gpgpu-sim.txt`, which every release serves beside the program.

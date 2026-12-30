# Functional specification: driver API layer for Numba on GPGPU-Sim (WebAssembly)

Status: clean-room specification, written for an implementer who has not seen the existing layer.
Revision basis: GPGPU-Sim commit c3eeb6d, Numba 0.68.1, and the lab runtime as it stands on 2026-12-14.

## 0. Conventions

Source abbreviations used in citations:

- **N:** `numba-0.68.1/numba/cuda/`. For example, `N:cudadrv/drvapi.py:118` is line 118 of that file.
- **G:** GPGPU-Sim at c3eeb6d, from its repository root. For example, `G:src/cuda-sim/cuda-sim.cc:2242`.
- **L:** `<earlier folder of this runtime>/`. For example, `L:src/numba-runtime.py:404`.
- **PTX:** the public PTX ISA reference, cited by instruction name.

Other conventions:

- "The layer" is the component this document specifies. It is built as `libcuda.so` (a WebAssembly side module loaded by Pyodide) and linked together with the GPGPU-Sim simulator sources.
- Every item marked **OPEN (O-n)** is something the allowed sources do not determine. Each one carries a recommendation, and the implementer must choose and document a decision. The OPEN items are summarised in section 10.
- "Returns X" means the function's `int` result code is X. All codes are listed in section 2.1.
- The target is wasm32. `size_t`, pointers, `unsigned` and `int` are all 32-bit. `CUdeviceptr` is declared by Numba as `c_size_t` (`N:cudadrv/drvapi.py:9`), so it is also 32-bit here.

---

## 1. ABI

### 1.1 Calling contract

1. **Signatures must match exactly.** Numba calls every symbol through ctypes, using the argument and result types declared in `N:cudadrv/drvapi.py:30-394`. Under Pyodide, calling a function through ctypes with a signature that differs from the definition is a WebAssembly trap ("indirect call signature mismatch"), not a recoverable error. So every exported function must have exactly the parameter count and parameter widths listed below.
   - In wasm32 every parameter listed is a 32-bit integer slot (i32). The exceptions are `float` and `double`, which do not occur in parameters, and 64-bit integers, which do not occur in driver parameters either. Kernel parameters are 64-bit, but they travel inside buffers, not as call arguments.
   - All functions return `int` (the result code), except `gpgpusim_printf_take` (section 1.3).
2. **Symbol lookup** (`N:cudadrv/driver.py:359-384`, `_find_api`):
   - For each name, Numba first tries the symbol with suffix `_v2`, then the plain name. (Per-thread-default-stream variants are only tried when Numba's `CUDA_PER_THREAD_DEFAULT_STREAM` config is on; the lab does not set it.)
   - `cuCtxGetDevice` and `cuCtxSynchronize` are always looked up by their plain names.
   - If a symbol is missing, Numba installs a stub that raises `CudaDriverError("Driver missing function: <name>")` when called. A missing symbol therefore only fails if Numba actually calls it.
   - **Requirement:** export every name in 1.2 under its plain name. Exporting `_v2` aliases is permitted but not required; if they exist they must have identical signatures.
3. **`cuIpcOpenMemHandle` is mandatory.** It must exist at initialisation, because `_initialize_extras` (`N:cudadrv/driver.py:264-283`) takes its address eagerly. It is called through Numba's `_extras` C shim, which passes the 64-byte handle by value. In the wasm32 C ABI a by-value struct is passed as a pointer to a copy, so the slot is one i32.
4. **Error handling.**
   - A nonzero return code becomes `CudaAPIError(code, msg)`. The message is derived from the code's name in `N:cudadrv/enums.py`.
   - `CUDA_ERROR_NOT_READY` (600) from `cuEventQuery` is treated as "not finished" rather than as an error (`N:cudadrv/driver.py:2326`, `Event.query`).
   - OOM (2) from `cuMemAlloc` triggers one retry after Numba flushes pending deallocations (`N:cudadrv/driver.py:846`, `_attempt_allocation`).
5. **Initialisation.** `cuInit(0)` is the first call (`N:cudadrv/driver.py:243`, `ensure_initialized`). The lab triggers it from `cuda.current_context()` during setup (`L:src/numba-runtime.py:853`).

### 1.2 Exported driver functions

Notation:

- `out` means the caller passes a pointer that the layer writes. `in` means read-only.
- `dptr` is `CUdeviceptr` (unsigned 32-bit integer in wasm32).
- `ctx`, `mod`, `func`, `stream`, `event` and `link` are opaque pointer handles (`N:cudadrv/drvapi.py:6-23`).
- `dev` is a device ordinal (`int`).
- "Line" is the declaring line in `N:cudadrv/drvapi.py`.
- "Behaviour" refers to the subsection of section 3 that specifies the function.

**Initialisation and device queries**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuInit` | unsigned flags (in) | 32 | 3.1 |
| `cuDriverGetVersion` | int* version (out) | 35 | 3.1 |
| `cuDeviceGetCount` | int* count (out) | 38 | 3.2 |
| `cuDeviceGet` | int* device (out), int ordinal | 41 | 3.2 |
| `cuDeviceGetName` | char* buffer (out), int length, dev | 44 | 3.2 |
| `cuDeviceGetAttribute` | int* value (out), int attribute, dev | 48 | 3.2 |
| `cuDeviceComputeCapability` | int* major (out), int* minor (out), dev | 53 | 3.2 |
| `cuDeviceGetUuid` | 16-byte buffer (out), dev | 393 | 3.2 |
| `cuDeviceCanAccessPeer` | int* result (out), dev, dev peer | 389 | 3.9 |

**Primary contexts**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuDevicePrimaryCtxGetState` | dev, unsigned* flags (out), int* active (out) | 60 | 3.3 |
| `cuDevicePrimaryCtxRelease` | dev | 64 | 3.3 |
| `cuDevicePrimaryCtxReset` | dev | 67 | 3.3 |
| `cuDevicePrimaryCtxRetain` | ctx* (out), dev | 70 | 3.3 |
| `cuDevicePrimaryCtxSetFlags` | dev, unsigned flags | 73 | 3.3 |

**Context stack**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuCtxCreate` | ctx* (out), unsigned flags, dev | 77 | 3.3 |
| `cuCtxGetDevice` | int* dev (out) | 80 | 3.3 |
| `cuCtxGetCurrent` | ctx* (out) | 83 | 3.3 |
| `cuCtxPushCurrent` | ctx | 86 | 3.3 |
| `cuCtxPopCurrent` | ctx* (out; may be NULL) | 89 | 3.3 |
| `cuCtxDestroy` | ctx | 92 | 3.3 |
| `cuCtxSynchronize` | (none) | 281 | 3.7 |
| `cuCtxEnablePeerAccess` | ctx peer, unsigned flags (Numba declares `c_int`) | 385 | 3.9 |

**Modules and functions**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuModuleLoadDataEx` | mod* (out), void* image, unsigned numOptions, int* options, void** optionValues | 98 | 3.4 |
| `cuModuleUnload` | mod | 102 | 3.4 |
| `cuModuleGetFunction` | func* (out), mod, char* name | 106 | 3.4 |
| `cuModuleGetGlobal` | dptr* (out, may be NULL), size_t* bytes (out, may be NULL), mod, char* name | 110 | 3.4 |
| `cuFuncSetCacheConfig` | func, unsigned config | 115 | 3.4 |
| `cuFuncGetAttribute` | int* value (out), int attribute, func | 326 | 3.4 |

**Memory: allocation**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuMemAlloc` | dptr* (out), size_t bytes | 118 | 3.5 |
| `cuMemAllocManaged` | dptr* (out; declared `c_void_p`), size_t, unsigned flags | 122 | 3.5 |
| `cuMemFree` | dptr | 161 | 3.5 |
| `cuMemGetInfo` | size_t* free (out), size_t* total (out) | 229 | 3.5 |
| `cuMemGetAddressRange` | dptr* base (out), size_t* size (out), dptr | 269 | 3.5 |
| `cuPointerGetAttribute` | void* data (out), unsigned attribute, dptr | 263 | 3.5 |

**Memory: set and copy**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuMemsetD8` | dptr, unsigned char value, size_t count | 125 | 3.5 |
| `cuMemsetD8Async` | dptr, unsigned char value, size_t count, stream | 129 | 3.5 |
| `cuMemcpyHtoD` | dptr dst, void* src, size_t | 134 | 3.5 |
| `cuMemcpyHtoDAsync` | dptr dst, void* src, size_t, stream | 138 | 3.5 |
| `cuMemcpyDtoD` | dptr dst, dptr src, size_t | 143 | 3.5 |
| `cuMemcpyDtoDAsync` | dptr dst, dptr src, size_t, stream | 147 | 3.5 |
| `cuMemcpyDtoH` | void* dst, dptr src, size_t | 153 | 3.5 |
| `cuMemcpyDtoHAsync` | void* dst, dptr src, size_t, stream | 157 | 3.5 |

**Memory: host-side**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuMemHostAlloc` | void** host (out; declared `c_void_p`), size_t, unsigned flags | 209 | 3.5 |
| `cuMemFreeHost` | void* | 212 | 3.5 |
| `cuMemHostRegister` | void*, size_t, unsigned flags | 217 | 3.5 |
| `cuMemHostUnregister` | void* | 220 | 3.5 |
| `cuMemHostGetDevicePointer` | dptr* (out), void* host, unsigned flags | 225 | 3.5 |
| `cuMemHostGetFlags` | unsigned* (out), void* host | 276 | 3.5 |

**Streams**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuStreamCreate` | stream* (out), unsigned flags | 164 | 3.7 |
| `cuStreamDestroy` | stream | 167 | 3.7 |
| `cuStreamSynchronize` | stream | 170 | 3.7 |
| `cuStreamAddCallback` | stream, callback function pointer, void* userData, unsigned flags | 177 | 3.7 |
| `cuStreamWaitEvent` | stream, event, unsigned flags | 257 | 3.7 |

**Launches**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuLaunchKernel` | func, unsigned gridX, gridY, gridZ, blockX, blockY, blockZ, unsigned sharedBytes, stream, void** params, void** extra | 189 | 3.6 |
| `cuLaunchCooperativeKernel` | func, the same six dimensions, unsigned sharedBytes, stream, void** params (no `extra`) | 201 | 3.6 |

**Events**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuEventCreate` | event* (out), unsigned flags | 233 | 3.7 |
| `cuEventDestroy` | event | 236 | 3.7 |
| `cuEventElapsedTime` | float* ms (out), event start, event end | 241 | 3.7 |
| `cuEventQuery` | event | 244 | 3.7 |
| `cuEventRecord` | event, stream | 248 | 3.7 |
| `cuEventSynchronize` | event | 251 | 3.7 |

**Occupancy**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuOccupancyMaxActiveBlocksPerMultiprocessor` | int* numBlocks (out), func, int blockSize (declared `c_size_t`), size_t dynSmem (declared `c_uint`) | 334 | 3.8 |
| `cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | as above, plus unsigned flags. **Numba declares only 4 arguments** (see O-1). | 344 | 3.8 |
| `cuOccupancyMaxPotentialBlockSize` | int* minGrid (out), int* blockSize (out), func, callback (returns size_t, takes int), size_t dynSmem, int blockSizeLimit | 354 | 3.8 |
| `cuOccupancyMaxPotentialBlockSizeWithFlags` | as above, plus unsigned flags | 364 | 3.8 |

**IPC**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuIpcGetMemHandle` | 64-byte handle (out), dptr | 370 | 3.10 |
| `cuIpcOpenMemHandle` | dptr* (out), 64-byte handle (by value), unsigned flags | 377 | 3.10 |
| `cuIpcCloseMemHandle` | dptr | 382 | 3.10 |

**Linker**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuLinkCreate` | unsigned numOptions, int* options, void** values, link* (out) | 286 | 3.10 |
| `cuLinkAddData` | link, int inputType, void* data, size_t, char* name, unsigned numOptions, int* options, void** values | 295 | 3.10 |
| `cuLinkAddFile` | link, int inputType, char* path, unsigned numOptions, int* options, void** values | 305 | 3.10 |
| `cuLinkComplete` | link, void** cubin (out), size_t* size (out) | 311 | 3.10 |
| `cuLinkDestroy` | link | 316 | 3.10 |

**Profiler**

| Symbol | Parameters in order | Line | Behaviour |
|---|---|---|---|
| `cuProfilerStart` | (none) | 319 | 3.10 |
| `cuProfilerStop` | (none) | 322 | 3.10 |

Notes on the tables:

- **Stream callback type** (`N:cudadrv/drvapi.py:26-27`): the callback returns nothing and takes `(stream, int status, void* userData)`. Numba's userData is a Python object pointer. Numba's `_stream_callback` drops one reference to it (`N:cudadrv/driver.py:2287`), so the layer must call the callback **exactly once**.
- **Occupancy callback** (`N:cudadrv/drvapi.py`, `cu_occupancy_b2d_size`): takes `int blockSize` and returns `size_t` bytes. It may be NULL. Numba passes `0` when the user gives none (`N:cudadrv/driver.py:1303-1335`).
- **O-1 (OPEN): arity of `cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags`.**
  - In the ctypes path, Numba calls this symbol with 4 arguments and drops the flags (`N:cudadrv/driver.py:1290-1298`). The conventional C function has 5. Under wasm a 5-parameter definition called with 4 arguments traps.
  - Numba only calls it when `flags` is truthy. Neither Numba's dispatcher nor the lab passes flags (`N:dispatcher.py:280-300` calls without flags).
  - Recommendation: define it with 5 parameters, behaving like the non-flags variant and ignoring the flags. Accept that the Numba path which passes flags would trap. Alternatively, a 4-parameter definition matches Numba exactly but differs from the public API. The implementer must choose.

### 1.3 Lab helper functions (`gpgpusim_*`)

These are exported from the same library and called by the lab through ctypes.

| Symbol | C signature (my notation) | Caller |
|---|---|---|
| `gpgpusim_printf_take` | returns `const char*`; no parameters | `L:src/numba-runtime.py:604-614` |
| `gpgpusim_set_device_uuid` | `int (int slot, const void* bytes16)` | `L:src/numba-runtime.py:738-745` |
| `gpgpusim_set_visible_devices` | `int (int count, int first, int second, unsigned links)` | `L:src/numba-runtime.py:746-758` |

**`gpgpusim_printf_take`**

- Returns a NUL-terminated buffer holding all device-printf output produced since the previous call, in production order, then empties the buffer.
- When nothing is pending, it returns either NULL or a pointer to an empty string. The lab treats both as "no output".
- The returned memory must stay valid until the next call of this function. A layer-owned buffer that is swapped or cleared on the next call is sufficient.
- The text must be valid UTF-8 or the lab substitutes replacement characters (`L:src/numba-runtime.py:614`).
- It is called after every launch, whether or not the launch succeeded (`finally` block, `L:src/numba-runtime.py:607-614`).

**`gpgpusim_set_device_uuid(slot, bytes)`**

- Sets the 16-byte UUID that `cuDeviceGetUuid` reports for **physical slot** `slot` (0 or 1).
- The bytes are the hex digits of a UUID string `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` with `GPU-` and the dashes removed (`L:src/numba-runtime.py:741-743`).
- Returns 0 on success and nonzero for a slot outside {0,1}.
- The lab calls it for each slot in order, only when the UUID list changed.

**`gpgpusim_set_visible_devices(count, first, second, links)`**

- Defines the ordinal-to-slot mapping:
  - `count` is 0, 1 or 2.
  - If `count` ≥ 1, ordinal 0 is slot `first`.
  - If `count` = 2, ordinal 1 is slot `second`.
- The lab always passes `first, second = (visible + (0,1))[:2]` (`L:src/numba-runtime.py:755`). So with `count` < 2 the unused arguments still carry values from {0,1}.
- Return nonzero (reject) if `count` is outside 0..2, if any used slot is outside {0,1}, or if `count` = 2 and `first` = `second`. Return 0 otherwise. The lab maps nonzero to "Expected distinct simulated device indices 0 and 1." (`L:src/numba-runtime.py:756-757`).
- **`links`** is the peer-link bitmask. Bit `(to*2 + source)` set means "`to` can access `source`" (`L:src/numba-runtime.py:749-753`). The lab only sets bits when `count` = 2 and computes them over the pairs (0,1) and (1,0).
  - **O-2 (OPEN):** whether `to`/`source` here are visible ordinals or physical slots. Under the lab's transport model they are indices into the device pair (`L:src/peer-transport.mjs:22`). Recommendation: interpret them as **ordinals**, which is consistent with the loop's ordinal-pair iteration.
- **Repeated calls.** It is called on every run, including runs where nothing changed (`L:src/numba-runtime.py:754-756`).
  - Calling it with the mapping already in force must change nothing: contexts, allocations and peer state survive.
  - When the mapping changes, the lab first calls `cuda.close()` and clears Numba's device cache (`L:src/numba-runtime.py:732-735`). On a change, the layer should still reset per-ordinal peer-access state and treat devices as freshly enumerated.
  - The `links` value replaces the previous one in either case.
- **Default before any call:** count 1, ordinal 0 = slot 0, no links. This matches the lab's initial `_visible_devices = (0,)` (`L:src/numba-runtime.py:726`). Setup calls `cuda.current_context()` before any configuration (`L:src/numba-runtime.py:853`), so device 0 must work without this call.
- Count 0 is legal: afterwards `cuDeviceGetCount` reports 0 (see 3.2).

### 1.4 Symbols the simulator sources need, which the old `libcuda/` directory supplied

GPGPU-Sim's `src/` tree includes `../../libcuda/gpgpu_context.h` in many files (for example `G:src/cuda-sim/memory.cc:30` and `G:src/gpgpu-sim/gpu-sim.cc:61`). The layer must supply a header at that relative path, or an include path that resolves it, plus the definitions below. The list was derived only from usage in `G:src/`, by grepping members accessed on `gpgpu_ctx->`/`ctx->` and from undefined references.

**Class `gpgpu_context`.** A single instance, owned by the layer.

- **Data members (all public)** used in `src/`:
  - `the_gpgpusim`: a `GPGPUsim_ctx*` (`G:src/gpgpusim_entrypoint.h`).
  - `func_sim`: a `cuda_sim*` (`G:src/cuda-sim/cuda-sim.h`).
  - `device_runtime`: a `cuda_device_runtime*` (`G:src/cuda-sim/cuda_device_runtime.h`).
  - `ptx_parser`: a `ptx_recognizer*` (`G:src/cuda-sim/ptx_parser.h`).
  - `ptxinfo`: a `ptxinfo_data*` (`G:src/cuda-sim/ptx_loader.h`).
  - `stats`: a `ptx_stats*` (`G:src/cuda-sim/ptx-stats.h`).
  - `g_filename`: `char*`.
  - `g_global_allfiles_symbol_table`: `symbol_table*`, initially NULL (tested at `G:src/cuda-sim/ptx_parser.cc:104`).
  - `s_g_pc_to_insn`: a `std::vector<ptx_instruction*>`.
  - `requested_synchronize`, `debug_tensorcore`: `bool`, initially false.
  - Unsigned counters, all initially 0 (or 1 where the original semantics need non-zero first IDs; O-3): `sm_next_access_uid`, `warp_inst_sm_next_uid`, `operand_info_sm_next_uid`, `kernel_info_m_next_uid`, `g_num_ptx_inst_uid`, `g_ptx_cta_info_uid`, `symbol_sm_next_uid`, `function_info_sm_next_uid`.
- **Constructor.** Must create, in this order, objects whose constructors take the context pointer:
  1. `GPGPUsim_ctx` (stored in `the_gpgpusim`);
  2. `ptxinfo_data`;
  3. `ptx_recognizer`;
  4. `cuda_sim`;
  5. `cuda_device_runtime`;
  6. `ptx_stats`.
  
  The constructor signatures are in the headers just cited.
- **Member functions declared by the header but defined in `src/`.** The header must declare these with the signatures the definitions use:
  - `ptx_reg_options`, `print_ptx_file` (`G:src/cuda-sim/ptx_loader.cc:84`), `init_parser` (`G:src/cuda-sim/ptx_parser.cc:102`).
  - `gpgpu_ptx_sim_load_ptx_from_string` (`G:src/cuda-sim/ptx_loader.cc:169`), `gpgpu_ptx_sim_load_ptx_from_filename` (`:205`).
  - `print_simulation_time`, `synchronize`, `synchronize_check`, `exit_simulation`.
  - `gpgpu_ptx_sim_init_perf` (`G:src/gpgpusim_entrypoint.cc:329`), `start_sim_thread` (`:373`), `gpgpu_opencl_ptx_sim_main_perf` (`:420`).
  - `pc_to_instruction`, `ptx_fetch_inst`, `translate_pc_to_ptxlineno`.
  
  Find each by grepping `gpgpu_context::` in `G:src/`.
- **Required includes.** The header must include, or otherwise make complete, `gpgpu_sim` (`G:src/gpgpu-sim/gpu-sim.h`) and `ptx_instruction` (`G:src/cuda-sim/ptx_ir.h`) **before** `G:src/cuda-sim/cuda_device_runtime.h`.
  - `cuda_device_runtime.h` names `ptx_instruction` without declaring it (`G:src/cuda-sim/cuda_device_runtime.h:54-60`).
  - `G:src/cuda-sim/memory.cc:99` and `G:src/cuda-sim/ptx_ir.cc:1144` dereference `gpgpu_sim` while including only this header for it.
  
  This was established by a probe compile against a self-written header (section 8).

**Free functions and data.**

- `gpgpu_context* GPGPU_Context()`: returns the singleton, created on first use.
- `void register_ptx_function(const char* name, function_info* impl)`: called from `G:src/cuda-sim/ptx_ir.cc:229-275` (`add_function_decl`) for each function the parser sees. The layer can record the mapping (name to `function_info`) or do nothing; kernels are found via the symbol table (3.4).
- `void ptxinfo_data::ptxinfo_addinfo()`: declared in `G:src/cuda-sim/ptx_loader.h`, referenced by the ptxinfo grammar, and undefined in `src/`. The layer must define it. It is never reached, because no ptxas output is parsed (3.4), so an empty body is enough.
- `pinned_memory` and `pinned_memory_size`: two global maps declared `extern` in `G:src/` (grep `pinned_memory`). They must be defined, as maps from a host pointer to a host pointer and from a host pointer to a size respectively; nothing in `src/` depends on their contents.
- The build-string symbol from the generated `detailed_version` file (`G:gpgpusim_gen_build_string.cmake`). The build supplies it (section 7).

---

## 2. Enumerations and constants

All values come from `N:cudadrv/enums.py` unless otherwise stated. The layer must use these numeric values.

### 2.1 Result codes (`N:cudadrv/enums.py:11-104`)

The layer must be able to return:

| Name | Value |
|---|---|
| SUCCESS | 0 |
| INVALID_VALUE | 1 |
| OUT_OF_MEMORY | 2 |
| NOT_INITIALIZED | 3 |
| DEINITIALIZED | 4 |
| NO_DEVICE | 100 |
| INVALID_DEVICE | 101 |
| INVALID_IMAGE | 200 |
| INVALID_CONTEXT | 201 |
| CONTEXT_ALREADY_CURRENT | 202 |
| NO_BINARY_FOR_GPU | 209 |
| PEER_ACCESS_UNSUPPORTED | 217 |
| INVALID_PTX | 218 |
| INVALID_HANDLE | 400 |
| NOT_FOUND | 500 |
| NOT_READY | 600 |
| LAUNCH_FAILED | 719 (see note) |
| LAUNCH_OUT_OF_RESOURCES | 701 |
| PEER_ACCESS_ALREADY_ENABLED | 704 |
| PEER_ACCESS_NOT_ENABLED | 705 |
| PRIMARY_CONTEXT_ACTIVE | 708 |
| CONTEXT_IS_DESTROYED | 709 |
| HOST_MEMORY_ALREADY_REGISTERED | 712 |
| HOST_MEMORY_NOT_REGISTERED | 713 |
| COOPERATIVE_LAUNCH_TOO_LARGE | 720 |
| NOT_PERMITTED | 800 |
| NOT_SUPPORTED | 801 |
| UNKNOWN | 999 |

Note on LAUNCH_FAILED: `enums.py` assigns the name `CUDA_ERROR_LAUNCH_FAILED` twice, first 700 and later 719. Python keeps the later value, so Numba names 719 "LAUNCH_FAILED". 700 is the conventional "illegal address" code. Recommendation: use 719 for a kernel that faults in simulation.

The lab attaches learner hints to 720, 217, 704 and 705 (`L:src/numba-runtime.py:521-527`). Those four codes must be returned in exactly the situations described in 3.6 and 3.9.

### 2.2 Other constants

**Function cache configuration** (`N:cudadrv/enums.py:109-115`): PREFER_NONE 0, PREFER_SHARED 1, PREFER_L1 2, PREFER_EQUAL 3.

**Context flags** (`:121-143`):

| Name | Value |
|---|---|
| SCHED_AUTO | 0 |
| SPIN | 1 |
| YIELD | 2 |
| BLOCKING_SYNC | 4 |
| SCHED_MASK | 7 |
| MAP_HOST | 0x08 |
| LMEM_RESIZE_TO_MAX | 0x10 |
| COREDUMP_ENABLE | 0x20 |
| USER_COREDUMP_ENABLE | 0x40 |
| SYNC_MEMOPS | 0x80 |
| FLAGS_MASK | 0xff |

**Host allocation flags:** PORTABLE 1, DEVICEMAP 2, WRITECOMBINED 4.

**Host registration flags:** PORTABLE 1, DEVICEMAP 2, IOMEMORY 4, READ_ONLY 8.

**Managed-memory attach flags:** GLOBAL 1, HOST 2, SINGLE 4.

**Event flags:** DEFAULT 0, BLOCKING_SYNC 1, DISABLE_TIMING 2, INTERPROCESS 4.

**Pointer attributes** (`:230-275`):

| Name | Value |
|---|---|
| CONTEXT | 1 |
| MEMORY_TYPE | 2 |
| DEVICE_POINTER | 3 |
| HOST_POINTER | 4 |
| P2P_TOKENS | 5 |
| SYNC_MEMOPS | 6 |
| BUFFER_ID | 7 |
| IS_MANAGED | 8 |
| DEVICE_ORDINAL | 9 |
| IS_LEGACY_CUDA_IPC_CAPABLE | 10 |
| RANGE_START_ADDR | 11 |
| RANGE_SIZE | 12 |
| MAPPED | 13 |
| ALLOWED_HANDLE_TYPES | 14 |
| IS_GPU_DIRECT_RDMA_CAPABLE | 15 |
| ACCESS_FLAGS | 16 |
| MEMPOOL_HANDLE | 17 |
| MAPPING_SIZE | 18 |
| MAPPING_BASE_ADDR | 19 |
| MEMORY_BLOCK_ID | 20 |

**Memory types:** HOST 1, DEVICE 2, ARRAY 3, UNIFIED 4.

**JIT input types** (`:294-312`): CUBIN 0, PTX 1, FATBINARY 2, OBJECT 3, LIBRARY 4, NUM_INPUT_TYPES 6.

**JIT options** (`:320-413`):

| Name | Value |
|---|---|
| MAX_REGISTERS | 0 |
| THREADS_PER_BLOCK | 1 |
| WALL_TIME | 2 |
| INFO_LOG_BUFFER | 3 |
| INFO_LOG_BUFFER_SIZE_BYTES | 4 |
| ERROR_LOG_BUFFER | 5 |
| ERROR_LOG_BUFFER_SIZE_BYTES | 6 |
| OPTIMIZATION_LEVEL | 7 |
| TARGET_FROM_CUCONTEXT | 8 |
| TARGET | 9 |
| FALLBACK_STRATEGY | 10 |
| GENERATE_DEBUG_INFO | 11 |
| LOG_VERBOSE | 12 |
| GENERATE_LINE_INFO | 13 |
| CACHE_MODE | 14 |

**Function attributes** (`:421-510`):

| Name | Value |
|---|---|
| MAX_THREADS_PER_BLOCK | 0 |
| SHARED_SIZE_BYTES | 1 |
| CONST_SIZE_BYTES | 2 |
| LOCAL_SIZE_BYTES | 3 |
| NUM_REGS | 4 |
| PTX_VERSION | 5 |
| BINARY_VERSION | 6 |
| CACHE_MODE_CA | 7 |
| MAX_DYNAMIC_SHARED_SIZE_BYTES | 8 |
| PREFERRED_SHARED_MEMORY_CARVEOUT | 9 |
| CLUSTER_SIZE_MUST_BE_SET | 10 |
| REQUIRED_CLUSTER_WIDTH | 11 |
| REQUIRED_CLUSTER_HEIGHT | 12 |
| REQUIRED_CLUSTER_DEPTH | 13 |
| NON_PORTABLE_CLUSTER_SIZE_ALLOWED | 14 |
| CLUSTER_SCHEDULING_POLICY_PREFERENCE | 15 |

**Stream handles with special meaning** (`N:cudadrv/drvapi.py`): DEFAULT (NULL) 0, LEGACY 1, PER_THREAD 2. The layer must accept all three as valid streams.

**Device attributes** (`N:cudadrv/enums.py:515-607`). Values 1 to 97 with gaps at 44 and 92-94. The ones the layer gives meaningful values are listed in 3.2. The full numbering is in that file; the implementer must use it verbatim.

**Simulator constants:**

- `GLOBAL_HEAP_START` = 0xC0000000 (`G:src/abstract_hardware_model.h:794`). The base of global-memory addresses in GPGPU-Sim.
- The lab assumes device *d*'s memory starts at 0xC0000000 + *d*·0x20000000 (`L:src/numba-runtime.py:404-410`, `pointer_device`), where *d* is the **physical slot**. Pointers returned by `cuMemAlloc` on slot *d* must lie in [0xC0000000 + d·0x20000000, 0xC0000000 + (d+1)·0x20000000).

---

## 3. Observable behaviour

### 3.1 Initialisation and versions

**`cuInit(flags)`**

- Flags other than 0 return INVALID_VALUE.
- The first call:
  1. creates the `gpgpu_context` singleton;
  2. calls `gpgpu_ptx_sim_init_perf()` on it (section 4.1);
  3. sets up the two device slots (3.2);
  4. returns SUCCESS.
- Later calls return SUCCESS and do nothing.
- Any other function called before `cuInit` returns NOT_INITIALIZED (3). This does not apply to the `gpgpusim_*` helpers, `cuDriverGetVersion`, or the `gpgpusim_set_*` calls, which only store state.

**`cuDriverGetVersion(int*)`**

- Writes the version integer (major·1000 + minor·10).
- The worker replaces the reported value with 11080 or 12020 when the program asks for one (`L:src/numba-runtime.py:461-464`; `L:src/run-worker.mjs`, `driverVersion`), so the library's own value is only seen otherwise.
- **O-4 (OPEN):** the library default. Recommendation: 12020, matching the higher of the two values the lab offers.
- A NULL pointer returns INVALID_VALUE.

### 3.2 Devices

**Model.**

- There are two physical slots, 0 and 1. Each is a complete simulated device of the same configuration (from `gpgpusim.config`, 3.2.2).
- Each has its own memory pool (3.5), its own primary context (3.3), and a UUID.
- Visible ordinals map to slots through `gpgpusim_set_visible_devices` (1.3).

**Device handles.** The device value written by `cuDeviceGet(out, ordinal)` is the ordinal itself (Numba uses the integer as an identifier; `N:cudadrv/driver.py`, `Device.__init__`). For an ordinal outside [0, count) it returns INVALID_DEVICE. Every function taking `dev` validates it the same way.

**`cuDeviceGetCount`.**

- Writes the visible count, which may be 0.
- **O-5 (OPEN):** whether `cuInit` should return NO_DEVICE when the count is 0.
  - With count 0 the lab replaces `cuda.is_available` itself.
  - The lab still calls `cuda.close()` and clears devices, but does not call `cuda.current_context()` when `visible` is empty (`L:src/numba-runtime.py:758-759`).
  - Recommendation: `cuInit` keeps returning SUCCESS, and `cuDeviceGetCount` returns 0.
  - Acceptance test T-3 checks `cuda.is_available()` is False and the count is 0 (`L:tests/numba-docs.test.mjs`).

**`cuDeviceGetName(buf, len, dev)`.**

- Writes a NUL-terminated name, truncated to `len - 1` bytes. Numba passes `len` = 128.
- **O-6 (OPEN):** the exact name string. The allowed sources do not prescribe one; `L:tests/device-config.test.mjs` and `L:src/device-config.mjs` describe the lab's device inventory. Recommendation: a fixed ASCII name containing "GPGPU-Sim", the same for both slots.

**`cuDeviceComputeCapability`** and attributes 75/76: (major, minor) = (`gpgpu_sim::compute_capability_major()`, `compute_capability_minor()`) from the config (`G:src/gpgpu-sim/gpu-sim.h`). For SM80_A100 that is 8.0 (`G:configs/tested-cfgs/SM80_A100/gpgpusim.config`, `-gpgpu_compute_capability_major/minor`). The value must be at least 6.0, because the cooperative-groups examples need it (`N:tests/doc_examples/test_cg.py`). Numba's minimum is 3.5.

**`cuDeviceGetUuid(out16, dev)`.**

- Writes the 16 bytes of the slot that ordinal `dev` maps to.
- Defaults before any `gpgpusim_set_device_uuid` call:
  - must be distinct for the two slots;
  - must be stable across calls and runs within the process.
  - **O-7 (OPEN):** the default byte pattern. Recommendation: a fixed constant per slot that differs in the last byte.
- Numba formats the UUID as `GPU-` followed by groups of 4, 2, 2, 2 and 6 bytes in lowercase hex (`N:cudadrv/driver.py`, `Device.uuid`).

**`cuDeviceGetAttribute(out, attr, dev)`.**

- Unknown attribute numbers (outside the enum) return INVALID_VALUE.
- Known but unmodelled attributes return SUCCESS with value 0.
- The value table below uses these abbreviations:
  - "cfg" means read from the live `gpgpu_sim` object, whose class and accessor are given (`G:src/gpgpu-sim/gpu-sim.h`, `G:src/gpgpu-sim/gpu-sim.cc`).
  - "fixed" means a constant justified in the "Source" column.

| Attribute (number) | Value | Source |
|---|---|---|
| MAX_THREADS_PER_BLOCK (1) | 1024 | lab launch limit, `L:src/numba-runtime.py:400` |
| MAX_BLOCK_DIM_X/Y/Z (2,3,4) | 1024, 1024, 64 | fixed; the public limits for CC ≥ 2.0 |
| MAX_GRID_DIM_X/Y/Z (5,6,7) | 2147483647, 65535, 65535 | fixed; public limits for CC ≥ 3.0 |
| MAX_SHARED_MEMORY_PER_BLOCK (8) | cfg `shared_mem_per_block()`; 49152 for SM80 | `-gpgpu_shmem_per_block` |
| TOTAL_CONSTANT_MEMORY (9) | 65536 | fixed; public value |
| WARP_SIZE (10) | cfg `wrp_size()`; 32 | config |
| MAX_REGISTERS_PER_BLOCK (12) | cfg `num_registers_per_block()`; 65536 | config |
| CLOCK_RATE (13), in kHz | cfg `shader_clock()`; 1410000 for SM80 | `-gpgpu_clock_domains 1410:1410:1410:1512` |
| MULTIPROCESSOR_COUNT (16) | cfg `get_config().num_shader()`; 108 for SM80 | `-gpgpu_n_clusters 108`, `-gpgpu_n_cores_per_cluster 1` |
| KERNEL_EXEC_TIMEOUT (17) | 0 | fixed |
| INTEGRATED (18) | 0 | fixed |
| CAN_MAP_HOST_MEMORY (19) | 0 | 3.5, mapped host memory unsupported |
| COMPUTE_MODE (20) | 0 (default) | fixed |
| CONCURRENT_KERNELS (31) | 0 | execution is serial, 3.7 |
| ECC_ENABLED (32) | 0 | fixed |
| PCI_BUS_ID (33) | see O-8 | |
| PCI_DEVICE_ID (34) | 0 | |
| TCC_DRIVER (35) | 0 | |
| MEMORY_CLOCK_RATE (36), in kHz | the 4th clock domain × 1000 = 1512000 for SM80 | config |
| GLOBAL_MEMORY_BUS_WIDTH (37), in bits | `-gpgpu_n_mem` × `-gpgpu_dram_buswidth` × 8 = 40 × 16 × 8 = 5120 | config; O-9 |
| L2_CACHE_SIZE (38) | O-9 | |
| MAX_THREADS_PER_MULTI_PROCESSOR (39) | cfg `threads_per_core()`; 2048 | `-gpgpu_shader_core_pipeline 2048:32` |
| ASYNC_ENGINE_COUNT (40) | 0 | |
| UNIFIED_ADDRESSING (41) | 1 | pointers identify their device; see 3.5 |
| PCI_DOMAIN_ID (50) | 0 | |
| COMPUTE_CAPABILITY_MAJOR/MINOR (75,76) | cfg; 8 and 0 | config |
| STREAM_PRIORITIES_SUPPORTED (78) | 0 | |
| GLOBAL/LOCAL_L1_CACHE_SUPPORTED (79,80) | 1 | |
| MAX_SHARED_MEMORY_PER_MULTIPROCESSOR (81) | cfg `shared_mem_size()`; 167936 | `-gpgpu_shmem_size` |
| MAX_REGISTERS_PER_MULTIPROCESSOR (82) | cfg `num_registers_per_core()`; 65536 | config |
| MANAGED_MEMORY (83) | 1 in the WebAssembly build, 0 in the library for Linux | 3.5, O-33 |
| IS_MULTI_GPU_BOARD (84) | 0 | |
| SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO (87) | 2 | O-9 |
| PAGEABLE_MEMORY_ACCESS (88), CONCURRENT_MANAGED_ACCESS (89) | 0 | |
| COMPUTE_PREEMPTION_SUPPORTED (90) | 0 | |
| COOPERATIVE_LAUNCH (95) | 1 | 3.6 |
| COOPERATIVE_MULTI_DEVICE_LAUNCH (96) | 0 | |
| MAX_SHARED_MEMORY_PER_BLOCK_OPTIN (97) | same as attribute 81 minus 1024 reserved, or same as attribute 8; O-9 | |

- **O-8 (OPEN): PCI bus ID.** `get_device_identity` reads attributes 50, 33 and 34 (`N:cudadrv/driver.py:618`). The two slots should differ so that identities are distinct. Recommendation: bus = slot + 1, domain 0, device 0.
- **O-9 (OPEN):** values for L2 size, the precision ratio, the opt-in shared memory value, and whether bus width should come from the config. Recommendation: L2 = `-gpgpu_n_mem` × `-gpgpu_n_sub_partition_per_mchannel` × the L2 bank size parsed from `-gpgpu_cache:dl2`, or 0; ratio 2; opt-in equal to attribute 8.
- **Shipped configuration.** The values marked SM80 above come from `G:configs/tested-cfgs/SM80_A100/gpgpusim.config`. **O-10 (OPEN):** the `gpgpusim.config` actually shipped in `/sim` is outside my allowed sources (`L:src/wasm-compiler.mjs`, `loadToolchain`, writes it). The layer must read every value through the accessors named, never hard-code SM80 numbers. The acceptance tests in section 9 use the SM80 values and must be re-baselined if the shipped config differs.
- **CC caveat.** The lab's `device-config.mjs` may present a different nominal device to learners (`L:src/device-config.mjs`). The driver reports what the simulator config says.

**`cuDeviceCanAccessPeer(out, dev, peer)`:** see 3.9.

### 3.3 Contexts

**Model.**

- Each slot has exactly one primary context, which is a layer object. It holds:
  - its slot;
  - a retain count;
  - flags;
  - an "active" flag (true while the retain count is above 0);
  - its own allocation list (3.5) and module list (3.4);
  - its set of enabled peers (3.9).
- Non-primary contexts created by `cuCtxCreate` are allowed and hold the same fields.
- There is one context stack per process (the lab is single-threaded). Its top is the current context.

**Primary-context functions.**

- `cuDevicePrimaryCtxRetain(out, dev)`: increments the count, activates the context, and writes its handle. The handle for a slot's primary context must stay the same across retain/release cycles (Numba compares handles; `N:cudadrv/driver.py:659`).
- `cuDevicePrimaryCtxRelease(dev)`:
  - Decrements the count.
  - If the count was already 0, returns INVALID_CONTEXT.
  - When the count reaches 0, the context becomes inactive and its resources are released as for a reset.
  - **O-11 (OPEN):** whether a release to zero frees resources. Recommendation: yes, mirroring a reset.
- `cuDevicePrimaryCtxReset(dev)`:
  - Frees every allocation and module the context owns, clears its peer set, sets the count to 0 and the context to inactive, and removes it from the stack wherever it appears.
  - Returns SUCCESS even if the context was inactive.
  - Numba calls this from `Device.reset` (`N:cudadrv/driver.py:687`), which `cuda.close()` reaches.
- `cuDevicePrimaryCtxGetState(dev, flags, active)`: writes the stored flags and 1 or 0.
- `cuDevicePrimaryCtxSetFlags(dev, flags)`: stores the flags. If the context is active, returns PRIMARY_CONTEXT_ACTIVE (708). Unknown flag bits (outside 0xff) return INVALID_VALUE.

**Stack functions.**

- `cuCtxGetCurrent(out)`: writes the top of the stack, or NULL. Always SUCCESS once initialised.
- `cuCtxGetDevice(out)`: writes the **ordinal** of the current context's device. Returns INVALID_CONTEXT if the stack is empty.
  - **O-12 (OPEN):** reporting when a context's slot is no longer visible after a remap. The lab closes everything before remapping, so this should not occur. Recommendation: return INVALID_CONTEXT.
- `cuCtxPushCurrent(ctx)`: pushes. A NULL or unknown handle returns INVALID_CONTEXT; a destroyed one returns CONTEXT_IS_DESTROYED (709) if it is still known.
- `cuCtxPopCurrent(out)`: pops and writes the popped handle if `out` is non-NULL. An empty stack returns INVALID_CONTEXT.
  - Numba's `pop_active_context` pops until `cuCtxGetCurrent` reports NULL (`N:cudadrv/driver.py:442`; `N:cudadrv/devices.py:191-237`). Pops must therefore eventually empty the stack.
- `cuCtxCreate(out, flags, dev)`: creates a new non-primary context with its own resources, pushes it, and writes it.
- `cuCtxDestroy(ctx)`: frees the context's resources and removes every occurrence from the stack. Destroying a primary context returns INVALID_CONTEXT. Unknown handles return INVALID_CONTEXT.

**Operations requiring a current context.**

- Module loading, `cuMemAlloc`, host-to-device and device-to-host copies, memset, `cuMemGetInfo`, launches, stream/event creation, and `cuCtxSynchronize` all return INVALID_CONTEXT when the stack is empty or the top is an inactive primary context.
- The device they act on is the current context's slot. The exceptions:
  - copies and memsets act on the slots their pointers belong to (3.5);
  - launches use the function's module's context (3.6).

### 3.4 Modules and functions

**`cuModuleLoadDataEx(out, image, n, options, values)`**

- **Image.**
  - `image` is NUL-terminated PTX text. The lab's `get_cubin` returns the PTX plus a NUL (`L:src/numba-runtime.py:389-391`), and Numba hands those bytes to this function (`N:cudadrv/driver.py:1543`, `load_module_image_ctypes`).
  - The lab has already rewritten the PTX so each function has at most one `ret` and vector stores use only registers (`L:src/numba-runtime.py:331-386`). The layer does not need to do that.
  - If the image does not start, after optional whitespace and comments, with PTX directives (`.version`/`.target`), return INVALID_IMAGE (200). Do not attempt cubin or fatbin.
- **Options.**
  - Numba passes INFO_LOG_BUFFER (3), INFO_LOG_BUFFER_SIZE_BYTES (4), ERROR_LOG_BUFFER (5), ERROR_LOG_BUFFER_SIZE_BYTES (6) and LOG_VERBOSE (12).
  - Each value in `values[i]` is either a pointer (for buffers) or an integer cast to a pointer (for sizes and flags) (`N:cudadrv/driver.py:1543-1580`).
  - The layer must:
    - write a NUL-terminated (possibly empty) string into each log buffer, within its size;
    - write the number of bytes used back into the size slot (`values[i]` for options 4 and 6 is updated in place, as an integer);
    - ignore unknown option numbers.
  - On failure Numba reports the error-log text.
- **Parsing.** Load the PTX with the parser (4.2) into a fresh, isolated symbol table.
  - Successful load: create a module object owned by the current context, initialise its statics (4.3), and return SUCCESS.
  - PTX syntax errors: the parser calls `abort()` (`G:src/cuda-sim/ptx_parser.cc:141-146`). **O-13 (OPEN):** returning INVALID_PTX (218) with the message in the error log needs a simulator change, or a pre-validation pass, so that the parser no longer aborts. Recommendation: accept the abort for c3eeb6d (the worker reports "GPGPU-Sim stopped…" and restarts; `L:src/run-worker.mjs:90`), and document INVALID_PTX as the intended code.
- **Kernel resource info.** After parsing, call `function_info::set_kernel_info` for every entry function (see 4.2). This is mandatory, because `get_kernel_info` asserts that it has been set.

**`cuModuleUnload(mod)`:** removes the module from its context's list. Unknown or already-unloaded handles return INVALID_HANDLE. **O-14 (OPEN):** reclaiming parser memory and static-data address space after an unload. Recommendation: do not reclaim (static space is not charged to the 64 MiB budget; 3.5).

**`cuModuleGetFunction(out, mod, name)`**

- Finds a function in the module's symbol table by name (`symbol_table::lookup_function`, `G:src/cuda-sim/ptx_ir.h`) that is an entry point (`function_info::is_entry_point`).
- Absent or non-entry functions return NOT_FOUND (500). A bad module returns INVALID_HANDLE.
- The function handle must identify both the `function_info` and the owning module.

**`cuModuleGetGlobal(dptr, bytes, mod, name)`**

- Looks up a global, const or other statically allocated variable by name in the module's own table (`symbol_table::lookup`).
- Writes `symbol::get_address()` and `symbol::get_size_in_bytes()` (`G:src/cuda-sim/ptx_ir.h`). Either output pointer may be NULL.
- Absent names return NOT_FOUND.
- Numba uses this in debug mode for `<kernel>__errcode__` and the thread-index globals (`N:dispatcher.py`, `_Kernel` debug path).

**`cuFuncGetAttribute(out, attr, func)`**

| Attribute | Value |
|---|---|
| MAX_THREADS_PER_BLOCK (0) | 1024, or the `.maxntid` product if the PTX declares one |
| SHARED_SIZE_BYTES (1) | static shared usage of the function (the value passed to `set_kernel_info`) |
| CONST_SIZE_BYTES (2) | module const usage, as passed to `set_kernel_info` |
| LOCAL_SIZE_BYTES (3) | per-thread local usage, as passed to `set_kernel_info` |
| NUM_REGS (4) | register count, as passed to `set_kernel_info` |
| PTX_VERSION (5), BINARY_VERSION (6) | major·10 + minor of the PTX `.version` and `.target`; or 0 if unknown |
| others | 0 |

- Numba reads attributes 0 to 4 when it fetches a function (`N:cudadrv/driver.py:2472-2530`, `read_func_attr_all`).
- **O-15 (OPEN): the register count.** No ptxas runs in wasm. Recommendation: the number of distinct `.reg` declarations, capped at 255, or a fixed 32. The count feeds occupancy (3.8).

**`cuFuncSetCacheConfig(func, cfg)`:** accepts 0 to 3 and does nothing else. Other values return INVALID_VALUE.

### 3.5 Memory

**Device memory budget.**

- Each **slot** has a pool of 64 MiB (67108864 bytes) at its base 0xC0000000 + slot·0x20000000 (2.2).
- `cuMemAlloc(out, n)`:
  - rounds `n` up to a multiple of 256;
  - finds space with first-fit (or any policy that coalesces adjacent free ranges);
  - writes the address and returns SUCCESS;
  - returns OUT_OF_MEMORY (2) when no free range fits;
  - returns INVALID_VALUE for n = 0 (Numba never allocates zero bytes);
  - charges the slot of the current context.
- `cuMemGetInfo(free, total)`: total = 67108864. Free = total minus the sum of the rounded sizes of the live allocations on the current context's slot.
- `cuMemFree(p)`:
  - `p` must be the start address of a live allocation, else INVALID_VALUE.
  - **O-16 (OPEN):** the code when `p` was already released by a reset. Recommendation: SUCCESS, because Numba's deferred deallocations may run after `cuda.close()`.
  - Freed space coalesces with its neighbours.
- These budget rules are checked by `L:tests/numba-docs.test.mjs:105-141` (T-5 to T-7).
- **Do not use `gpgpu_t::gpu_malloc` for allocation.** It is a bump allocator that never frees (`G:src/cuda-sim/cuda-sim.cc:448`). Its start address is the shared heap base, not per slot. The layer keeps its own allocator and only uses the simulator's memory object for the bytes (4.4).

**Pointer to slot.** For any device pointer, slot = (p − 0xC0000000) / 0x20000000 (`L:src/numba-runtime.py:409`). A pointer is *valid for n bytes* if [p, p+n) lies inside one live allocation, or inside one static symbol of a live module (4.3).

**Copies and memset.**

| Function | Validity rule | Action |
|---|---|---|
| `cuMemcpyHtoD(dst, src, n)` and Async | dst valid for n | write n bytes |
| `cuMemcpyDtoH(dst, src, n)` and Async | src valid for n | read n bytes |
| `cuMemcpyDtoD(dst, src, n)` and Async | both valid for n | copy; if the slots differ, it is a peer copy (3.9) |
| `cuMemsetD8(dst, v, n)` and Async | dst valid for n | fill with v |

- n = 0 always succeeds.
- An invalid range returns INVALID_VALUE.
- Async variants first validate the stream handle (3.7), then behave identically and synchronously.
- How the bytes are moved is in 4.4.

**Pointer attributes.** `cuPointerGetAttribute(data, attr, p)`, for p inside a live allocation:

| Attribute | Written value |
|---|---|
| CONTEXT (1) | the owning context handle (pointer-sized) |
| MEMORY_TYPE (2) | 2 (DEVICE), as an unsigned int |
| DEVICE_POINTER (3) | p itself, as a `CUdeviceptr`. Numba's CUDA-array-interface path relies on this (`N:cudadrv/driver.py:2961`, `get_devptr_for_active_ctx`) |
| DEVICE_ORDINAL (9) | the ordinal currently mapped to p's slot, as an int; for managed memory, the ordinal mapped to the slot of the context that allocated it |
| RANGE_START_ADDR (11) | the allocation start, as a `CUdeviceptr` |
| RANGE_SIZE (12) | the allocation size (O-17), as a `size_t` |
| IS_MANAGED (8) | 1 for a block from `cuMemAllocManaged`, else 0 |
| MAPPED (13) | 0 |

- Other attributes return NOT_SUPPORTED.
- Pointers not in any allocation return INVALID_VALUE.

**`cuMemGetAddressRange(base, size, p)`:** writes the start and size of the allocation containing p (either output may be NULL). Not found returns NOT_FOUND. Numba uses this for IPC and array extents (`N:cudadrv/driver.py:2985-2998`). **O-17 (OPEN):** whether size is the requested or the 256-rounded size. Recommendation: the requested size.

**Host memory.**

- `cuMemHostAlloc(out, n, flags)`:
  - If DEVICEMAP (2) is set, returns NOT_SUPPORTED.
  - Otherwise allocates ordinary host memory (malloc), writes the pointer, remembers the flags, and returns SUCCESS.
  - n = 0 returns INVALID_VALUE.
- `cuMemFreeHost(p)`: frees memory from `cuMemHostAlloc`; unknown pointers return INVALID_VALUE.
- `cuMemHostRegister(p, n, flags)`:
  - DEVICEMAP returns NOT_SUPPORTED.
  - Otherwise records the range; re-registering an overlapping range returns HOST_MEMORY_ALREADY_REGISTERED (712).
- `cuMemHostUnregister(p)`: unknown returns HOST_MEMORY_NOT_REGISTERED (713).
- `cuMemHostGetFlags(out, p)`: writes the flags of a `cuMemHostAlloc` block; otherwise INVALID_VALUE.
- `cuMemHostGetDevicePointer`: returns NOT_SUPPORTED.
- `cuMemAllocManaged(out, n, flags)` (O-33):
  - flags other than GLOBAL (1) or HOST (2), or n = 0, return INVALID_VALUE; n over the pool size returns OUT_OF_MEMORY.
  - Takes the block (256-byte aligned, rounded up to 256 bytes, zeroed) from an arena of host memory of the pool size,
    allocated at the first call and kept to the end, and writes its address. The block is an allocation like any
    other: copies, fills, `cuMemFree`, the pointer attributes and `cuMemGetAddressRange` take it. A block that does
    not fit in what is free of the arena returns OUT_OF_MEMORY; a freed block goes back to it. The arena is not
    counted in any slot's pool.
  - The simulator treats an address as global memory when it is at or above GLOBAL_HEAP_START or below
    STATIC_ALLOC_LIMIT (`0x1F880000`, 2.2). Host addresses are below it, so the simulator's global memory holds a
    second copy of the arena at the same address. Taken at the first call, while the heap is small, the arena stays
    below the limit however much memory the program takes later. An arena that would end above the limit, or start
    below the modules' static data, returns OUT_OF_MEMORY, and a later call tries again; a module whose static data would
    reach the arena is refused with OUT_OF_MEMORY. The simulator's copy of a block is never freed, but a later block
    at the same address reuses it, so it holds at most the arena's size.
  - The two copies agree because every operation finishes in the call that makes it: before a launch the driver
    writes every managed block into the simulator, and after it reads every block back; a copy or fill does the same
    for the blocks it touches. A program sees one array, as on a GPU where the CPU uses managed memory only while
    no kernel runs.
  - In the library for Linux it returns NOT_SUPPORTED: host addresses there are far above the limit.
- Mapped memory stays unsupported: attribute 19 = 0, so Numba's mapped path fails cleanly.

### 3.6 Launches

**`cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shmem, stream, params, extra)`** proceeds in this order:

1. **Validate the handles.**
   - f must be a valid function handle (INVALID_HANDLE otherwise).
   - Its module's context must be the current context (INVALID_CONTEXT otherwise). Numba always launches in the owning context.
   - The stream must be valid (3.7).
2. **Validate the dimensions.**
   - All six dimensions must be ≥ 1 (INVALID_VALUE otherwise).
   - bx·by·bz must be ≤ 1024.
   - bx ≤ 1024, by ≤ 1024, bz ≤ 64.
   - gx ≤ 2147483647, gy and gz ≤ 65535.
   - Violations return INVALID_VALUE.
   - The lab also limits a launch to 2^20 threads before calling (`L:src/numba-runtime.py:617-621`), so the layer need not.
3. **Validate shared memory.** Static shared plus `shmem` must be ≤ the per-block limit (attribute 8); otherwise LAUNCH_OUT_OF_RESOURCES (701).
4. **Read the parameters.**
   - The parameter count k = `function_info::num_args()` (`G:src/cuda-sim/ptx_ir.h`).
   - The declared size of argument i = `function_info::get_arg(i)` → its `get_size_in_bytes()`.
   - `params[i]` points to the host bytes of argument i.
   - If `params` is NULL and k > 0: return INVALID_VALUE.
   - If `extra` is non-NULL and its first entry is not the end marker (0): return NOT_SUPPORTED. Numba always passes NULL (`N:dispatcher.py`, `_Kernel.launch`).
   - Kernel parameters from Numba are always 8 bytes for pointers and `intp`, because the lab patches the dispatcher's ctypes types to 64-bit (`L:src/numba-runtime.py:137`). The layer copies exactly the declared PTX size of each parameter from `params[i]`.
   - Arrays arrive as 5 + 2·ndim consecutive parameters (`N:dispatcher.py:200-480`, `_prepare_args`); the layer needs no knowledge of this.
5. **Launch** as in 4.5.
6. **Return.** SUCCESS, or LAUNCH_FAILED (719) if the simulation reports a fault (O-18).
   - **O-18 (OPEN): detecting a simulation fault.** The functional simulator asserts or aborts on most faults rather than returning a status. Recommendation: SUCCESS unless the layer itself detects an invalid state.

**`cuLaunchCooperativeKernel`** has the same arguments without `extra`. Additionally, if gx·gy·gz > 80, it returns COOPERATIVE_LAUNCH_TOO_LARGE (720) before running anything.

- The value 80 matches the lab's `COOPERATIVE_BLOCKS` cap (`L:src/numba-runtime.py:595-598`) and SM80_A100's `-gpgpu_occupancy_sm_number 80` (`G:configs/tested-cfgs/SM80_A100/gpgpusim.config`).
- **O-19 (OPEN): the source of the limit.** Recommendation: read it from the simulator config (the occupancy SM number) when one is available, else use 80. The lab's hint text says "at most 80" (`L:src/numba-runtime.py:522-523`).

**Grid synchronisation.**

- A kernel is cooperative if its PTX calls the device-runtime functions `cudaCGGetIntrinsicHandle` and `cudaCGSynchronize`. Numba declares them as taking i32 → i64 and (i64, i32) → i32 (`N:nvvmutils.py:137-148`; called from `N:cg.py`). The dispatcher detects them to choose a cooperative launch (`N:dispatcher.py:104`).
- The lab links against an empty `libcudadevrt.a` (`L:src/numba-runtime.py:847-852`), so these remain undefined external calls in the PTX.
- At c3eeb6d the simulator's `call` handling only special-cases `vprintf` and the CDP device-runtime functions (`G:src/cuda-sim/instructions.cc:2190-2212`, `call_impl`). Any other external call has no body.
- **Requirement:**
  - `cudaCGGetIntrinsicHandle` returns any nonzero 64-bit value (recommendation: 1).
  - `cudaCGSynchronize(handle, flags)` must act as a barrier across *all threads of all CTAs of the grid* and return 0.
- **O-20 (OPEN): the mechanism.** Implementing the barrier needs an extension to the BSD simulator sources. The functional simulator runs CTAs one after another to completion (`G:src/cuda-sim/cuda-sim.cc:2498-2620`, `gpgpu_cuda_ptx_sim_main_func`), so a grid-wide barrier cannot be satisfied by sequential CTA execution.
  - Recommended mechanism: in `call_impl`, recognise the two names.
  - In the main function, run all CTAs of a cooperative grid as resident at once. Make each CTA's warps step until all threads are at the barrier or exited, then release them all.
  - This is consistent with the 80-block residency cap.
  - The implementer owns this design. Section 9's T-11 and T-12 are the acceptance criteria.

**Device printf.**

- Numba lowers `print` in kernels to a `vprintf(format, argbuffer)` call (`N:printimpl.py`):
  - The format string may contain `%lld`, `%llu`, `%f`, `%s` and `%%`, plus literal text.
  - Arguments are packed in the buffer at 8-byte-aligned offsets. Integers are 64-bit, floats are promoted to `double`, and strings are 64-bit generic addresses of NUL-terminated global or const strings.
- The c3eeb6d implementation (`G:src/cuda-sim/cuda_device_printf.cc`) only handles `%u`, `%d` and `%f` and writes to the process stdout. Simulator stdout is not the program's output (the lab captures only Python's `sys.stdout`; `L:src/numba-runtime.py:817`), so it would be lost.
- **Requirement:**
  - Replace or extend the `vprintf` handler so that each call formats its output per C printf semantics for at least: `%d %i %u %x %ld %lld %lu %llu %f %e %g %s %c %%` with the `l`/`ll` length modifiers, width and precision.
  - Read each argument at the next offset aligned to its own size, where the size follows from the conversion and its length modifier: 4 bytes for `%d %i %u %x %c` without `l`/`ll`, 8 bytes for `ll` (and `l`, which is 64-bit on the device), `%f %e %g` (always `double`) and `%s` (64-bit address). Numba widens every integer to 64 bits and uses `ll` (`N:printimpl.py`), so its 8-byte packing is a special case of this rule. Clang-compiled CUDA C++ (section 12) packs with natural alignment, so a 4-byte `int` is followed directly by the next 4-byte argument.
  - Append the result to the layer's printf buffer, which `gpgpusim_printf_take` drains.
- **Ordering:** threads print in simulation order. Within a CTA that is warp order, lanes ascending. CTAs print in launch-index order. T-9 depends on thread 0 printing before thread 1.

### 3.7 Streams, events and synchronisation

All work is synchronous: every launch and copy completes before the call returns. So streams and events only need valid handles and the ordering semantics that follow trivially from synchronous execution.

**Streams.**

- `cuStreamCreate(out, flags)`: flags must be 0 or 1 (NON_BLOCKING), else INVALID_VALUE. Allocates a handle owned by the current context.
- `cuStreamDestroy(s)`: handles 0, 1 and 2 return INVALID_HANDLE. Unknown handles return INVALID_HANDLE.
- `cuStreamSynchronize(s)`: SUCCESS for valid handles. `cuCtxSynchronize()`: SUCCESS if there is a current context.
- `cuStreamAddCallback(s, cb, data, flags)`: flags ≠ 0 returns INVALID_VALUE. Otherwise invoke `cb(s, 0, data)` **once, before returning**, then return SUCCESS.
- `cuStreamWaitEvent(s, e, flags)`: flags must be 0. Valid handles give SUCCESS.

**Events.**

- `cuEventCreate(out, flags)`: flags must be a subset of 0x7 (INVALID_VALUE otherwise). Records whether timing is disabled (2).
- `cuEventRecord(e, s)`: stores a timestamp.
- `cuEventQuery(e)`: SUCCESS, never NOT_READY, because everything is complete.
- `cuEventSynchronize(e)`: SUCCESS.
- `cuEventElapsedTime(ms, a, b)`:
  - If either event has never been recorded, or has DISABLE_TIMING: return INVALID_HANDLE.
  - Otherwise write a non-negative float.
  - **O-21 (OPEN): the time source.** Recommendation: the host monotonic clock in milliseconds between the two records. The alternative is simulated cycles converted by the core clock (`gpgpu_sim::shader_clock()`).
- `cuEventDestroy(e)`: unknown returns INVALID_HANDLE.

Examples exercising these: `L:tests/numba-docs/cai_streams.py`, `ufunc_streams.py` and `launch_forms.py`.

### 3.8 Occupancy

The simulator's own limits formula is `max_cta(kernel_info, threads_per_cta, warp_size, n_thread_per_shader, gpgpu_shmem_size, gpgpu_shader_registers, max_cta_per_core)` (`G:src/cuda-sim/cuda-sim.cc:2457-2496`). It takes the minimum over:

- the thread limit (threads per SM / CTA threads, rounded up to warps);
- the shared-memory limit (SM shared / per-CTA shared);
- the register limit (SM registers / (registers per thread × padded CTA threads));
- the CTA limit per SM.

**`cuOccupancyMaxActiveBlocksPerMultiprocessor(out, f, blockSize, dynSmem)`**

- Computes the same minimum.
- Inputs:
  - the kernel's static shared memory plus `dynSmem` as per-CTA shared;
  - the kernel's register count (O-15);
  - `threads_per_core()`, `shared_mem_size()`, `num_registers_per_core()`, `max_cta_per_core()` and `wrp_size()` from the live `gpgpu_sim`.
- The `max_cta` function needs a `gpgpu_ptx_sim_info`, which can be built from the values passed to `set_kernel_info`.
- blockSize = 0 or blockSize > 1024 returns INVALID_VALUE.
- Writes the result, which may be 0 if the block does not fit.

**`cuOccupancyMaxPotentialBlockSize(minGrid, blockSize, f, cb, dynSmem, limit)`**

- Over block sizes from the warp size up to min(limit or 1024, 1024), in warp steps:
  - Per-block dynamic shared memory is `cb(size)` if `cb` is non-NULL, else `dynSmem`.
  - Pick the size maximising active threads per SM (blocks × size). On ties, pick the larger size.
- Writes that size, and minGrid = blocks per SM × MULTIPROCESSOR_COUNT.
- The WithFlags variants ignore the flags.

**Cooperative grid size.**

- Numba computes `max_cooperative_grid_blocks` = occupancy × attribute 16 (`N:dispatcher.py:280-300`). The lab caps that at 80 (`L:src/numba-runtime.py:597-598`).
- Example: a 32-thread block with no shared memory on SM80 gives min(2048/32, 32 CTAs) = 32 blocks per SM, times 108 SMs, which the lab caps to 80.
- Acceptance requires the capped value to be ≥ 32 (T-11).

### 3.9 Peer access

Inputs:

- The `links` bitmask from 1.3.
- For each context, a set of peer contexts it has enabled.

Bit (a·2 + b) set means "ordinal a can access ordinal b" (O-2).

**`cuDeviceCanAccessPeer(out, dev, peer)`**

- Writes 1 if dev ≠ peer, both are visible, and the bit (dev·2 + peer) is set. Otherwise writes 0.
- Invalid ordinals return INVALID_DEVICE.
- Numba's `can_access_peer` (`N:cudadrv/driver.py:1414`, `:1812`) calls this.

**`cuCtxEnablePeerAccess(peerCtx, flags)`**, acting on the current context:

| Condition | Result |
|---|---|
| flags ≠ 0 | INVALID_VALUE |
| no current context | INVALID_CONTEXT |
| peerCtx invalid | INVALID_CONTEXT |
| peerCtx on the same device as the current context | INVALID_DEVICE |
| current device cannot access peer device (per `cuDeviceCanAccessPeer`) | **PEER_ACCESS_UNSUPPORTED (217)** |
| already enabled | **PEER_ACCESS_ALREADY_ENABLED (704)** |
| otherwise | record and return SUCCESS |

Numba reaches this through `Context.enable_peer_access` (`N:cudadrv/driver.py:1408`).

**Peer copies.** `cuMemcpyDtoD`/`Async` with source slot ≠ destination slot:

- The check is made on the **destination** pointer's slot. Find that slot's primary context, or the context owning the destination allocation, called C_dst.
- If C_dst has not enabled peer access to the context owning the source (C_src), return **PEER_ACCESS_NOT_ENABLED (705)** and copy nothing. This matches the lab's hint "Enable peer access from the destination to the source before copying" (`L:src/numba-runtime.py:526`).
- Otherwise copy the bytes.
- The lab observes the call and records a peer transfer from source slot to destination slot (`L:src/numba-runtime.py`, `observe`; `L:src/peer-transport.mjs:25-29`). The layer does not report anything extra.

Same-slot DtoD copies never need peer access.

**Kernels reading another device's memory.** Global memory is one address space in the simulator (4.4), so a kernel could dereference a peer pointer. **O-22 (OPEN):** enforcement. Recommendation: do not enforce; the lab's examples only copy.

### 3.10 Unsupported but present functions

| Function | Result |
|---|---|
| `cuIpcGetMemHandle`, `cuIpcOpenMemHandle`, `cuIpcCloseMemHandle` | NOT_SUPPORTED (O-23: IPC is unsupported in a single browser process; recommendation as stated) |
| `cuLinkCreate`, `cuLinkAddData`, `cuLinkAddFile`, `cuLinkComplete` | NOT_SUPPORTED. The lab never links, because `get_cubin` returns PTX directly (`L:src/numba-runtime.py:389-391`) |
| `cuLinkDestroy` | SUCCESS for any handle |
| `cuProfilerStart`, `cuProfilerStop` | SUCCESS |

---

## 4. Driving GPGPU-Sim

All names below are BSD-licensed classes and methods in `G:src/`.

### 4.1 Start-up (inside the first `cuInit`)

1. Obtain the singleton through `GPGPU_Context()`.
2. Call `gpgpu_context::gpgpu_ptx_sim_init_perf()` (`G:src/gpgpusim_entrypoint.cc:329-371`). It:
   - reads simulator environment variables (`cuda_sim::read_sim_environment_variables`, `ptx_recognizer::read_parser_environment_variables`);
   - registers options;
   - parses `-config gpgpusim.config` relative to the working directory, which is `/sim` (`L:src/numba-runtime.py:846`);
   - builds `gpgpu_sim_config`;
   - creates `exec_gpgpu_sim`, a `gpgpu_sim`;
   - creates a `stream_manager`;
   - initialises three semaphores.
   
   The `gpgpu_sim` constructor already calls `ptx_recognizer::set_ptx_warp_size` with the shader config (`G:src/gpgpu-sim/gpu-sim.cc:1055`). This is required, because instruction parsing reads that config.
   
   The constructor also installs SIGSEGV and SIGABRT handlers (`G:src/gpgpu-sim/gpu-sim.cc:1040-1052`). Under Emscripten `signal` is a stub, which is harmless.
3. Call `cuda_sim::set_param_gpgpu_num_shaders(num_shader())` (`G:src/cuda-sim/cuda-sim.cc:2060`).
   - Otherwise the value stays 0 (`G:src/cuda-sim/cuda-sim.h:124`), and the functional simulator's per-CTA SM index (`G:src/cuda-sim/cuda-sim.cc:2137-2139`) degenerates.
   - In GPGPU-Sim this call normally happens inside `gpgpu_sim::init()` (`G:src/gpgpu-sim/gpu-sim.cc:1409-1430`), which the layer may call instead.
4. **Do not** call `start_sim_thread`. There are no pthreads in the wasm build. All simulation happens on the caller's thread.
5. **The simulation mode.**
   - The lab sets `PTX_SIM_MODE_FUNC=1` (`L:src/numba-runtime.py:25-34`). The environment is read first, and then the config option `-gpgpu_ptx_sim_mode` may override it.
   - The layer never calls the performance path; it always uses the functional main function (4.5). The mode setting therefore has no effect on the layer.
6. **Two devices, one simulator.** Only one `gpgpu_sim` exists. Both slots share it: they share its configuration and its single global memory object. Slot isolation is entirely by address range (2.2, 3.5).

### 4.2 Loading PTX

1. Write the image text to a new file with a unique name, for example in `/tmp` with a module counter.
2. **Isolate the module's symbols** before parsing. The parser only creates a global table when `g_global_allfiles_symbol_table` is NULL, and otherwise appends to the existing one (`G:src/cuda-sim/ptx_parser.cc:102-112`). A second module with the same global names would then alias the first module's symbols, and functions with the same name would be redefined incorrectly.
   - Create a new `symbol_table` named for the module, with scope level 0 and a layer-owned **base table** as parent (`symbol_table(const char*, unsigned, symbol_table* parent, gpgpu_context*)`, `G:src/cuda-sim/ptx_ir.h`).
   - Set it as `gpgpu_context::g_global_allfiles_symbol_table` and as both `ptx_recognizer::g_global_symbol_table` and `g_current_symbol_table`.
3. Call `gpgpu_context::gpgpu_ptx_sim_load_ptx_from_filename(path)` (`G:src/cuda-sim/ptx_loader.cc:205-210`). It calls `init_parser`, which opens, lexes and parses the file (`G:src/cuda-sim/ptx_parser.cc:133-150`).
   - **Do not** use `gpgpu_ptx_sim_load_ptx_from_string` (`G:src/cuda-sim/ptx_loader.cc:169-203`). At c3eeb6d it calls `init_parser` with a non-existent name `_N.ptx` (which itself fopens and parses that name), then parses the string again. That is broken for this purpose.
4. **Static addresses must not overlap between modules.**
   - Each new table copies its parent's next-global-address cursor when constructed, and starts at 0x100 when there is no parent (`G:src/cuda-sim/ptx_ir.cc:80-95`).
   - Sharing one base parent whose cursor the layer advances (with `symbol_table::alloc_global`, by the bytes the module consumed) after each load gives every module disjoint static ranges.
   - The base table is empty, so lookups that fall through to the parent find nothing extra.
   - Record each module's static range [start, end) for the copy-validity rule (3.5).
   - Static global addresses are below 0xC0000000, so they never collide with the slot heaps.
5. Delete the temporary file.
6. **Find entry functions** with `symbol_table` function iteration or `lookup_function`, testing `function_info::is_entry_point()`. For each entry call `function_info::set_kernel_info(...)` with a `gpgpu_ptx_sim_info` (`G:src/abstract_hardware_model.h`) filled as follows:
   - `regs`: O-15.
   - `smem`: the sum of the sizes of the function's and module's `.shared` declarations, excluding `.extern` dynamic shared.
   - `lmem`: the function's `.local` usage, or 0.
   - `cmem`: the module's `.const` usage.
   - `maxthreads`: 1024, or the `.maxntid` product if declared.
   - `ptx_version`, `sm_target`: from `.version`/`.target`.
   
   The struct's `maxthreads` and the PTX-recorded maximum must agree, because `function_info::get_kernel_info` asserts they match (`G:src/cuda-sim/ptx_ir.h:1352-1363`).
7. **`register_ptx_function`** is called by the parser for each declared function (1.4). It needs no action.

### 4.3 Module static data

- Global and const variables are placed in the simulator's global memory. Const-space accesses are routed to the global memory object (`G:src/cuda-sim/instructions.cc:3403`; `cuda_sim::gpgpu_ptx_sim_memcpy_symbol`, `G:src/cuda-sim/cuda-sim.cc:2290`).
- **The layer must initialise them after parsing.** For each symbol in the module's table (iterate the table's globals and consts) where `symbol::has_initializer()` is true:
  - Take `symbol::get_initializer()`, a list of `operand_info`.
  - Write each element's literal value (`operand_info::get_literal_value()`) consecutively, starting at `symbol::get_address()`.
  - Each element occupies the element size of the symbol's type (`symbol::type()` → `get_key()` → size; see `G:src/cuda-sim/ptx_ir.h`).
  - Use `gpgpu_t::memcpy_to_gpu`.
- Symbols without initializers must read as zero. The memory object returns zeros for untouched bytes, so this needs no action.
- Static data is not charged to the 64 MiB pool (T-6 measures only `cuMemAlloc`).

### 4.4 Memory operations

All bytes live in the single global memory object of the `gpgpu_sim` (`gpgpu_t`). Use:

- `gpgpu_t::memcpy_to_gpu(dst, src, n)` (`G:src/cuda-sim/cuda-sim.cc:478`). It also notifies the performance model through `perf_memcpy_to_gpu`, which is harmless.
- `gpgpu_t::memcpy_from_gpu(dst, src, n)` (`:499`).
- `gpgpu_t::memcpy_gpu_to_gpu(dst, src, n)` (`:518`).
- `gpgpu_t::gpu_memset(dst, c, n)` (`:535`).

All of these work byte-wise, so no alignment is required.

**On free and reset:** freed ranges are not cleared. **O-24 (OPEN):** whether fresh allocations must read as zero. Recommendation: zero each allocation's range with `gpu_memset` at `cuMemAlloc` time, for determinism. Numba does not require it.

### 4.5 Running a kernel

1. **Build the argument list** as a `gpgpu_ptx_sim_arg_list_t`, a list of `gpgpu_ptx_sim_arg` (`G:src/abstract_hardware_model.h`).
   - For argument i, give the host bytes, the declared size, and an offset.
   - Offsets must equal the offsets the simulator computes when it finalises the parameter space: each argument aligned to its declared alignment if any, else to its size. The simulator asserts the match (`G:src/cuda-sim/cuda-sim.cc:1436-1484`, `function_info::finalize`).
   - `finalize` reads parameter bytes in 4-byte units, so each argument's host copy must be padded to a multiple of 4 bytes. Copy the bytes into a layer-owned buffer.
   - The argument list must be **in the order the init function expects**. `cuda_sim::gpgpu_opencl_ptx_sim_init_grid` assigns argument indices walking the list in reverse (`G:src/cuda-sim/cuda-sim.cc:2242-2262`), so push arguments so that, after reversal, index 0 is the first parameter.
2. **Create the grid.** Call `cuda_sim::gpgpu_opencl_ptx_sim_init_grid(entry, args, dim3 grid, dim3 block, gpu)` with the entry's `function_info`. It returns a new `kernel_info_t`.
   - **O-25 (OPEN): dynamic shared memory.** How `shmem` reaches the kernel. The simulator sizes shared memory per CTA from the kernel info. Recommendation: treat dynamic shared memory as available up to the per-block limit, by checking the limit in 3.6 step 3. Verify with T-10 that `extern .shared` arrays work and alias.
3. **Run.** Call `cuda_sim::gpgpu_opencl_ptx_sim_main_func(kernel)` (`G:src/gpgpusim_entrypoint.cc:431-437`). It calls `gpgpu_cuda_ptx_sim_main_func(kernel, true)` (`G:src/cuda-sim/cuda-sim.cc:2498`).
   - With `openCL=true` the simulator skips `stream_manager::register_finished_kernel` (`G:src/cuda-sim/cuda-sim.cc:2579-2584`). That call would fail for a kernel the stream manager never saw.
   - Do **not** use the stream manager or `gpgpu_cuda_ptx_sim_main_func(kernel, false)`.
4. **Clean up.** Delete the `kernel_info_t`. Then the printf buffer holds this launch's output (3.6).
5. **Cooperative kernels** need the simulator extension in O-20.

### 4.6 Math helpers formerly from `cuda-math.h`

`G:src/cuda-sim/instructions.cc` calls functions in namespace `cuda_math` that the forbidden header used to supply. They must be reimplemented from the PTX ISA semantics. The active set (when `CUDART_VERSION` ≥ 3000):

2026-12-23: this order has no recorded source. See `corrections.md`.

| Name and signature | Semantics |
|---|---|
| `int float2int(float x, cudaRoundMode m)` | Convert to a signed 32-bit integer, rounding per m (nearest-even, zero, +∞, −∞). NaN → 0. Out-of-range values saturate to INT_MIN/INT_MAX (PTX `cvt.rni/rzi/rpi/rmi.s32.f32`; saturating integer conversion is the PTX rule for float-to-int `cvt`). |
| `unsigned float2uint(float x, cudaRoundMode m)` | As above, for unsigned. Negative values after rounding → 0; NaN → 0; overflow → UINT_MAX (PTX `cvt.*.u32.f32`). |
| `float __int2float_rn/rz/ru/rd(int)` | Signed 32-bit to float, rounded to nearest-even, toward zero, toward +∞, toward −∞ (PTX `cvt.rn/rz/rp/rm.f32.s32`). |
| `float __uint2float_rn/rz/ru/rd(unsigned)` | Same, from unsigned 32-bit. |
| `float __ll2float_rn/rz/ru/rd(long long)` | Same, from signed 64-bit. |
| `float __ull2float_rn/rz/ru/rd(unsigned long long)` | Same, from unsigned 64-bit. |
| `float __saturatef(float)` | Clamp to [0.0, 1.0]; NaN → 0.0 (PTX `.sat` modifier on floating-point). It is also called with a `double` argument (`G:src/cuda-sim/instructions.cc:2872`); provide a `double` overload with the same rule. |
| `float __powf(float base, float y)` | base^y. The call site evaluates `ex2` as `__powf(2.0, a)` (`G:src/cuda-sim/instructions.cc:3282`). PTX `ex2.approx.f32` permits approximation; using `powf`/`exp2f` is conforming. |
| `float __internal_accurate_fdividef(float a, float b)` | a / b correctly rounded (IEEE division). Used for `rsqrt` as 1/sqrt (`G:src/cuda-sim/instructions.cc:4938`). |

Notes on the helpers:

- Only referenced under `CUDART_VERSION` < 3000, and therefore not needed: `__internal_nearbyintf`, `__cuda_nearbyintf`, `__cuda___isnanf`.
- **`isnanf` portability.** `isnanf` (a glibc extension) is called in active code in `instructions.cc`. If the C library (Emscripten/musl) lacks it, the header must provide an equivalent (true iff the argument is NaN).
- **Rounding implementation.** Directed-rounding int-to-float conversions can be implemented without changing the floating-point environment: convert exactly in double, or in integer arithmetic for 64-bit, then adjust by one ULP toward the required direction when the result is inexact. wasm only supports round-to-nearest, so `fesetround` is unavailable.

---

### 4.7 Timed launches (added 2026-12-27 for runtime-gpu v0.1.0-rc.3)

Written by the session that also wrote the code, from GPGPU-Sim's public classes in `G:src/gpgpu-sim/gpu-sim.h`, `G:src/gpgpu-sim/shader.cc` and `G:src/cuda-sim/ptx_ir.h`; see `corrections.md`. A kernel can run in GPGPU-Sim's timing model, so that a page can show how many cycles it takes in the model GPU of `gpgpusim.config`. The cycles are cycles of this model GPU, not times of a real GPU.

1. **Mode.** `gpgpusim_timing_mode(mode, limit)`: mode 1 runs the launches that follow in the timing model, mode 0 goes back to functional runs. Any other mode returns `SIM_INVALID_VALUE` and changes nothing. Mode 1 empties the L1 and L2 of the model GPU (patch 0023, `gpgpu_sim::invalidate_caches`), so that the cycles of a run do not depend on earlier runs; within a run, later launches find what earlier ones read. `limit` is the largest number of cycles of one launch; 0 means no limit. Off by default. Cooperative launches always run functionally.
2. **Registers.** The declared count (O-15) is what the compiler named; the timing model would fit fewer blocks on an SM with it than a real compiler's allocation allows. For timed launches the layer counts the registers by liveness, for each `.entry`: the largest number of values alive after one instruction, a 64-bit register counting 2, predicates not counted, and never more than the declared count. An entry that calls a function keeps the declared count. While the timed launch runs, the entry's kernel information (`function_info::set_kernel_info`) carries the live count; after it, the declared count again. Functional launches and the occupancy functions (3.8) keep the declared count.
3. **Fit.** If no block fits on an SM with the live count and the shared memory (3.8), the launch returns `SIM_LAUNCH_OUT_OF_RESOURCES` (701); the timing model would stop the whole simulator. While the launch runs, the entry's kernel information holds the live count and the static plus the launch's dynamic shared memory, since the timing model reads both from there (its own fit and its split of the L1); the declared values are put back after the launch.
4. **Run.** Find the entry's reconvergence points if not yet found (`function_info::do_pdom`, `set_pdom`); the functional path does this itself, the timing model expects it done. Then `gpgpu_sim::init`, `launch(kernel)`, and `cycle()` while `active()`, stopping at the limit. Then `finished_kernel()` until it returns 0 and `update_stats()`.
5. **Result.** A finished launch returns as in 4.5 (`SIM_NOT_SUPPORTED` for a split warp, O-18). A launch stopped at the limit returns `SIM_LAUNCH_FAILED` (719), one that stopped for another reason `SIM_UNKNOWN`; the model then still holds its blocks, so every later launch, timed, functional or cooperative, returns `SIM_LAUNCH_FAILED`.
6. **Report.** `gpgpusim_timing_take()` returns a JSON list with one object for each timed launch since the last take, and empties it: `kernel`, `cycles`, `threadInstructions` (instructions times the threads that executed them), `finished`, `stopped` (true when the limit stopped it), `registers` (the live count), `blocksPerSM`, `sms`, and patch 0023's record (`blocks`, `blockCount`, `warps`, `timeline`, `caches`).

## 5. Interface types the header must provide

The simulator sources include these headers by name: `vector_types.h`, `builtin_types.h` and `driver_types.h` (`G:src/utils.h:4`; `G:src/abstract_hardware_model.h:53`, `:820`; `G:src/cuda-sim/cuda_device_runtime.cc:10-11`). The build must provide self-written headers with these names in an include directory. They declare only what `G:src/` uses:

| Type | Required shape (as used in `G:src/`) |
|---|---|
| `dim3` | struct with three `unsigned int` members x, y, z; 12 bytes; constructible from 0 to 3 unsigned values, with missing ones defaulting to 1 |
| `cudaError_t` | 4-byte enum with at least `cudaSuccess` = 0 |
| `cudaStream_t` | pointer to an opaque struct `CUstream_st` |
| `cudaEvent_t` | pointer to an opaque struct `CUevent_st` |
| stream flag `cudaStreamNonBlocking` | value 1 |
| `cudaRoundMode` | enum with `cudaRoundNearest`, `cudaRoundZero`, `cudaRoundPosInf`, `cudaRoundMinInf`, in that order (values 0 to 3) |
| `cudaChannelFormatKind` | enum with `cudaChannelFormatKindSigned`, `…Unsigned`, `…Float` (and `…None`) |
| `cudaChannelFormatDesc` | struct of int x, y, z, w and `cudaChannelFormatKind f` |
| `cudaTextureAddressMode` | enum with `cudaAddressModeWrap`, `cudaAddressModeClamp`, `cudaAddressModeMirror`, `cudaAddressModeBorder` |
| `cudaTextureFilterMode` | enum with `cudaFilterModePoint`, `cudaFilterModeLinear` |
| `cudaTextureReadMode` | enum with `cudaReadModeElementType`, `cudaReadModeNormalizedFloat` |
| `textureReference` | struct with `int normalized`, `cudaTextureFilterMode filterMode`, `cudaTextureAddressMode addressMode[3]`, `cudaChannelFormatDesc channelDesc` (plus any padding) |
| `cudaDeviceProp` | may be declared but left incomplete; `G:src/` only passes pointers (`gpgpu_sim::set_prop`) |
| `cudaArray` | GPGPU-Sim defines its own (`G:src/abstract_hardware_model.h`) unless `__CUDA_RUNTIME_API_H__` is defined; leave that macro undefined |

- Also provide `cuda_math` declarations (4.6) in a header included by `instructions.cc` under the name it uses (`cuda-math.h` in `G:src/cuda-sim/`). Write it fresh; the original was deleted.
- **O-26 (OPEN): exact enumerator lists.** Some enumerator lists may need further members found only by compiling. Recommendation: add exactly what the compiler reports as missing.
- **Header for the layer's own API.** Declare the driver functions of 1.2 and the helpers of 1.3 with the C types given there. Use `int` for results and `typedef` names of the implementer's choosing. Copy nothing from NVIDIA declarations.

---

## 6. Behaviour of the layer around the simulator's own I/O

- GPGPU-Sim prints status and configuration text to C stdout, for example `G:src/gpgpusim_entrypoint.cc:344-345` and `G:src/cuda-sim/cuda-sim.cc:2500-2502`. This does not reach the learner, because the lab captures only Python-level stdout (`L:src/numba-runtime.py:817`). It may be kept.
- The layer must not write to C stdout anything the learner is meant to see. Device printf goes through `gpgpusim_printf_take` only.

---

## 7. Build: what replaces `FindCUDAToolkit`

The upstream CMake build finds the CUDA toolkit to get include directories and a version number (`G:CMakeLists.txt:57-58`; `G:src/CMakeLists.txt:14`; `G:src/gpgpu-sim/CMakeLists.txt:30`). The replacement build provides:

1. **An include directory** holding the self-written headers of section 5, the `gpgpu_context.h` of 1.4 at the path `libcuda/gpgpu_context.h` relative to the parent of `src/`, and `cuda-math.h`.
2. **`CUDART_VERSION`.**
   - A compile definition, an integer of the form major·1000 + minor·10, for example 11080.
   - It must be ≥ 5000, because some device-runtime code paths are conditioned on it (`G:src/cuda-sim/cuda_device_runtime.cc`), and ≥ 3000 for the active math helpers.
   - The upstream build derives it from the toolkit version (`G:CMakeLists.txt:58`).
3. **Parsers.**
   - Bison and flex for `G:src/cuda-sim/ptx.y`/`ptx.l` (prefix `ptx_`) and `ptxinfo.y`/`ptxinfo.l` (prefix `ptxinfo_`), as reentrant C parsers compiled as C++ (`G:src/cuda-sim/CMakeLists.txt`).
   - The generated header `ptx.tab.h` must be on the include path.
4. **Generated files** (`G:src/cuda-sim/CMakeLists.txt`):
   - `instructions.h`, generated from `instructions.cc` by the same rule as upstream;
   - `ptx_parser_decode.def`, generated from `ptx.tab.h`;
   - the `detailed_version` file with the build string (`G:gpgpusim_gen_build_string.cmake`), which may be a fixed string because Git is not available in the wasm build.
5. **Sources.** Compile `G:src/*.cc` (entrypoint, abstract hardware model, stream manager, option parser, statistics, trace, utils, debug), `G:src/cuda-sim/*.cc`, `G:src/gpgpu-sim/*.cc` and `G:src/intersim2/` with C++17.
6. **Power model.**
   - At c3eeb6d `gpu-sim.cc` uses the power wrapper unconditionally: `gpgpu_sim::get_scaling_coeffs` calls `m_gpgpusim_wrapper->get_scaling_coeffs()` outside the `GPGPUSIM_POWER_MODEL` guard (`G:src/gpgpu-sim/gpu-sim.cc:1515-1517`, while the fallback empty class is at `:79`).
   - It also uses a `MAX` macro that, in its include chain, only arrives through the power model headers (`G:src/gpgpu-sim/gpu-sim.cc:88` comments its own definition out; `G:src/accelwattch/cacti/const.h:105` defines it).
   - Upstream's attempt to drop `power_interface.cc` when the power model is off has no effect: `list(REMOVE_ITEM ${gpgpusim_SRC} …)` dereferences the list name (`G:src/gpgpu-sim/CMakeLists.txt:24-26`).
   - **The build must therefore do one of two things:**
     - define `GPGPUSIM_POWER_MODEL`, add `G:src/accelwattch` and `G:src/accelwattch/cacti` to the include path, and compile `G:src/accelwattch/` without its x86-only flags `-msse2 -mfpmath=sse` (`G:src/accelwattch/CMakeLists.txt:43`) and with `NTHREADS=1`; or
     - apply a small change to the BSD source that guards those uses and defines `MAX`.
   - **O-27 (OPEN): which of the two.** Recommendation: the second (smaller and pthread-free). The SM80 config disables power simulation at run time anyway (`G:configs/tested-cfgs/SM80_A100/gpgpusim.config:173-174`).
7. **Other build settings.**
   - Libraries: zlib. Not OpenGL (do not define `OPENGL_SUPPORT`) and not pthreads.
   - Keep `assert` active: do not define `NDEBUG`. Several correctness checks the layer relies on are assertions, for example the parameter-offset check in `finalize`.
   - `DEBUG=0`, as upstream does for release builds (`G:CMakeLists.txt:45-47`).
8. **Do not build `G:libcuda/` or `G:libopencl/`.** The layer is the replacement for the former. Link the layer, the simulator objects and zlib into one side module, `libcuda.so`, exporting the symbols of 1.2 and 1.3.
9. **Runtime files.** The lab provides `/sim/gpgpusim.config` and an empty `/sim/libcudadevrt.a` (`L:src/numba-runtime.py:846-852`; `L:src/wasm-compiler.mjs`). The library is loaded from `/usr/lib/libcuda.so` (`NUMBA_CUDA_DRIVER`, `L:src/numba-runtime.py:25-34`).

---

## 8. Probe compile (evidence only, not deliverable)

To confirm section 1.4, I compiled a copy of `G:src/` against self-written stub headers (scratch only), under `<work>/probe/`. 30 translation units compiled; 14 failed. I inspected the failures; they were all due to gaps in my own stubs or to the power-model issue, and they confirm these points:

- The missing `ptx_instruction` declaration before `cuda_device_runtime.h` (1.4).
- The incomplete `gpgpu_sim` in `memory.cc` and `ptx_ir.cc` (1.4).
- The missing accelwattch headers and `MAX` in `gpu-sim.cc`, `l2cache.cc` and `power_interface.cc` (7, item 6).

No conclusion in this document depends on the probe beyond those three points.

---

## 9. Acceptance tests

Each test gives its setup, its action and the expected result. Tests T-1 to T-3 and T-5 to T-12 correspond to behaviour already checked by the lab's test suite (`L:tests/numba-docs.test.mjs`, `L:tests/numba-docs/*.py`), and must pass through the lab unchanged. T-4 and T-13 to T-22 exercise the layer directly through ctypes (or C) and must be written fresh.

**Devices and visibility**

- **T-1 (default inventory):**
  - Setup: fresh process, `cuInit(0)`.
  - Expected: `cuDeviceGetCount` = 1; CC = (8,0) with the SM80 config; `cuDeviceGetUuid` for slots 0 and 1 (after a `[0,1]` mapping) gives distinct values; repeated calls give identical bytes.
- **T-2 (reordering):**
  - Action: `gpgpusim_set_device_uuid(0, A)`, `(1, B)`; `gpgpusim_set_visible_devices(2, 1, 0, 0)`.
  - Expected: ordinal 0 reports UUID B and ordinal 1 reports UUID A. Numba prints them as `GPU-…` strings matching the inputs (`L:tests/numba-docs/device_management.py`).
- **T-3 (no devices):**
  - Action: `gpgpusim_set_visible_devices(0, 0, 1, 0)`.
  - Expected: return 0; `cuDeviceGetCount` = 0; the lab's `cuda.is_available()` is False.
- **T-4 (rejections):**
  - Action: `gpgpusim_set_visible_devices` with (3,0,1,0), (2,0,0,0) or (1,2,0,0).
  - Expected: each returns nonzero and leaves the mapping unchanged.
- **T-5 (idempotent configure):**
  - Action: allocate on device 0, then call `gpgpusim_set_visible_devices(1,0,1,0)` again (same mapping).
  - Expected: the allocation is still readable; the context handle is unchanged.

**Memory**

- **T-6 (budget):**
  - Expected: on a fresh context, `cuMemGetInfo` gives free = total = 67108864.
  - After `cuMemAlloc(257)`, free = 67108864 − 512.
  - After freeing it, free = 67108864.
  - (`L:tests/numba-docs.test.mjs:105-141`)
- **T-7 (coalescing and OOM):**
  - Action: allocate 1 MiB × 64 (all must succeed) and free all of them in an interleaved order. Then allocate 67108864 bytes.
  - Expected: success. A further `cuMemAlloc(256)` returns 2.
- **T-8 (independent pools):**
  - Setup: mapping [0,1].
  - Expected: allocations on device 0 do not change device 1's free memory. Pointers from device d satisfy (p − 0xC0000000) / 0x20000000 = slot(d).

**Kernel output**

- **T-9 (printf):** `L:tests/numba-docs/kernel_print.py` prints exactly `"7 3.500000 text 0\n7 3.500000 text 1\n"`.
- **T-10 (dynamic shared memory):** `L:tests/numba-docs/memory_dynshared.py` output begins `"3.140000\n1078523331\n3.140000\n1\n"`, showing that two dynamic shared arrays alias.

**Cooperative launches**

- **T-11 (grid sync):** `L:tests/numba-docs/cg_max_blocks.py` and `N:tests/doc_examples/test_cg.py` (grid sync with 2×16 and 32×32 launches) produce correct results, and `max_cooperative_grid_blocks(32)` ≥ 32.
- **T-12 (cooperative limit):** `cuLaunchCooperativeKernel` with 81 blocks returns 720 and runs nothing; with 80 blocks it succeeds.

**Streams and events**

- **T-13 (stream and event acceptance):** `L:tests/numba-docs/cai_streams.py`, `ufunc_streams.py` and `launch_forms.py` succeed. `cuEventQuery` after a record returns 0. A stream callback runs exactly once with status 0.

**Peer access**

- **T-14 (peer codes):**
  - Setup: mapping [0,1] with links = 0b0010 (ordinal 0 can access ordinal 1 only).
  - `cuDeviceCanAccessPeer(0,1)` = 1 and `(1,0)` = 0.
  - Enabling from ctx1 to ctx0 returns 217. Enabling from ctx0 to ctx1 returns 0, and a second time returns 704.
  - DtoD from a slot-1 pointer to a slot-0 pointer succeeds (the destination context 0 has enabled access to 1).
  - DtoD from slot 0 to slot 1 returns 705.

**Modules**

- **T-15 (module isolation):**
  - Load two modules each defining `.global .u32 g = 1` (module A) and `= 2` (module B), and an entry `k` storing `g` to an output.
  - Expected: `cuModuleGetGlobal` gives different addresses for the two `g`; launching each module's `k` yields 1 and 2 respectively; unloading A leaves B working.
- **T-16 (initializers):** a `.const .f32 c[2] = {1.5, -2.0}` read by a kernel yields 1.5 and −2.0.
- **T-17 (lookup errors):** `cuModuleGetFunction` with an unknown name returns 500; `cuModuleUnload` twice returns 400 the second time.
- **T-18 (load options):** `cuModuleLoadDataEx` with the five Numba options on valid PTX returns 0, and each log buffer holds a NUL-terminated string within its size.

**Contexts and validation**

- **T-19 (contexts):**
  - Retain twice, then release twice. `GetState` reports active after each retain and inactive after the last release.
  - `SetFlags` while active returns 708.
  - Popping an empty stack returns 201.
  - After `cuDevicePrimaryCtxReset`, `cuMemGetInfo` (after re-retain and push) shows the full 64 MiB free.
- **T-20 (validation):** HtoD to a pointer 1 byte past the end of an allocation returns 1; `cuDeviceGet(…, 2)` with one visible device returns 101; a launch with block (33,33,1) returns 1.

**Conversions**

- **T-21 (conversions):** kernels executing PTX `cvt` must give:

  | Conversion | Input | Expected |
  |---|---|---|
  | `cvt.rni.s32.f32` | 2.5 | 2 |
  | `cvt.rni.s32.f32` | 3.5 | 4 |
  | `cvt.rzi.s32.f32` | −2.7 | −2 |
  | `cvt.rpi.s32.f32` | 2.1 | 3 |
  | `cvt.rmi.s32.f32` | −2.1 | −3 |
  | `cvt.rzi.s32.f32` | NaN | 0 |
  | `cvt.rzi.s32.f32` | 3e9 | 2147483647 |
  | `cvt.rzi.u32.f32` | −1.0 | 0 |
  | `cvt.rz.f32.s32` | 16777217 | 16777216 |
  | `cvt.rp.f32.s32` | 16777217 | 16777218 |
  | `cvt.rn.f32.u64` | 2^64−1 | 1.8446744e19 |
  | `cvt.rz.f32.u64` | 2^64−1 | the largest float below 2^64 |

  In addition:
  - `cvt.sat.f32.f32` of 1.5 gives 1.0, and of NaN gives 0.0.
  - `ex2.approx.f32` of 3.0 gives 8.0.
  - `rsqrt.approx.f32` of 4.0 gives 0.5.

**Unsupported paths**

- **T-22 (unsupported paths):**
  - `cuMemHostAlloc(…, 2)` returns 801.
  - `cuIpcGetMemHandle` returns 801.
  - The library exports `cuIpcOpenMemHandle`, and Numba initialises without "Driver missing function".
- **T-22a (managed memory, O-33):**
  - Attribute 83 is 1; in the library for Linux it is 0, and `cuMemAllocManaged` returns 801.
  - Wrong flags, or 0 bytes, return INVALID_VALUE.
  - A block starts zeroed. A kernel reads what the CPU wrote into it, and the CPU then reads what the kernel wrote,
    with no copy in between, twice.
  - A copy from it gives the CPU's bytes; a copy or a fill into part of it changes that part only.
  - Copies between it and an ordinary allocation work both ways.
  - IS_MANAGED is 1 for it and 0 for an ordinary allocation; DEVICE_ORDINAL is 0; `cuMemGetAddressRange` gives its start.
  - After `cuMemFree` it is no longer an allocation.
  - Eight blocks of 8 MiB fit, all below the limit; a ninth of 256 bytes returns OUT_OF_MEMORY. After the CPU takes
    256 MiB more, a block freed and asked for again comes back at the same address.

---

## 10. OPEN items

| ID | Topic | Recommendation |
|---|---|---|
| O-1 | Arity of `cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` vs Numba's 4-argument declaration | 5 parameters, flags ignored |
| O-2 | `links` bits: ordinals or slots | ordinals |
| O-3 | Initial values of the context's uid counters | 0, unless a component needs 1 |
| O-4 | Default `cuDriverGetVersion` | 12020 |
| O-5 | `cuInit` with zero visible devices | SUCCESS; count 0 |
| O-6 | Device name string | fixed ASCII name containing "GPGPU-Sim" |
| O-7 | Default UUID bytes | fixed, distinct per slot |
| O-8 | PCI bus, domain and device IDs | bus = slot+1, domain 0, device 0 |
| O-9 | L2 size, precision ratio, opt-in shared, bus width | as in 3.2 |
| O-10 | Shipped `/sim/gpgpusim.config` contents | read via accessors; re-baseline tests |
| O-11 | Primary-context release to zero frees resources | yes |
| O-12 | `cuCtxGetDevice` after a remap | INVALID_CONTEXT |
| O-13 | PTX syntax error returns 218 instead of aborting | needs a simulator change; accept the abort for now |
| O-14 | Reclaiming parser and static space on unload | no |
| O-15 | Register count without ptxas | count `.reg` declarations, cap 255 (or a fixed 32) |
| O-16 | `cuMemFree` of a pointer released by reset | SUCCESS |
| O-17 | Range size: requested or rounded | requested |
| O-18 | Detecting faults during simulation | SUCCESS unless detected |
| O-19 | Source of the cooperative block limit | config occupancy SM number, else 80 |
| O-20 | Grid-sync mechanism in the simulator | co-resident CTA stepping with a grid barrier in `call_impl` |
| O-21 | Event elapsed time source | host monotonic clock |
| O-22 | Enforcing peer access for kernel loads and stores | do not enforce |
| O-23 | IPC support | NOT_SUPPORTED |
| O-24 | Zeroing fresh allocations | zero them |
| O-25 | Delivering dynamic shared memory size | check the limit only; verify with T-10 |
| O-26 | Complete enumerator lists for the self-written headers | add what the compiler requires |
| O-27 | Power-model build approach | guard the BSD source and define `MAX` |
| O-28 | How `/sim/gpgpusim.config` enters the standalone module's file system (the C course) | embed it at build time at `/sim/gpgpusim.config` |
| O-29 | Initial heap and memory growth of the standalone module (the C course) | allow growth |
| O-30 | Parser acceptance of the `.version`/`.target sm_70` PTX that LLVM 23 NVPTX emits (the C course) | prove with the C course starter programs (T-23) |
| O-31 | `cuCtxSetCurrent` semantics for NULL and for an empty stack (the C course only) | replace the top; NULL pops; empty stack pushes |
| O-32 | Simulator correctness of the atomics and `shfl.sync` forms that `cuda_runtime.h` emits (the C course) | cover with T-26; header not read, see 12.6 |
| O-33 | Managed memory | blocks from an arena of host memory, copied into the simulator before each launch and back after it; only in the WebAssembly build (3.5, T-22a) |

Total: **33 OPEN items** (O-28 to O-32 come from section 12).

---

## 11. Sources

**GPGPU-Sim** at commit `c3eeb6d19016960ab66789efdd8a3200cc30222a`, cloned to `<work>/cleanroom/gpgpu-sim`, with `libcuda/cuda_runtime_api.cc`, `libcuda/cuda_api.h` and `src/cuda-sim/cuda-math.h` deleted unread. Files read:

- `src/`:
  - `gpgpusim_entrypoint.h`, `gpgpusim_entrypoint.cc`
  - `stream_manager.h`, `stream_manager.cc`
  - `abstract_hardware_model.h`, `abstract_hardware_model.cc` (`kernel_info_t` constructors)
  - `utils.h`
- `src/cuda-sim/`:
  - `cuda-sim.h`, `cuda-sim.cc` (memory functions, `init_grid`, `memcpy_symbol`, environment variables, `max_cta`, `main_func`, `set_param_gpgpu_num_shaders`)
  - `ptx_loader.cc`, `ptx_loader.h`
  - `ptx_parser.cc`, `ptx_parser.h` (parts)
  - `ptx_ir.h` (parts), `ptx_ir.cc` (80-280)
  - `instructions.cc` (`call_impl`, conversions, `cuda_math` call sites)
  - `cuda_device_printf.cc`, `cuda_device_printf.h`
  - `cuda_device_runtime.h` (parts)
  - `ptx-stats.h` (parts)
  - `memory.cc` (includes and line 99)
  - `CMakeLists.txt`, `Makefile` (grep)
- `src/gpgpu-sim/`:
  - `gpu-sim.h` (`gpgpu_sim` class), `gpu-sim.cc` (accessors, options, constructor, `init`, includes, power-model sites)
  - `power_interface.h` (includes)
  - `CMakeLists.txt`
- `src/accelwattch/CMakeLists.txt` and a grep for `MAX`/`pthread`
- `src/CMakeLists.txt`, `CMakeLists.txt`, `libcuda/CMakeLists.txt` (a build file only)
- `gpgpusim_check.cmake`, `gpgpusim_gen_build_string.cmake`, `version`
- `configs/tested-cfgs/SM80_A100/gpgpusim.config`

**Numba 0.68.1** (BSD), sdist extracted to `<work>/cleanroom/numba-src/numba-0.68.1`. Files read:

- `numba/cuda/cudadrv/`: `drvapi.py`, `driver.py`, `enums.py`, `devices.py`, `runtime.py`, `rtapi.py`
- `numba/cuda/`: `api.py`, `dispatcher.py`, `codegen.py`, `nvvmutils.py`, `cg.py`, `printimpl.py`, `testing.py`
- `numba/cuda/tests/doc_examples/test_cg.py`

**Lab runtime** (`<earlier folder of this runtime>/`):

- `src/`: `numba-runtime.py`, `run-worker.mjs`, `device-config.mjs`, `launch-observation.mjs`, `peer-transport.mjs`, `wasm-compiler.mjs`, `wasm-llvm-binding.py`
- `presets/` (the preset of the Python course)
- `tests/`: `numba-docs.test.mjs`, `device-config.test.mjs`, `peer-transport.test.mjs`, `manifest.test.mjs`
- `tests/numba-docs/`: `device_management.py`, `cg_max_blocks.py`, `memory_dynshared.py`, `cai_streams.py`, `ufunc_streams.py`, `kernel_print.py`, `launch_forms.py`, `NOTICE`

**the C course** (the owner's original files, allowed by the coordinator; see section 12.7):

- `<C course>/dist/cuda/worker.js`, `dist/cuda/runner.js`, `docs/gpu/cuda-runtime.md`

**Public references:**

- The PTX ISA (semantics of `cvt`, `.sat`, `ex2`, `rsqrt` and `call`).
- The public behaviour of CUDA driver API functions, described here in my own words. No declaration text was copied.

---

## 12. Second client: the C course

the C course runs learner CUDA C++ in a browser worker. Abbreviation: **C:** `<C course>/`. For example, `C:dist/cuda/worker.js` is its worker. Line numbers are not stable in that minified-style file, so citations name the function or the object key.

### 12.1 How the C course uses the layer

- the C course compiles the learner's `main.cu` twice with Clang 23 (`C:docs/gpu/cuda-runtime.md`, "Pipeline"; `C:dist/cuda/worker.js`, `compile`):
  - The device pass produces LLVM IR for `sm_70`. An NVPTX backend turns it into PTX and lists each kernel's mangled name with its parameter sizes in bytes (`P` for a pointer, 8 bytes).
  - The host pass produces a separate `wasm32-wasip1` program. Its CUDA runtime calls (`cudaMalloc`, `cudaMemcpy`, `cudaConfigureCall`/`cudaSetupArgument`/`cudaLaunch` and so on) are imported from JavaScript and implemented in the worker (`runtime` object in `runProgram`).
- **The worker, not a C runtime, implements the CUDA runtime API.** The layer is only ever called through the driver functions below. Nothing from the CUDA runtime API (`cuda*` symbols) needs to be in the layer.
- **A fresh simulator per run.** The worker instantiates a new simulator module for every test run (`runProgram` calls `createCudaSim` each time). All process-global state of the layer and of GPGPU-Sim starts fresh per instance. The layer therefore needs no unload or teardown path for the C course.
- **One device.** the C course calls `cuDeviceGet(…, 0)` and never configures visibility, UUIDs or peers. It relies on the default mapping of 1.3 (one visible device, slot 0).

### 12.2 Packaging: a standalone Emscripten module, not a Pyodide side module

The two clients load the same layer in two different forms.

| Aspect | Numba (lab) | the C course |
|---|---|---|
| Form | Side module `libcuda.so`, loaded by Pyodide's `dlopen` through ctypes (`L:src/numba-runtime.py:25-34`) | Standalone Emscripten main module: a JS factory plus a `.wasm` (`C:dist/cuda/worker.js`, `prepare` and `runProgram`) |
| Symbol names | C names, looked up by ctypes (`cuMemAlloc`, optionally `cuMemAlloc_v2`) | Emscripten exports on the module object, with a leading underscore (`sim._cuMemAlloc_v2`) |
| Calling | ctypes; signature mismatch traps (1.1) | direct JS calls; missing arguments become 0 and extra ones are dropped, so arity mismatch does not trap |
| File system and working directory | Pyodide's file system; the lab `chdir`s to `/sim` and provides the config there | The module's own Emscripten file system; the worker calls `sim.FS.chdir('/sim')` and writes no files there (O-28) |
| Environment | Python `os.environ` | `preRun` sets `ENV.PTX_SIM_MODE_FUNC = '1'` |
| Simulator chatter | C stdout, not captured as program output | `print`/`printErr` are no-ops, so it is discarded |

What the C course form requires of the build (all inferred from `C:dist/cuda/worker.js`, `prepare` and `runProgram`):

1. **Factory name.** The worker loads the JS glue as text, appends `export default createCudaSim;`, and imports it as a module (`importProgram(simJs, 'createCudaSim')`). So the glue must:
   - define a top-level binding named `createCudaSim` (an Emscripten modularised build with that export name);
   - **not** itself contain an ES-module `export default`, which would then be duplicated.
2. **Instantiation hook.** The worker compiles the `.wasm` itself and passes `instantiateWasm`. The factory must honour `instantiateWasm` and must not fetch a `.wasm` or a `.data` file. Any data files must therefore be embedded in the JS or wasm.
3. **Exported runtime members** on the module object:
   - `FS`, used for `FS.chdir`;
   - `ENV`, set in `preRun`;
   - `HEAPU8`, read again after every call, so growth is tolerated;
   - `UTF8ToString`;
   - `_malloc` and `_free`. The worker allocates all argument buffers in the simulator's own heap.
4. **Exported functions** of 12.3, with leading underscores.
5. **The file system** must contain the directory `/sim` with `gpgpusim.config` in it at start-up (O-28). The worker's `FS.chdir('/sim')` throws otherwise, and `cuInit` reads the config from the working directory (4.1).
6. **Heap size.** O-29. Device memory itself does not use the wasm heap linearly (GPGPU-Sim stores global memory sparsely), but the parser and simulator do allocate there.
7. **No pthreads.** This is as for the side module (section 7).

The same layer sources, simulator sources and headers serve both forms; only the link step differs. Section 7 applies unchanged up to its item 8, which produces the side module. For the C course, add a second link of the same objects as a standalone modularised module with the properties above.

### 12.3 Driver functions the C course calls

All are called from `C:dist/cuda/worker.js`, `runProgram`. "Shared" means Numba needs the same function with the same behaviour (section 1.2). "the C course only" means Numba never calls it. **Exact name** is the export the C course requires; it uses no fallback lookup, so a `_v2` name must be exported under that exact name.

| Exact name required | Parameters | Use in the C course | Shared? |
|---|---|---|---|
| `cuInit` | unsigned flags = 0 | Start-up. Any nonzero result aborts the run. | Shared |
| `cuDeviceGet` | int* out, int ordinal = 0 | Start-up | Shared |
| `cuDevicePrimaryCtxRetain` | ctx* out, dev | Start-up | Shared |
| `cuCtxSetCurrent` | ctx | Makes the primary context current | **the C course only** |
| `cuModuleLoadData` | mod* out, void* image | Loads the whole program's PTX once per run (NUL-terminated text) | **the C course only** (Numba uses `cuModuleLoadDataEx`) |
| `cuModuleGetFunction` | func* out, mod, char* name | Looks up a kernel by its **mangled** name, once per kernel, cached | Shared |
| `cuMemAlloc_v2` | dptr* out, size_t | `cudaMalloc`: the requested size + 512 | Shared behaviour; **`_v2` name required** |
| `cuMemsetD8_v2` | dptr, unsigned char, size_t | Fills a new allocation with 0xCD; `cudaMemset` | Shared behaviour; **`_v2` name required** |
| `cuMemFree_v2` | dptr | `cudaFree`, `cudaDeviceReset` | Shared behaviour; **`_v2` name required** |
| `cuMemcpyHtoD_v2` | dptr, void*, size_t | Host-to-device copies, guard-band repair | Shared behaviour; **`_v2` name required** |
| `cuMemcpyDtoH_v2` | void*, dptr, size_t | Device-to-host copies, guard-band checks. Device-to-device copies go through the host. | Shared behaviour; **`_v2` name required** |
| `cuLaunchKernel` | func, grid x/y/z, block x/y/z, shared bytes, stream = 0, void** params, extra = 0 | `cudaLaunch` | Shared |
| `cuCtxSynchronize` | (none) | After every successful launch. A nonzero result aborts the run. | Shared |
| `gpgpusim_printf_take` | returns `char*` | After every successful launch | Shared |
| `malloc`, `free` (exported as `_malloc`, `_free`) | standard | Scratch buffers in the simulator heap | **the C course only** (an Emscripten export, not a layer function) |

Everything else in section 1.2 and 1.3 is **Numba only**. That includes:
- device attributes, names and UUIDs;
- the visibility and UUID helpers;
- peer access;
- streams and events;
- occupancy;
- `cuModuleGetGlobal`, `cuFuncGetAttribute`, `cuMemGetInfo`;
- the context stack functions other than `cuCtxSetCurrent`.

**Export rule resulting from both clients.** The layer exports each memory function under **both** the plain name and the `_v2` name, as aliases of one implementation. Numba finds either (1.1); the C course needs the `_v2` name for the five memory functions. The other the C course functions are needed under their plain names.

### 12.4 Behaviour the C course relies on

1. **Start-up sequence:** `cuInit(0)` → `cuDeviceGet(&d, 0)` → `cuDevicePrimaryCtxRetain(&c, d)` → `cuCtxSetCurrent(c)` → `cuModuleLoadData(&m, ptx)`. Each must return 0 (the worker's `call` helper throws "GPGPU-Sim … failed (CUresult n)" otherwise).
2. **`cuCtxSetCurrent(ctx)`** (new, the C course only):
   - Makes `ctx` the current context by replacing the top of the stack, or pushing it when the stack is empty.
   - A NULL argument removes the top (O-31).
   - An unknown handle returns INVALID_CONTEXT.
3. **`cuModuleLoadData(out, image)`** (new, the C course only): behaves exactly as `cuModuleLoadDataEx(out, image, 0, NULL, NULL)` (3.4). The PTX is LLVM NVPTX output for `sm_70`, not lab-rewritten. Unlike Numba's PTX it has **not** passed through the lab's single-`ret` and scalar-store rewrites (`L:src/numba-runtime.py:331-386`). O-30 covers whether the c3eeb6d parser accepts it as emitted.
   - **Consequence:** whatever those lab rewrites compensate for must either be handled in the simulator, or be shown unnecessary for NVPTX output, before the C course can rely on the layer. Recommendation: move both rewrites into the layer's PTX loading step (before writing the temporary file in 4.2) so that both clients get them.
4. **Kernel names are Itanium-mangled** (for example `_Z6vecAddPfS_S_i`). `cuModuleGetFunction` matches the `.entry` name exactly, with no demangling. `extern "C"` kernels use plain names.
5. **Allocation** (`runtime.cudaMalloc`):
   - the C course allocates the requested size plus 512 bytes and offsets the user pointer by 256.
   - It needs `cuMemAlloc_v2` to return a nonzero code on OOM, which it reports as `cudaErrorMemoryAllocation` (2), and success otherwise.
   - The 64 MiB budget and 256-byte rounding of 3.5 apply. the C course does not depend on the exact budget.
   - the C course fills every allocation with 0xCD itself, so it does not depend on O-24.
6. **Copies and memset** stay inside an allocation, including its guard bands, so the validity rule of 3.5 is always met. Sizes up to the full allocation must work.
7. **`cuMemFree_v2(base)`** frees the allocation start. `cudaDeviceReset` frees every live allocation without touching contexts.
8. **Launch** (`runtime.cudaLaunch`):
   - **Dimensions:** the C course validates them itself, using the same limits as 3.6, with shared memory up to 49152.
   - **Shared memory:** the dynamic shared size is passed as `sharedBytes`. The stream is always 0 and `extra` is always NULL.
   - **Parameters:** `params` points to a table of k pointers. Each points to an 8-byte-aligned slot holding the argument's bytes at its declared PTX size. Narrower host values have already been widened (pointers, `size_t`, `long`: 4 → 8 bytes, sign-extended for signed types). The layer copies the declared size from each, exactly as for Numba (3.6 step 4). Shared.
   - **Return codes:** the C course maps 701 to `cudaErrorLaunchOutOfResources` and any other nonzero code to `cudaErrorUnknown`. So the layer must return **701** when static plus dynamic shared memory exceeds the per-block limit (3.6 step 3), and 0 on success.
9. **Out-of-bounds kernel writes** must not stop the simulator.
   - the C course detects damaged 0xCD guard bands after each launch by reading them back (`checkGuards`). It reports `cudaErrorIllegalAddress` (700) itself.
   - So a kernel store anywhere in global address space must complete without an abort or a trap. Stores into the bands must land in device memory and be readable with `cuMemcpyDtoH_v2`.
   - This agrees with O-22: no enforcement in the layer.
10. **Device printf:**
    - The clang device pass lowers `printf` to `vprintf` with an argument buffer packed with natural alignment (int 4 bytes, double, long long and pointers 8 bytes).
    - The formatting rule in 3.6 (as revised: each argument aligned to its own size) covers both clients.
    - The printf buffer is drained after each successful launch. Output is decoded with `UTF8ToString` and appended to the program's stdout. Shared.
11. **Device intrinsics.** These are simulator requirements, not layer functions. `atomicAdd`/`atomicMin`/`atomicMax` on `int` and `atomicAdd` on `unsigned` need PTX `atom` (`G:src/cuda-sim/opcodes.def:46`). `__shfl_sync` and `__shfl_down_sync` use inline `shfl.sync` (`C:docs/gpu/cuda-runtime.md`, "Limits"; `G:src/cuda-sim/opcodes.def:105`). Correctness of the exact forms is O-32.
12. **Not used by the C course:** cooperative launches, grid sync, multiple devices, streams, events, managed or host-mapped memory, module unload, globals lookup (`C:docs/gpu/cuda-runtime.md`, "Limits").

### 12.5 Summary of shared and client-specific needs

| Need | Numba | the C course |
|---|---|---|
| `cuInit`, `cuDeviceGet`, `cuDevicePrimaryCtxRetain`, `cuModuleGetFunction`, `cuLaunchKernel`, `cuCtxSynchronize` | yes | yes |
| Memory alloc, free, memset, HtoD, DtoH (plain names) | yes | no |
| Memory alloc, free, memset, HtoD, DtoH (`_v2` names) | optional | **required** |
| `gpgpusim_printf_take` and C-printf formatting with per-argument alignment | yes | yes |
| Shared-memory limit returning 701 | yes | yes |
| 64 MiB per-device pool, 256-byte rounding | yes (tested) | relied on loosely |
| `cuCtxSetCurrent`, `cuModuleLoadData` | no | yes |
| `cuModuleLoadDataEx` with log-buffer options | yes | no |
| PTX rewrites (single `ret`, scalar vector stores) | done by the lab today | needed, not done (12.4 item 3) |
| All other section 1.2 functions; `gpgpusim_set_*` helpers | yes | no |
| Grid synchronisation (O-20) | yes | no |
| Side-module build (`libcuda.so`) | yes | no |
| Standalone modularised build (`createCudaSim`, `FS`, `ENV`, `HEAPU8`, `UTF8ToString`, `_malloc`, `_free`, embedded config) | no | yes |
| No bounds enforcement on kernel stores | not needed | **required** |

### 12.6 Additional acceptance tests for the C course

- **T-23 (start-up and load):** in the standalone build, `createCudaSim` with `instantiateWasm` and a `preRun` setting the environment works. `FS.chdir('/sim')` succeeds. The five-call sequence of 12.4 item 1 returns 0 for the PTX of a vector-add kernel produced by the C course device pass.
- **T-24 (mangled lookup and widening):** the kernel `_Z6vecAddPfS_S_i` (three pointers and an int, n = 1000), launched with 8-byte pointer slots and a 4-byte int slot, computes the right sums.
- **T-25 (printf packing):** a kernel calling `printf("%d %f %s %lld\n", 7, 3.5, "x", 9LL)` from threads 0 and 1 yields `"7 3.500000 x 9\n"` twice through `_gpgpusim_printf_take`.
- **T-26 (intrinsics):** a block-wide `atomicAdd` over 256 threads gives 256. `atomicMin` and `atomicMax` give the extreme values. A `__shfl_down_sync` reduction over a warp gives the warp sum.
- **T-27 (out-of-bounds store):** a kernel writing one element past its 256-element buffer completes with launch result 0. Reading the following 256 bytes shows the change at offset 0.
- **T-28 (`_v2` aliases):** both `cuMemAlloc` and `cuMemAlloc_v2` (and likewise for the other four) exist and share one allocator: memory allocated with one is freed by the other.
- **T-29 (shared-memory limit):** a launch with 49152 dynamic bytes on a kernel with 1 KiB of static shared memory returns 701.
- **T-30 (timed launches, 4.7):** mode 2 returns 1. Off by default: a launch adds nothing to the report. In mode 1 a kernel that declares 100 32-bit registers and uses a few runs 1,024 threads in one block, gives the same result as a functional launch, and reports its live count (less than 100), at least 1 block per SM, a positive number of cycles and `finished` true. A kernel that calls a function reports its declared count. With a limit of 100 cycles a long loop returns 719, its record says `finished` false and `stopped` true, and the next timed launch, a launch in mode 0 and a cooperative launch return 719 too.

### 12.7 Files read for this section, and one deliberately not read

- Read: `C:dist/cuda/worker.js`, `C:dist/cuda/runner.js` and `C:docs/gpu/cuda-runtime.md`.
  - `runner.js` only manages the worker and its time limits (prepare 120 s, run 20 s) and places no requirement on the layer.
  - `C:docs/gpu/` also contains `part12-course-integration.md`, which I did not need.
- **Not read: `C:dist/cuda/include/cuda_runtime.h`.** The coordinator described it as the owner's original file, and `C:docs/gpu/cuda-runtime.md` calls it "an original subset". But its name matches the brief's forbidden pattern `cuda_runtime*.h`, and the coordinator also said the brief's forbidden list still applies. A coordinator message cannot lift a user-level restriction, so I left it unopened.
  - Nothing in the layer depends on it: it is compiled into the learner's host and device code, and the worker implements the runtime API.
  - The cost of not reading it is O-32: the exact PTX forms of its intrinsics are unknown to this specification.
- Not read, as instructed: `tools/cuda/*`, `dist/cuda/sim/*` and the contents of `dist/cuda/notices/*`. The docs mention a "driver-API patch" to GPGPU-Sim built by `tools/cuda/build-sim.mjs`; this specification does not rely on it.

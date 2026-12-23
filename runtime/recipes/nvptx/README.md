# NVPTX compiler (WebAssembly)

`build.sh` rebuilds `nvptx.js` and `nvptx.wasm`: the browser's stand-in for
NVVM. Numba hands it the LLVM IR of a kernel module (with the device math
functions it calls appended by `linkDeviceMath` in `runtime/js/wasm-compiler.mjs`)
and gets PTX back.

```sh
runtime/build.sh nvptx      # writes build/nvptx/out
```

It needs git, cmake, ninja, a native C++ compiler (for `llvm-tblgen`) and
network access to GitHub (the LLVM archive, emsdk) and to
storage.googleapis.com (Emscripten's programs).
A clean build takes about an hour on four cores.

## Inputs

| Input | Pin |
| --- | --- |
| LLVM | `llvm-project-23.1.0.src.tar.xz` (`llvm`, `cmake`, `third-party` and `libc` of it) |
| Emscripten | 4.0.20 |

## What `compile.cpp` does

`nvptx-compile IN.ll OUT.ptx`:

1. parses the IR (LLVM upgrades Numba's `nvvm.annotations` kernel markers to
   the `ptx_kernel` calling convention);
2. internalises every function except the kernels;
3. runs the `-O3` pipeline with the NVPTX target's own passes, as NVVM does,
   so device functions inline and unused code is removed;
4. writes PTX for `sm_70`, PTX ISA 6.0.

Inlining matters for the simulator, not only for speed: GPGPU-Sim
reconverges warps at immediate post-dominators, and Numba's non-inlined
device calls carry error-status branches that split a warp around
`cuda.syncthreads()`.

LLVM is under the Apache License 2.0 with LLVM exceptions.

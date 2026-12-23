# Device math library

Numba's CUDA target lowers `math.sin`, `math.exp` and the other functions in
`numba/cuda/mathimpl.py` and `cudaimpl.py` to calls into NVIDIA's libdevice
(`__nv_sinf`, `__nv_exp`, ...). NVIDIA's library is not included here. This
recipe builds the same entry points from open-source libraries:

- [LLVM libc](https://libc.llvm.org/) (Apache-2.0 WITH LLVM-exception) for
  most functions. Its float and double implementations are correctly rounded
  or within a few ULP.
- musl (MIT), taken from Emscripten's copy, for the functions LLVM libc does
  not have yet: the double hyperbolics, `erf`, `erfc`, `tgamma` and `lgamma`.

`nv_math.cpp` maps each `__nv_*` name to its implementation, and `shims.cpp`
serves the C names musl calls from LLVM libc. The build links everything,
keeps only the `__nv_*` symbols, lowers `switch` statements (GPGPU-Sim cannot
run `brx.idx` jump tables), and `split.py` writes one self-contained IR
snippet per symbol. The compiler appends only the snippets a kernel needs.

## Build

Needs git, Python 3 and LLVM 18: its clang (with the NVPTX target),
`llvm-link` and `opt`. Other LLVM versions do not work: LLVM 19's `opt`
rejects the pass name `lowerswitch`, and LLVM 18's `llvm-link` cannot read
clang 19 bitcode. Verified with Ubuntu 24.04's LLVM 18.1.3; other LLVM 18
builds were not tried.

```sh
runtime/build.sh libm
```

It writes `build/libm/out/libm-nvptx.json`.

# Python packages

`build.sh` makes two files from the pinned source archives of `runtime/sources.json`:

- the Numba 0.68.1 package for Pyodide 0.27.7, with Numba's older CUDA front end;
- `llvmlite-ir.zip`, 13 files of llvmlite 0.50.0.

The NumPy package is Pyodide's own. `runtime/tools/pages.sh` fetches it and checks its SHA-256.

## Build

```sh
runtime/build.sh python-packages
```

The files are then in `build/python-packages/out`. `runtime/build.sh pages` compiles their Python files
ahead of time, adds our adapter to llvmlite and puts the results in `out/runtime`.

The build works on Linux x86-64 only. It downloads from GitHub, PyPI and the server from which `uv` gets
Python. Each input is pinned and checked before use:

| Input | Pin |
|---|---|
| Numba | the archive with two files taken out, see below |
| llvmlite | the archive of PyPI |
| Pyodide's build environment | `xbuildenv-0.27.7.tar.gz`, by SHA-256. It names the NumPy 2.0.2 whose headers the build uses |
| Emscripten | 3.1.58, by the hash of its files (`runtime/recipes/inputs.sh`) |
| Python | 3.12.13 from `uv`, with zlib 1.3.2. It runs the build and writes both files |
| Build tools | `build-tools.txt`, by SHA-256 |
| setuptools | `build-constraints.txt`. The recipe also reads the version in the finished package |

## The two files taken out of Numba

`numba/cuda/cuda_fp16.h` and `cuda_fp16.hpp` have terms of NVIDIA. The source archive does not hold
them, so the build never sees them. `normalize_zip.py` stops when one of them is in the package.
Numba reads the two files only when NVIDIA's compiler library compiles CUDA C++. This runtime does not
do that. The notice file inside Numba's package still describes the two files. The file is Numba's own,
and we left it as it is.

## Same bytes each time

A package is a ZIP file. A normal build writes the time and the file modes of the build machine into the
ZIP file. `normalize_zip.py` writes the ZIP file again with the names in order, one fixed time, two fixed
modes and one compression level. The content of the files does not change. The script stops when zlib is
not 1.3.2.

## The llvmlite files

| File | Why |
|---|---|
| `llvmlite/__init__.py`, `llvmlite/_version.py` | the package. Numba reads its version |
| `llvmlite/ir/`, 9 files | they write LLVM IR for the GPU |
| `llvmlite/utils.py` | not used, kept so that the Python part is whole |
| `llvmlite/LICENSE` | llvmlite's licence |

`llvmlite/binding/` needs LLVM itself as a library. `runtime/python/wasm-llvm-binding.py` takes its place
and calls our compiler. The C++ files of llvmlite are not in the package.

## After a change

Build twice in two folders and compare. Then write the new sizes and SHA-256 with
`node runtime/tools/assets.mjs` and run the tests.

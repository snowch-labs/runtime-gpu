# Prebuilt Python packages

Adapted from the Python course `vendor/README.md` at
`3ced65a29ad77df0ba77848019c8a0ee718bc3d7`. Paths now refer to this
component.

These three runtime inputs are not committed here: `scripts/assemble.mjs`
reads them from an inputs directory and checks each against `manifest.json`
(`prebuiltInputs`). Two of them are built by `build.sh` in this directory.

- Pyodide 0.27.7 comes from npm. The NumPy wheel comes from [Pyodide 0.27.7](https://github.com/pyodide/pyodide/releases/tag/0.27.7) and is checked against the npm package's lockfile.
- The Numba wheel is a Pyodide build of [Numba 0.68.1](https://github.com/numba/numba/tree/0.68.1), which includes the legacy CUDA frontend, without NVIDIA's two CUDA headers. The wheel includes its license.
- `llvmlite-ir.zip` holds 13 files of [llvmlite 0.50.0](https://github.com/numba/llvmlite/tree/v0.50.0) under `llvmlite/` (below). The runtime assembly adds the binding adapter from `src/wasm-llvm-binding.py`.

## Build

```sh
scripts/build.sh python-packages WORKDIR   # or: recipes/python-packages/build.sh WORKDIR/python-packages
```

`build.sh` writes both files to `WORKDIR/python-packages/out`;
`scripts/build.sh` copies them to `WORKDIR/inputs`, where `scripts/test.sh`
reads them, and `scripts/check.mjs python-packages WORKDIR` compares them
with `manifest.json`. Set `EMSDK_DIR` to reuse an emsdk directory (it is
checked against the same pins) and `XBUILDENV_DIR` to keep the cross-build
environment (about 220 MB with its host NumPy and SciPy) outside the work
directory. Linux x86_64 only, like the Emscripten pin.
Network: PyPI, GitHub and uv's CPython download.

Pinned, and checked before use:

| Input | Pin |
| --- | --- |
| Numba source | PyPI sdist `numba-0.68.1.tar.gz`, sha256 `9de46181…` |
| llvmlite source | PyPI sdist `llvmlite-0.50.0.tar.gz`, sha256 `f2a2cd6e…` |
| Pyodide cross-build environment | `xbuildenv-0.27.7.tar.gz` (Pyodide 0.27.7 release), sha256 `dec5c694…`; it pins the host NumPy 2.0.2 whose headers the build compiles against |
| Emscripten | 3.1.58 through emsdk `5ae2b467…`, install tree checked (`recipes/inputs.sh`), the same pin as the gpgpu-sim recipe |
| CPython | 3.12.13, uv-managed (python-build-standalone 20260718), with zlib 1.3.2: it runs pyodide-build and writes both archives |
| Build tools | `build-tools.txt`: pyodide-build 0.27.3, wheel 0.45.1, pip 26.3.1 and their dependencies, installed with `--require-hashes` |
| Isolated build environment | `build-constraints.txt`: setuptools 84.2.1, also checked in the wheel's `WHEEL` file |

`build.sh` runs `pyodide xbuildenv install` and `pyodide build` (with
`NUMBA_DISABLE_OPENMP=1 NUMBA_DISABLE_TBB=1`) on the extracted sdist, then:

1. `remove_nvidia_headers.py` removes `numba/cuda/cuda_fp16.h` and
   `numba/cuda/cuda_fp16.hpp` (CUDA Toolkit headers under NVIDIA's licence)
   by path: their entries are skipped by offset and never decompressed, and
   `RECORD` loses their two lines. Numba reads them only when NVRTC compiles
   CUDA C++ for linking, which the runtime does not do.
2. `normalize_zip.py wheel` rewrites the wheel with every entry's content
   unchanged, and checks `RECORD` against the result.
3. `normalize_zip.py llvmlite` takes the 13 files from the llvmlite sdist.

`normalize_zip.py` fixes everything in the container that does not come from
the members' bytes:

- order: sorted by name (in the wheel, `.dist-info/` last and `RECORD` last
  of all);
- timestamps: 1980-01-01 00:00:00 for every entry;
- attributes: Unix, mode 0644, or 0755 for entries that were executable (the
  twelve extension modules and `numba-0.68.1.data/scripts/numba`); no extra
  fields, comments or data descriptors;
- compression: deflate level 9 with zlib 1.3.2 (the script stops under any
  other zlib).

The script under zlib 1.3 (CPython 3.12.3 and 3.13.18) gave the same bytes
for both archives, but only 1.3.2 is pinned.

### Why earlier rebuilds did not match

The Numba wheel `e7a0f9f6…`, pinned before this recipe, and a rebuild with
the commands of the earlier README (`05a652f4…`) have the same 818 members
with the same bytes, and the same compressed data. Only the ZIP metadata
differs: `wheel pack` stamps each entry with the time of the build (no
`SOURCE_DATE_EPOCH` was set) and keeps file modes that depend on the umask
of the build (0600/0700 in the earlier build, 0644/0755 in the rebuild).
Both give `7511ede2…` after `normalize_zip.py wheel`.

`llvmlite-ir.zip` (`7c1ba9d8…`) was copied from the Python course without a
script; its 14 members match the sdist, but its order, timestamps and modes
came from the machine that made it, so no rebuild matched it. The rebuild
with 13 members had left out `LICENSE.thirdparty`; this recipe settles on
13 (below), now as a fixed list.

## llvmlite members

The runtime imports llvmlite only through `src/numba-runtime.py`
(`from llvmlite import ir`) and Numba, with the zip on `sys.path`
(`src/wasm-compiler.mjs`); `llvmlite.binding` is `src/wasm-llvm-binding.py`.

| Member | Why |
| --- | --- |
| `llvmlite/__init__.py`, `llvmlite/_version.py` | the package; Numba checks `llvmlite.__version__` on import |
| `llvmlite/ir/` (9 modules) | `llvmlite.ir`, which Numba's CUDA target uses to emit LLVM IR |
| `llvmlite/utils.py` | not imported by the runtime or Numba's runtime code; kept as the third of llvmlite's three top-level Python modules (695 bytes), so the zip is the whole pure-Python package apart from `binding/` and `tests/` |
| `llvmlite/LICENSE` | llvmlite's BSD 2-clause licence, which redistribution of these files requires |

Not included: `LICENSE.thirdparty`. It is the Apache 2.0 licence with LLVM
exceptions for LLVM code in llvmlite's source tree; in the sdist that code
is only in `ffi/` (`memorymanager.cpp`, `memorymanager.h`,
`newpassmanagers.cpp`), the C++ binding library, none of which is in the
zip. Also not included: `binding/` (replaced by the adapter), `tests/` and
the build files.

## Numba wheel notes

The wheel's `LICENSES.third-party` (Numba's own notice file) still describes
the removed headers; it is left unchanged. The browser adapter selects NVPTX64
layouts and compiles for compute capability 7.0. After a change to the
recipe, build twice in different directories, update the checksums in
`manifest.json` (`prebuiltInputs`, and `runtime.files` for
`runtime/llvmlite.zip` and the wheel) and run `scripts/test.sh`.

The wheel runs programs with Numba's legacy CUDA target; it is not a Numba-CUDA-MLIR build. A lab can register the module under further names with the `moduleAliases` device configuration (see the component README); the Python course's preset registers `numba_cuda_mlir` so that programs written for Numba-CUDA-MLIR import the same API (see the [the Python course migration notes]((a private address))).

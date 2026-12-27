# GPGPU-Sim as a library for x86-64 Linux

`build.sh` builds GPGPU-Sim and the driver layer of [`../gpgpu-sim`](../gpgpu-sim/README.md) as a
shared library, for programs in the C set of runtime-linux (Debian 12, glibc 2.36). No release of
this repository holds it.

```sh
runtime/build.sh gpgpu-sim-linux                                  # from the root of the repository
runtime/tools/provenance-check-linux.sh build/gpgpu-sim-linux
tests/linux/run.sh build/gpgpu-sim-linux
```

| Output | What it is |
| --- | --- |
| `libsimulated-gpu.so` | the driver layer and the simulator. It exports the functions of `sim_driver.h` and nothing else |
| `gpgpusim.config` | the settings, the same bytes as in the WebAssembly build |
| `record/` | the parsers that Bison and Flex wrote, the link map, the Debian packages of the compiler, and Debian's headers that a file used |

It needs what the WebAssembly build needs, except Emscripten, and Docker. The archives, the patches of `../gpgpu-sim`,
`driver/` and the versions of Bison and Flex are those of the WebAssembly build. **No NVIDIA file is
used**, and `build.sh` stops when the archive holds one of the three files that GPGPU-Sim derives
from them.

The compiler is Debian 12's own GCC 12.2, in a container of the image `buildpack-deps:bookworm`,
pinned by digest. The image holds the compiler, so the build installs nothing, and the container
has no network. `build.sh` also checks the versions of the packages. A build takes about two minutes
on four cores. Two builds in different folders give the same bytes.

## What differs from the WebAssembly build

- glibc declares `isnanf` as a function, so `driver/include/cuda-math.h` does not define its own there.
- `driver/layer/driver.cc` puts the number of the process in the name of its temporary file,
  because two programs may run at the same time.
- `patches/0001` takes out the simulator's handlers for `SIGSEGV` and `SIGABRT`. They would catch the
  faults of the learner's own program and print a backtrace of the simulator.
- The build string in the simulator says `linux-driver`.
- The library links with the C and C++ libraries that are in Linux: it needs `libstdc++.so.6`,
  `libgcc_s.so.1`, `libm.so.6` and `libc.so.6`. zlib 1.3.1 is inside, from the pinned archive.

A program starts the simulator in a folder that holds `gpgpusim.config`, with
`PTX_SIM_MODE_FUNC=1` in its environment. Results are those of a model GPU. They say nothing about
the speed of a real one.

## Tests

`tests/linux/run.sh` runs the driver's and the patches' tests of the WebAssembly build against the
library, and the checks of `tests/sim-units` linked with the same objects.

## Licences

[`notices-draft`](notices-draft/README.md) lists what goes into the library and
holds draft notices, made by `notices.py`. The owner has not approved them.

## What the author read

An AI session wrote this recipe, its patch and the changes that it needed in `../gpgpu-sim`, on
2026-12-27, directed by the owner of this repository. It read this repository's recipes, driver,
tests and notes, and of GPGPU-Sim, from the archive with the files taken out: the `CMakeLists.txt`
files of `src/cuda-sim`, `src/gpgpu-sim` and `src/intersim2`, `version.in`, the start of
`statwrapper.cc`, the lines of `instructions.cc` that name `isnanf`, and the part of `gpu-sim.cc`
that the patch changes. It opened none of the three files that GPGPU-Sim derives from NVIDIA's,
and no header or package of NVIDIA.

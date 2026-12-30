# GPGPU-Sim as a library for x86-64 Linux

`build.sh` builds GPGPU-Sim and the driver layer of [`../gpgpu-sim`](../gpgpu-sim/README.md) as a
shared library, for programs in the C set of runtime-linux (Debian 12, glibc 2.36). A release serves the
files in `linux/`, with their notices in `licences/linux/`. No page of this repository uses them.

```sh
runtime/build.sh gpgpu-sim-linux                                  # from the root of the repository
runtime/tools/provenance-check-linux.sh build/gpgpu-sim-linux
tests/linux/run.sh build/gpgpu-sim-linux
node tests/linux/browser.mjs SITE v0.2.0-rc.3 build/gpgpu-sim-linux    # SITE: see that file
```

| Output | What it is |
| --- | --- |
| `libsimulated-gpu.so` | the driver layer and the simulator. It exports the functions of `sim_driver.h` and nothing else |
| `gpgpusim.config` | the settings, the same bytes as in the WebAssembly build |
| `gpucc` | builds a C++ program with GPU kernels: `gpucc add.cu -o add` |
| `gpu.h` | the words of CUDA C++ that such a program uses |
| `gpu-host.o` | the CPU's side of these words. It is linked into each program |
| `LICENSE` | the MIT licence of `gpucc` and of the driver layer |
| `MIT-0.txt` | the licence of `gpu.h` and `gpu-host.o`, which go into every program. It asks for nothing |
| `record/` | the parsers that Bison and Flex wrote, the link map, the Debian packages of the compiler, and Debian's headers that a file used |

It needs what the WebAssembly build needs, except Emscripten, and Docker. The archives, the patches of `../gpgpu-sim`,
`driver/` and the versions of Bison and Flex are those of the WebAssembly build. **No NVIDIA file is
used**, and `build.sh` stops when the archive holds one of the three files that GPGPU-Sim derives
from them.

The compiler is Debian 12's own GCC 12.2, in a container of the image `buildpack-deps:bookworm`,
pinned by digest. The image holds the compiler, so the build installs nothing, and the container
has no network. `build.sh` also checks the versions of the packages. A build takes about two minutes
on four cores. Two builds in different folders give the same bytes.

This project is independent. NVIDIA did not make, approve or support it. "CUDA" and "NVIDIA" only
describe what is taught and what the words of `gpu.h` belong to. The simulator models no product, and says
nothing about the speed of one.

## What differs from the WebAssembly build

- glibc declares `isnanf` as a function, so `driver/include/cuda-math.h` does not define its own there.
- `driver/layer/driver.cc` puts the number of the process in the name of its temporary file,
  because two programs may run at the same time.
- `patches/0001` takes out the simulator's handlers for `SIGSEGV` and `SIGABRT`. They would catch the
  faults of the learner's own program and print a backtrace of the simulator.
- `patches/0002`: the simulator no longer makes a folder `checkpoint_files` where the program runs.
- The build string in the simulator says `linux-driver`.
- The library links with the C and C++ libraries that are in Linux: it needs `libstdc++.so.6`,
  `libgcc_s.so.1`, `libm.so.6` and `libc.so.6`. zlib 1.3.1 is inside, from the pinned archive.

The simulator reads `gpgpusim.config` from the folder in which it starts, with `PTX_SIM_MODE_FUNC=1`
in the environment. `gpu-host.c` sees to both.

## Programs in C++ (`programs/`)

`gpucc`, `gpu.h`, `gpu-host.o`, the library and its settings stand in one folder, anywhere.
`gpucc` has Clang make PTX from the kernels and compile the rest for the CPU, and takes `.c` files
too, which GCC compiles. Clang 14 without a CUDA toolkit is enough.

| Words | |
| --- | --- |
| Kinds of functions and memory | `__global__`, `__device__`, `__host__`, `__shared__` |
| In a kernel | `threadIdx`, `blockIdx`, `blockDim`, `gridDim`, `__syncthreads()`, and `atomicAdd`, `atomicExch`, `atomicMin`, `atomicMax` and `atomicCAS` for the types of the programming guide with 32 and 64 bits |
| On the CPU | `kernel<<<blocks, threads>>>(...)`, `dim3`, `cudaMalloc`, `cudaFree`, `cudaMemcpy`, `cudaMemset`, `cudaDeviceSynchronize`, `cudaGetLastError`, `cudaGetErrorString` |

Not there: streams, events, textures, `printf` in a kernel, `__constant__`, and more than one GPU.

A mistake gives a message in words on standard error, and the error number of the public list. After
every kernel the program looks at 256 bytes behind each array. A kernel that wrote there is told with
its argument, type and index, as runtime-gpu's page does. A write further away, a write before the
array and a read past the end are not seen. Blocks run one after another, so a race between two
blocks never shows. A kernel that never ends runs until the program is stopped.

Results are those of a model GPU. They say nothing about
the speed of a real one.

## Tests

`tests/linux/run.sh` runs the driver's and the patches' tests of the WebAssembly build against the
library, and the checks of `tests/sim-units` linked with the same objects. `tests/linux/browser.mjs`
builds and runs the programs of `tests/linux/programs`, right and wrong ones, in a released
runtime-linux in Chromium.

## In runtime-linux

[`RUNTIME-LINUX.md`](RUNTIME-LINUX.md) is the plan for carrying these files there.

## Licences

[`NOTICES.md`](NOTICES.md) lists what goes into the library. The texts are in `licences/linux/`, made by `notices.py`.

## What the author read

An AI session wrote this recipe, its patch and the changes that it needed in `../gpgpu-sim`, on
2026-12-27, directed by the owner of this repository. It read this repository's recipes, driver,
tests and notes, and of GPGPU-Sim, from the archive with the files taken out: the `CMakeLists.txt`
files of `src/cuda-sim`, `src/gpgpu-sim` and `src/intersim2`, `version.in`, the start of
`statwrapper.cc`, the lines of `instructions.cc` that name `isnanf`, and the part of `gpu-sim.cc`
that the first patch changes, and the functions that the second one and patch 0024 change. For `gpu.h` and
`gpu-host.c` it read the public CUDA C++ Programming Guide and the list of error numbers in the public
documentation of the runtime, both as web pages, and this project's own trial of these files.
For the functions that Clang calls by itself it read the code that Clang 14 makes from a program with two
kernels and one variable: the calls, the types, and which value stands where. `tests/linux/clang-calls.sh` shows it
again and checks it. The parameters of `cudaConfigureCall` are not in that code, which only repeats what `gpu.h`
declares. They are those of the guide's section "Execution Configuration".

The first version of `gpu-host.c`, of the same day, said that these functions came from "the undefined names"
in Clang's objects. That was not the whole of it. Names show no parameters. The parameters, their meanings and the layout of
the record came from the trial, whose session wrote down no other source, and from what an AI model already
knew. The file now holds only what Clang's output and the guide show, and has no names for the rest. The session opened none of the three files that GPGPU-Sim derives from NVIDIA's,
and no header or package of NVIDIA.

Until 2026-12-29 `gpu-host.c` and `gpu-host.o` were called `gpu-direct.c` and `gpu-direct.o`, the names that
release v0.1.0-rc.4 and the clean-room record use. The name looked like GPUDirect, a registered trademark of
NVIDIA and the name of an NVIDIA technology that this file has nothing to do with, so it was changed. The
content did not change.

# runtime-gpu

Runs Python programs that use Numba's CUDA support, in a browser, on a simulated GPU. Courses use it
so that a learner needs no GPU and no installation. The page gets the output, the results and what
the GPU was asked to do.

This is an independent project. NVIDIA did not make, sponsor or endorse it.
NVIDIA and CUDA are trademarks or registered trademarks of NVIDIA
Corporation, used here only to say what the software works with.

`runtime-gpu` runs Python programs that use Numba's CUDA support, in a
browser, on the GPGPU-Sim simulator. It contains no NVIDIA driver, compiler,
library or header. It is not a replacement for NVIDIA's driver on a real GPU,
and its times are not those of a real GPU. How the driver layer was written,
and what is not known: [`docs/clean-room/`](docs/clean-room/corrections.md).

**AI sessions wrote the driver layer, its specification, the patches and the notes, under the owner's
direction.** [corrections.md](docs/clean-room/corrections.md) says what their authors read, what a
comparison with other files found, and what nobody knows.

This repository holds source only. The built runtime, with the complete source of every part, is on the
[releases page](https://github.com/snowch-labs/runtime-gpu/releases).

## What happens when a program runs

1. Python and NumPy run in the browser, with [Pyodide](https://pyodide.org).
2. Numba turns each kernel into LLVM's own language.
3. LLVM, built for the browser, turns that into PTX, the instructions of a GPU.
4. The driver layer hands the PTX to GPGPU-Sim, which works out each instruction for each thread.

A course starts all this through a frame. [INTERFACE.md](runtime/js/INTERFACE.md) describes it.

## What is inside

| Part | Version | Licence |
|---|---|---|
| Page code, driver layer, adapters | this repository | MIT |
| The same driver layer and simulator as a library for x86-64 Linux, with `gpucc` and `gpu.h` for C programs | this repository; pieces of GCC 12.2 and glibc 2.36 | as the parts; GPL-3.0-or-later with the GCC Runtime Library Exception; LGPL-2.1-or-later with a permission to link; `gpu.h`: MIT-0 |
| GPGPU-Sim, with our patches and without the files that came from NVIDIA | commit `c3eeb6d` | BSD-3-Clause; the parsers that Bison wrote: GPL-3.0-or-later with the Bison exception |
| LLVM, for PTX | 23.1.0 | Apache-2.0 with the LLVM exception |
| Maths for the device, from LLVM's C library and musl | 23.1.0, and Emscripten 4.0.20's musl | Apache-2.0 with the LLVM exception; MIT |
| Pyodide | 0.27.7 | MPL-2.0 |
| Python | 3.12.7 | PSF-2.0, with more licences for its parts |
| NumPy | 2.0.2 | BSD-3-Clause, with more licences for its parts |
| Numba, without two header files that came from NVIDIA | 0.68.1 | BSD-2-Clause |
| llvmlite, 13 files | 0.50.0 | BSD-2-Clause |
| Emscripten's support code | 3.1.58 and 4.0.20 | MIT and others |
| libffi, bzip2, zlib, hiwire | in the notices page | each its own |

`release/components.json` has the full list, and `licences/` the texts.

## Limits

**Read this before you write a lesson.** A program that runs here is not shown to run, to give the
same result or to be as fast on a real GPU.

What is refused, with a message that says so:

- **Python types that Numba's CUDA support does not know,** such as lists and dictionaries in a kernel.
- **GPU instructions that nobody has tested in this simulator.** `cuda.syncthreads_count`, `_and` and
  `_or` are refused too.
- **Device functions without a version here,** such as `j0f`.
- **More than 1,024 threads in a block,** and more than 1,048,576 threads in one launch.
- **More than 64 MiB of memory on one simulated GPU, and more than 64 MiB of managed memory.** Each array takes
  256 bytes more than its size. Managed memory has its 64 MiB apart from the GPUs' memory. It is taken at
  the first managed array, below the 504 MiB up to which the simulator takes an address as GPU memory, so a
  program that holds more than about 400 MiB before its first managed array may find none.
- **More than two GPUs.**
- **More than 80 blocks in a cooperative launch.**
- **Mapped memory, sharing between processes, and linking of CUDA C.** Numba's CPU
  compiler, CuPy and cffi are not there either. Managed memory (`cuda.managed_array`) works, in the browser only:
  the library for Linux refuses it.

What is **not** noticed:

- **Most wrong writes.** Only a write in the first 256 bytes after the end of an array that the program
  allocated on the device is noticed, after the kernel has ended. A write further away, before the start or inside another array is
  not. Nor is one that writes the byte `0xCD`, which is there already.
- **Every wrong read,** and wrong use of shared or local arrays.
- **The speed of a real GPU.** With `cycles: true` a launch runs in GPGPU-Sim's timing model, and its cycles are cycles of
  this model GPU. That is slow (about 5,000 cycles a second with many warps), a launch may run at most 500,000 cycles, and
  only one simulated GPU, not with `counts`, and only the first 64 launches of a run carry cycles. Without `cycles` there is no
  model of time. Streams run one after the other. The times in the trace are the browser's.
- **When a real GPU would move pages of managed memory.** In the modelled timeline a page moves to the GPU before
  a kernel that gets its array, and back after the CPU waits for the kernel that wrote it. The runtime cannot see the CPU
  read a page, so it counts every page that a kernel wrote as read. See "Timeline" in INTERFACE.md.
- **How full the GPU would be.** `cuda.cg_max_blocksize` and similar answers come from fixed numbers for one
  kind of GPU with 108 cores. They leave out registers and shared memory.

What a program shows is cut at 16,384 characters, and an error text at 4,500.

**A program starts again for each kernel that has no PTX yet.** The learner sees only the last start. See
"Run" in INTERFACE.md.

### Memory and devices

- A tab needs about 300 MB when the runtime is ready. While the compiler loads, it needs 610 to 650 MB
  for a moment. This was measured in Chrome on a computer, without a saved copy.
- About 15 MB are loaded before the first run, and about 10 MB more for the compiler, if the server compresses the files.
- On a device with little memory, or after the browser closed the page once, the compiler loads only when a
  kernel needs it.

| Tried | Ready after | A run after that |
|---|---|---|
| An Android 16 phone with 8 cores, Firefox 162, first opening | 5.1 s | 0.14 to 0.20 s |
| The same phone, second opening | 3.4 s | 0.16 to 0.32 s |

On that phone most files were probably stored already, so this is not the time of a first download.
**Not tried:** a phone with little memory, Safari, a true first download on a phone, and a screen
reader. The automatic tests use Chrome on a computer.

## What is where

| Path | What |
|---|---|
| `runtime/build.sh` | From the pinned archives to the files that a page loads |
| `runtime/sources.json` | Every archive: address, size, SHA-256, and how it was checked |
| `runtime/recipes/gpgpu-sim/` | The driver layer, the patches and the build of the simulator |
| `runtime/recipes/gpgpu-sim-linux/` | The simulator as a library for x86-64 Linux, for runtime-linux. No page here uses it |
| `runtime/recipes/nvptx/`, `libm/`, `python-packages/` | The compiler, the device maths, and Numba with llvmlite |
| `runtime/js/`, `runtime/python/` | The page's side, and the code that joins Numba to the simulator |
| `runtime/tools/` | Checks the tools, takes files out of archives, collects sources, lists release files |
| `docs/clean-room/` | The specifications and notes of the driver layer and the patches, and what is wrong or missing in them |
| `release/` | The version, every part with its licences and sources, the built files and their SHA-256, and what the site serves |
| `tools/release/` | Makes, publishes, watches and takes down a release. See [its README](tools/release/README.md) |
| `tests/` | See "Test" |

No binary and no third-party archive is in git. Three files of GPGPU-Sim and two of Numba came from
NVIDIA. The build uses archives without them. `runtime/tools/cut_down.py` makes these archives by file name
and never opens the files that it takes out.

## Build

On Ubuntu 24.04, x86-64, with Node 22:

```sh
sudo apt-get install --no-install-recommends bison flex clang-18 llvm-18 cmake ninja-build
pipx install uv==0.11.32
runtime/build.sh
```

The library for Linux also needs Docker.

The result is in `out/runtime/`. The compiler takes half an hour to a few hours, everything else about ten minutes.
Two of the source archives are shortened. The build makes them from GPGPU-Sim's git repository and from Numba's archive,
unless they are in `downloads/` already, for example from the release that `runtime/sources.json` names. A release also
holds Debian's source of GCC and glibc, taken from an archive of runtime-linux of 790 MB. The build checks every SHA-256.

The same tools give the same bytes each time. `runtime/tools/versions.txt` lists them, and the build stops when one
differs. For a test only, `ALLOW_OTHER_TOOLS=1` turns the stop into a warning.

To make the files of a release here, also run:

```sh
node runtime/tools/assets.mjs            # update release/assets.json, then commit it
runtime/tools/collect-source.sh          # gather the source files, check the licence texts
```

## Test

```sh
node --test tests/tree.test.mjs tests/frame.test.mjs tests/session.test.mjs     # no build needed
node --test tests/*.test.mjs                                   # also the driver, the patches and the simulator
runtime/tools/provenance-check.sh build/gpgpu-sim              # nothing from NVIDIA went into the simulator
runtime/tools/provenance-check-linux.sh build/gpgpu-sim-linux  # nor into the library for Linux
python3 -B -m unittest discover -s tools/release
npm ci --prefix tests/browser                                  # once
runtime/tools/collect-source.sh own                            # needs a clean commit
python3 -B tools/release/make.py folder out/runtime out/source v0.1.0-rc.1 "$(git rev-parse HEAD)" made
export CHROMIUM=/usr/bin/google-chrome
node tests/browser/check.mjs made/site                         # starts, saved copies, bad networks
node tests/browser/programs.mjs made/site                      # programs, with Numba's own examples
python3 -B tools/release/takedown_dry_run.py made/site
```

## For reviewers

A pull request can change the tests that it must pass, and one from a fork can do that too. A green check says
nothing about a change to the check itself. **A person must read every change under `tests/` and `.github/`,** and ask
why each changed or removed case is right.

A change to the driver layer, to a patch, to the two files of the device maths, or to `gpu.h` and `gpu-host.c` needs a new comparison with the three
files of GPGPU-Sim, by a session that did not write the change. The one who writes the change never opens them.

## Before a release

[RELEASE-TODO.md](RELEASE-TODO.md) lists what is still missing.

## Licence

The original work here is under the MIT licence, in `LICENSE`, except the files that go into learners' programs: `gpu.h`
and `gpu-host.c` in `runtime/recipes/gpgpu-sim-linux/programs/`, and the example programs in `tests/linux/programs/`, are
under MIT-0, in `runtime/recipes/gpgpu-sim-linux/programs/MIT-0.txt`. Every other part keeps its own licence. Each release
carries the complete source of every part, and a list of what was taken out of GPGPU-Sim and Numba.

`frame.html`, `frame.mjs`, `sw.js`, `download.mjs`, the frame's tests and the tools in `tools/release/` began as files of
`snowch-labs/runtime-linux` and `snowch-labs/runtime-riscv`, which are MIT too. Each one says so. The programs in
`tests/numba-docs/` come from Numba's documentation, under Numba's licence.

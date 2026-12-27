# Draft notices for the simulator as a library for Linux

**Drafts. The owner approved the texts as drafts on 2026-12-27, as they are at commit `09fcd68`. That is not a
yes to a release: no release holds these texts or the files that they are about.** `runtime/recipes/gpgpu-sim-linux/notices.py` makes the texts from the pinned archives
and from a build, with the tool that makes the texts of the WebAssembly build.

## What goes into `libsimulated-gpu.so`

| Part | Licence | Text | In the WebAssembly build |
| --- | --- | --- | --- |
| GPGPU-Sim, commit c3eeb6d, files taken out, 23 patches and three for Linux | BSD-3-Clause, also BSD-2-Clause, MIT and public domain in single files | `gpgpu-sim.txt` | the same, without the patches for Linux |
| Our driver layer | MIT | the repository's `LICENSE` | the same |
| Three parsers that GNU Bison 3.8.2 wrote | GPL-3.0-or-later with the Bison exception 2.2 | `bison.txt` | the same |
| Three scanners that Flex 2.6.4 wrote | Flex puts no terms on them | `flex.txt` | the same |
| zlib 1.3.1 | Zlib | `zlib.txt` | the same |
| Start-up code of GCC 12.2 (`crtbeginS.o`, `crtendS.o`), and code from the headers of its C++ library | GPL-3.0-or-later with the GCC Runtime Library Exception 3.1. Single headers also hold notices of Hewlett-Packard, Silicon Graphics and Boost (BSL-1.0) | `gcc-and-glibc.txt` | no: Emscripten's libraries instead |
| Two small objects of glibc 2.36 (`crti.o`, `crtn.o`) | LGPL-2.1-or-later with a permission to link | `gcc-and-glibc.txt` | no: musl instead |

`gpgpusim.config` has the bytes of the WebAssembly build's file: GPGPU-Sim, BSD-3-Clause. The library
loads `libstdc++`, `libgcc_s`, `libm` and `libc` from Linux. They are not inside it.

The compiler also read headers of which no code is inside: the C++ library's parallel algorithms
(Apache-2.0 with the LLVM exception), and constants and types of Linux (GPL-2.0 with the note on
system calls).

Not inside, as in the WebAssembly build: the three files that GPGPU-Sim derives from NVIDIA's, the rest
of `libcuda/`, `libopencl/`, the power model of `src/accelwattch`, and any header or library of NVIDIA.
`runtime/tools/provenance-check-linux.sh` checks this, and that the link took no other object of Debian.

## The files beside it

`gpu.h`, `gpucc` and `gpu-direct.o` (from `gpu-direct.c`) are this project's own, under the MIT licence in
`LICENSE`. A program that `gpucc` builds holds the learner's code and its PTX, with small functions of
`gpu.h` in both, `gpu-direct.o`, the start-up code of the C library and GCC that every program in Linux
holds, and code of the C++ library's headers if the program uses them (GCC's exception covers it). It
loads the library and does not hold it. Who hands on such a program owes the MIT notice for our two
files. Who hands on the library too owes all these texts.

## Conditions for a release

1. All these texts and `LICENSE` stand beside the library, linked from the notices page, and go into Linux
   with it, to the same folder. So a learner who hands on a program has them.
2. On **each** release that carries the library, of runtime-gpu and of runtime-linux, as files: `gpgpu-sim-c3eeb6d-files-removed.tar.gz`,
   `gpgpu-sim-files-removed.txt`, `zlib-1.3.1.tar.gz`, and this repository at the commit of the build
   with `out/record/parsers` of this build (all three parsers and scanners), the link map and
   the build's instructions.
3. The source of GCC 12.2.0-14+deb12u1 and glibc 2.36-9+deb12u15 on each such release, or the owner's recorded
   decision that a release of runtime-gpu relies on the permissions instead. The release of
   runtime-linux v0.2.0-rc.3 holds both in `complete-corresponding-source.tar.gz`. A later disk with
   other versions needs the library built again, or their source added.
4. The source stays as long as the library is served.
5. A new independent review of the exact files, and the owner's yes.

## The reviews

On 2026-12-27 an independent automated reviewer, who wrote none of this, looked at four commits. It held
`8a9f95b` and `d661af2`, and passed `a705d57` and `911fd17`. What it found in the files and these texts is
repaired. After that the branch took in the work of runtime-gpu v0.1.0-rc.3 (patch 0023, the driver's timing
mode and other settings), so the library is another one. A pass counts only for the exact files that were
reviewed: task 96 of the project names them. The reviews found that the conditions of GCC's exception hold
for this build: its files carry the exception, the simulator is not based on GCC's library, all objects
come from GCC 12.2 without link-time code, and GNU binutils linked them. On the owner's word of
2026-12-27, "Ensure we comply with all license terms", the project relies on the exception only
because and as long as that is so. A review is technical evidence, not a legal opinion.

## For the owner to decide

1. Any release that carries the files, with the final texts.
2. `gpu.h` and `gpu-direct.o` are in every program that a learner builds. MIT asks to keep our notice when
   the program is handed on. MIT-0 or 0BSD would ask nothing. The files are MIT until the owner says otherwise.
3. The wider reliance on GCC's exception: the decision of 2026-12-21 in the shared licensing record names only two
   objects of GCC 14. Before a release the record needs this one too.

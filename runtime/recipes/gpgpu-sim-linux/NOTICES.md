# Notices for the simulator as a library for Linux

The texts are in `licences/linux/`. `notices.py` makes them from the pinned archives and from a build, with the tool that
makes the texts of the WebAssembly build. The owner approved them as drafts on 2026-12-27, as they were at commit
`09fcd68`. Since then two things changed: `gcc-and-glibc.txt` says where the source is on a release, and the full texts of
GPL-3.0 and LGPL-2.1, `MIT-0.txt` and `MIT.txt`, the repository's `LICENSE`, stand beside it. **Merging the pull request of a release is the owner's yes to that release.**

## What goes into `libsimulated-gpu.so`

| Part | Licence | Text | In the WebAssembly build |
| --- | --- | --- | --- |
| GPGPU-Sim, commit c3eeb6d, files taken out, 24 patches and two for Linux | BSD-3-Clause, also BSD-2-Clause, MIT and public domain in single files | `gpgpu-sim.txt` | the same, without the patches for Linux |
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

All three are this project's own. `gpucc` is under the MIT licence in `LICENSE`. `gpu.h` and `gpu-direct.o` (from
`gpu-direct.c`) are under MIT-0, in `MIT-0.txt`, with what `gpu-direct.o` takes from our `sim_driver.h`: they go into every program, and MIT-0 asks for no notice. A
program that `gpucc` builds holds the learner's code and its PTX, with small functions of `gpu.h` in
both, `gpu-direct.o`, the start-up code of the C library and GCC that every program in Linux holds, and
code of the C++ library's headers if the program uses them (GCC's exception covers it). It loads the
library and does not hold it. So who hands on a program owes nothing for our files. Who hands on the
library too owes all these texts.

## Conditions for a release

1. All these texts are linked from the notices page, and go into Linux
   with the library, to the same folder. So a learner who hands on a program has them.
2. On **each** release that carries the library, of runtime-gpu and of runtime-linux, as files: `gpgpu-sim-c3eeb6d-files-removed.tar.gz`,
   `gpgpu-sim-files-removed.txt`, zlib, and this repository at the commit of the build
   with `out/record/parsers` of this build (all three parsers and scanners), the link map and
   the build's instructions. zlib is `zlib-1.3.1.tar.gz` here. runtime-linux may carry `zlib-1.3.1-files-removed.tar`
   and its list instead: only the files at the top of that archive, which are all that the build uses (contract decision 60).
3. The source of GCC 12.2.0-14+deb12u1 and glibc 2.36-9+deb12u15 on each such release: here
   `gcc-and-glibc-debian-source.tar`, in runtime-linux its base source, `linux-base-source.tar`. A later disk with
   other versions needs the library built again, or their source added.
4. The source stays as long as the library is served.
5. A new independent review of the exact files, and the owner's yes.

## The reviews

Two independent automated reviewers, who wrote none of this, read these files on 2026-12-27:

| Reviewer | Commit | Library, SHA-256 | Verdict |
| --- | --- | --- | --- |
| first | `8a9f95b` | `39d08fae…` | hold |
| first | `d661af2` | `b9a73a84…` | hold |
| first | `a705d57` | `b9a73a84…` | pass |
| first | `911fd17` | `b9a73a84…` | pass |
| first | `09fcd68` | `29553c95…` | pass |
| second | `55d2ba2` | `29553c95142142440a4ab4e861be008438e49c09ecb6d7d8827a20958fce9c1e` | library, program files and texts pass as drafts; hold for wording and a missing comparison |
| second | `45ab464` | `29553c95…` | the same, wording corrected; hold until the comparison is recorded |

The comparison is recorded since, in `docs/clean-room/corrections.md`: a separate session compared `gpu.h`,
`gpu-direct.c` and this branch's changes to the driver, the maths header and the patches with the three files that
GPGPU-Sim derives from NVIDIA's, at `45ab464`. Nothing looked copied.

A verdict counts only for the exact files. Both found the conditions of GCC's exception met for that library: its
files carry the exception, the simulator is not based on GCC's library, all objects come from GCC 12.2 without
link-time code, and GNU binutils linked them. `provenance-check-linux.sh` repeats the parts that a script can check. A
review is technical evidence, not a legal opinion.

## What the owner decided on 2026-12-27

1. The texts, as drafts. A release needs its own review and the owner's yes.
2. MIT-0 for `gpu.h` and `gpu-direct.o`.
3. To rely on GCC's exception for this library, as the reviews found its conditions met. The shared licensing
   record says so.

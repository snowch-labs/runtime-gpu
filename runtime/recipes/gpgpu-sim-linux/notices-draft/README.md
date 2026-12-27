# Draft notices for the simulator as a library for Linux

**A draft. No release holds these texts or the library, and the owner has not approved them.**
`runtime/recipes/gpgpu-sim-linux/notices.py` makes the texts from the pinned archives and from a
build, with the tool that makes the texts of the WebAssembly build.

## What goes into `libsimulated-gpu.so`

| Part | Licence | Text | In the WebAssembly build |
| --- | --- | --- | --- |
| GPGPU-Sim, commit c3eeb6d, files taken out, 22 patches and one for Linux | BSD-3-Clause; MIT and Zlib-style notices in single files | `gpgpu-sim.txt` | the same, without the patch for Linux |
| Our driver layer | MIT | `LICENSE` | the same |
| The parsers that Bison and Flex wrote | GPL-3.0-or-later with the Bison exception 2.2 | `bison.txt` | the same |
| zlib 1.3.1 | Zlib | `zlib.txt` | the same |
| Start-up code of GCC 12.2, and code from the headers of its C++ library | GPL-3.0-or-later with the GCC Runtime Library Exception 3.1 | `gcc-and-glibc.txt` | no: Emscripten's libraries instead |
| Three small objects of glibc 2.36 | LGPL-2.1-or-later with a permission to link | `gcc-and-glibc.txt` | no: musl instead |

`gpgpusim.config` has the bytes of the WebAssembly build's file. The library loads `libstdc++`,
`libgcc_s`, `libm` and `libc` from Linux. They are not inside it.

Not inside, as in the WebAssembly build: the three files that GPGPU-Sim derives from NVIDIA's, the
rest of `libcuda/`, `libopencl/`, the power model, and any header or library of NVIDIA.
`runtime/tools/provenance-check-linux.sh` checks this, and the objects of GCC and glibc in the link.

## Source to publish beside the library

- `gpgpu-sim-c3eeb6d-files-removed.tar.gz` and `gpgpu-sim-files-removed.txt`
- `zlib-1.3.1.tar.gz`
- this repository at the commit of the build, with the parsers that Bison and Flex wrote
- GCC 12.2 and glibc 2.36: a release of runtime-linux v0.2.0-rc.3 already holds the source of the
  same Debian versions, in `complete-corresponding-source.tar.gz`

## For the owner to decide

1. **The texts.** Are these four files, with `LICENSE`, the notices of the library?
2. **GCC's exception.** The decision of 2026-12-21 is about two start-up objects of GCC 14 in two static
   programs. Does the project rely on the same exception here, for the two objects of GCC 12 and for
   code from the C++ library's headers? The source of this GCC is in the release of runtime-linux.
3. **The review.** runtime-linux asks for an independent licensing review of each new binary. This
   draft is not that review.

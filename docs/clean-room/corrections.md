# Corrections to the clean-room record

2026-12-23. The specifications and notes keep their old text, except that private names and paths were replaced. `BUILD-A`, `BUILD-0017` and `BUILD-0018` stand for the folders of three builds. This page says what was missing or wrong.

**Who did the work.** AI sessions wrote the specifications, the driver, the patches and the notes. The owner of this repository directed them. An AI model may have seen public NVIDIA headers or GPGPU-Sim's files in training. A list of files that were read cannot rule that out.

**What the driver's author read.** The notice said: only the specification, GPGPU-Sim's BSD files, Numba and the PTX manual. The author also read this repository's own code, tests and recipes, patches 0001 to 0013 as they were before they were written again, the CUDA worker of another course of ours, and Emscripten's headers.

**What the specification's author read.** The list is in sections 11 and 12.7 of the specification. It has no NVIDIA header in it. Unlike the driver's author, this author did not state in words that none was read. For the specification of patches 0001 to 0013 we have no such list. Its text shows that its author knew the patches that it replaces.

**The order of the maths helpers.** On 2026-12-23 a separate session compared our files with the three NVIDIA-derived files of GPGPU-Sim. The 19 helpers in `cuda-math.h` stood in an order closer to one of those files (14 neighbours kept) than to the order in which `instructions.cc` first uses them (2 kept). The order came from the table in section 4.6 of the specification. We do not know why the table has that order. Sixteen of the names are a regular grid of four types and four rounding modes. The specification lists the rounding modes in the same order, also without a source. On 2026-12-23 we sorted the helpers by name and put the rounding modes in the order of `instructions.cc`. This was done so that the order carries nothing from another file. It does not explain the old order.

**Names without a source.** Section 5 of the specification says that its type names are used in GPGPU-Sim's `src/` folder. Seven are not: `cudaChannelFormatKind`, `cudaChannelFormatKindFloat`, `cudaChannelFormatKindNone`, `cudaTextureAddressMode`, `cudaAddressModeMirror`, `cudaAddressModeBorder` and `cudaTextureFilterMode`. We do not know where the author took them from. They are public names; CuPy (MIT) also has them. On 2026-12-23 we removed them, because nothing needs them.

**The comparison.** On 2026-12-23 a separate session, which wrote none of our files, compared our driver files, patches and the two maths files with the three NVIDIA-derived files of GPGPU-Sim. It did so with the first version, and again with the files in this repository after the changes that this page describes. On 2026-12-24 it repeated the comparison, because the driver had changed and patches 0020 and 0021 were new. Neither the driver's change nor the two patches brought a run above 25 tokens. The table has the numbers of that last comparison.

| | First version | These files |
|---|---|---|
| Our tokens compared | 21,751 | 27,870 |
| Shared fingerprints, names kept | 0.1 % | 0.1 % |
| Longest common run, names kept (`#include` lines) | 34 tokens | 34 tokens |
| Runs above 25 tokens, names kept | 1 | 1 |
| Shared fingerprints, names replaced | 1.9 % | 1.6 % |
| Longest common run, names replaced | 73 tokens | 73 tokens |
| Runs that the fixed rules do not explain | 4 | 6 |
| The same, after one AI session had read our side of each | 0 | 0 |
| Names of driver functions shared | 82 of 82 | 0 of 82 |
| The 19 maths helpers: neighbours kept | 14 | 0 |
| Shared comment lines | 0 | 0 |

For scale: a file that is known to come from one of the three shares 26.7 % of its fingerprints, and two unrelated files share 0.0 %.

- The two new unexplained runs are in patch 0018. Each is a `switch` over the four rounding modes. They appear only when all names are replaced.
- We changed the names and the order because of the first comparison. So the lower numbers describe the published files. They say nothing about how the first version was written.
- NVIDIA's own headers were not compared.
- The method finds copied or lightly edited text. It does not show what a model saw in training, and it does not find ideas written in other words.

**An earlier version.** Before this driver was written, an earlier version of this project was compiled with headers from NVIDIA's CUDA 12.8 packages. No program file compiled with them is in this repository or its releases. Some of our own page code and the maths library come from that time. They were not compiled with those headers.

**The exponential function.** A comment in `runtime/recipes/libm/nv_math.cpp` said that `expf` works the way NVIDIA's `libdevice` does. We have no record of how its author knew that. On 2026-12-23 another session replaced the two functions. It had read the old functions here. For the new ones it read `libc/src/math/generic/expf.cpp`, which only calls a function in a header that the session did not read, and `expandExp` in `llvm/lib/CodeGen/SelectionDAG/SelectionDAGBuilder.cpp`, both from LLVM 23.1.0 (Apache-2.0 with LLVM exceptions, commit `ea7d852a70e8bdfaf601d6626a760f9771b2c4b4`), and no code from NVIDIA. `expf` is now LLVM libc's function. The fast form is one multiplication and one instruction, `ex2.approx`, with the constant log2(e), as in `expandExp`; its compiled text is the same as before.

**Patches 0018 and 0019.** They are newer than the other notes. Patch 0018 has a specification and notes of its own; the patch had a longer message then, and the changed lines are the same. For patch 0019, the next section has the list.

**What the author of patch 0019 read.** This author, an AI session, also wrote the guard bands, our own names for the driver functions, and the repairs of the maths helpers and of `expf`. The list comes from the saved record of its commands and their output. "Read" means that text of the file was shown to the session.

- **The three NVIDIA-derived files of GPGPU-Sim** were not opened. They were on the disk for a moment: the session fetched the whole commit, and the same command deleted the three files before anything was read or searched. Git's own store of that copy still held them, packed. One later search, for the word "guard", went over all project folders on the machine and printed five names of files, none of them from GPGPU-Sim. Whether a copy of one of the three files lay in another folder at that time is not known.
- **The comparison:** the session knew two of its numbers (14 and 2 neighbours kept) before it changed the order of the helpers.
- **GPGPU-Sim, with patches 0001 to 0018:** parts of `instructions.cc`, `ptx_ir.cc`, `ptx_ir.h`, `ptx_sim.cc`, `ptx_sim.h`, `ptx.l`, `ptx.y`, `opcodes.def`, `cuda-sim.cc` and `cuda-sim.h` in `src/cuda-sim/`, of `src/abstract_hardware_model.cc` and `.h`, and earlier of `shader.cc`, `gpu-sim.cc`, `stream_manager.cc` and `ptx-stats.cc`.
- **Numba 0.68.1:** parts of `cudaimpl.py`, `cudadecl.py`, `dispatcher.py`, `cg.py`, `cudadrv/driver.py`, `cudadrv/drvapi.py` and `cudadrv/enums.py`, and the first 60 lines of `cpp_function_wrappers.cu`. That last file is Numba's, but it includes NVIDIA's `cuda_fp16.h` and calls its functions. Our replacement for the half-precision functions was written after that, with the same function names. `cuda_fp16.h` itself was not opened.
- **The PTX manual was not opened** for patch 0019 and for the repairs in `numba-runtime.py`. Comments there named it as the source. The rules came from the model's general knowledge and from our own specifications, and the values that the tests expect have the same origin. Another session checked them afterwards; see the next section.
- **The guard bands** follow the ones in another course of ours: the same size (256 bytes) and the same value (0xCD). Where that course had them from is not known.

**The check against the PTX manual.** On 2026-12-23 another AI session compared the rules of patches 0018 and 0019, the comments that name the PTX ISA, and the values that the tests expect with NVIDIA's public manual, [Parallel Thread Execution ISA, version 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html). Most agreed. Patches 0020 and 0021 mend what did not. This session also wrote two things again:

- **The half-precision functions** in `numba-runtime.py`. The session wrote them from Numba's Python files and the manual, and read the older version only after that. The order is in its own notes; this repository cannot prove it. The code that puts them into a kernel was written after it had read the older version. The older version came from a session that had read the first 60 lines of `cpp_function_wrappers.cu`.
- **The guard bands.** The size stays at 256 bytes, now for a reason that the code gives. The bytes are new.

This session read: the manual; in Numba 0.68.1 the Python files `stubs.py`, `cudaimpl.py`, `cudadecl.py`, `dispatcher.py`, `models.py`, `mathimpl.py`, `libdevice.py`, `libdeviceimpl.py`, `target.py`, `decorators.py`, `compiler.py`, `kernels/reduction.py` and parts of `test_intrinsics.py`, all in `numba/cuda/`, and `numba/core/callconv.py`; `instructions.cc` and parts of other files in `src/cuda-sim/` and of `abstract_hardware_model` of GPGPU-Sim with patches 0001 to 0019; and the files of this repository. It opened none of the three NVIDIA-derived files, no NVIDIA header and not `cpp_function_wrappers.cu`.

**Patch 0022, the counts.** The session that wrote patch 0019 wrote the first version of this patch in the same trial, on top of patch 0019; the list above is its record. On 2026-12-26 another AI session fitted it to the tree after patch 0021, made two of its steps safe (no negative count of waiting threads, no record of an instruction that cannot be found), declared its two functions in `driver/include/sim_driver.h`, and wrote its test in `tests/patches.test.mjs`. That session read: the first version of the patch; the parts of `cuda-sim.cc` and `cuda-sim.h` in `src/cuda-sim/` of GPGPU-Sim with patches 0001 to 0021 that the patch changes; and the files of this repository. It opened none of the three NVIDIA-derived files and no NVIDIA header. The patch adds two files of its own to GPGPU-Sim's tree, `warp_counts.cc` and `warp_counts.h`. On 2026-12-26 a separate session, which wrote none of these files, repeated the comparison with the three NVIDIA-derived files for this patch and the changed header. Names kept: no new run, and the longest run in all patches is still 13 tokens. Names replaced: one new run of 27 tokens in the JSON writer of patch 0022, which that session's reading puts down to a common way of writing code; the header brought no new run. The table above has the numbers before this patch. With it: 29,413 tokens compared, the shares and the longest runs unchanged, 7 runs that the fixed rules do not explain (0 after the reading). That session fetched only the three files, so the two tests of the fixed rules that need GPGPU-Sim's other files and LevelDB did not run for the new run: with them, the count may be 6.

**Patch 0023 and timed launches.** On 2026-12-26 and 2026-12-27 one AI session wrote patch 0023, the driver's timing mode (section 4.7 of the specification, which the same session wrote, before the code but knowing what the code would do), the register count by liveness, the four changes to the served configuration, the page's `cycles` option and their tests. It first tried the timing model in a trial on a branch of its own. That session read: in GPGPU-Sim with patches 0001 to 0022, `src/gpgpusim_entrypoint.cc`, `src/stream_manager.cc`, `src/abstract_hardware_model.h`, `src/cuda-sim/cuda-sim.cc`, `src/cuda-sim/ptx_ir.cc` and `ptx_ir.h`, and in `src/gpgpu-sim/` the files `gpu-sim.cc`, `gpu-sim.h`, `shader.cc`, `shader.h`, `scoreboard.cc`, `scoreboard.h`, `gpu-cache.cc`, `gpu-cache.h`, `l2cache.cc`, `l2cache.h` and `CMakeLists.txt`, each named, in parts; the configuration `configs/tested-cfgs/SM80_A100/gpgpusim.config`; patch 0022; the PTX that the runtime made from a course's programs; and the files of this repository. Every search named its files. It opened none of the three NVIDIA-derived files, no NVIDIA header and no NVIDIA toolkit file, and fetched no NVIDIA package. The patch adds two files of its own to GPGPU-Sim's tree, `timing_record.cc` and `timing_record.h` in `src/gpgpu-sim/`. The comparison with the three NVIDIA-derived files for this patch and the changed driver is the work of a separate session, which writes none of these files; its numbers follow below when it has run.

**Names of files.** The specification and the notes call the driver file `libcuda.so` and its functions `cu...`. Since 2026-12-23 the file is `simulated-gpu.so` and its functions are `gpu_...`. Folders have moved too: `recipes/` and `src/` are now in `runtime/`.

**The order of events.** The first commits hold everything at once, and the patches carry a made-up time. This repository alone cannot show what was written first.

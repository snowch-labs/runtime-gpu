# Trial: GPU programs in C++ (issue 92 of the task tracker)

A trial, not part of any release. Nothing here is served or built.

| File | What it is |
|---|---|
| `gpu.h` | Our header: the usual CUDA C++ words over Clang's NVPTX builtins and our own host functions. Written from the public programming guide |
| `kernels.cu` | Four kernels: one value per thread, a guard, a lost addition and its atomic repair, shared memory with a barrier |
| `kernels.clang14.ptx` | Their PTX, made by the Clang 14 of `runtime-linux` v0.2.0-rc.3 in Chromium |
| `serve.cjs` | A small server and a helper that connects a page to a runtime's frame |
| `linux-clang.cjs` | Compiles `kernels.cu` in `runtime-linux` v0.2.0-rc.3 |
| `q1-gpu.cjs`, `ptx-run.py` | Runs that PTX in `runtime-gpu` v0.1.0-rc.2 and checks each result |
| `gpu-host.c` | The host side of `gpu.h`: each request goes as one line over the guest's serial line `/dev/ttyS2` |
| `gpucc` | Builds a program in Linux: PTX by Clang, wrapped as `PTX1` + text, carried in the program by Clang's host compile |
| `page/bridge.mjs`, `page/bridge.py` | The page: starts Linux through `runtime-linux`'s own module, puts `runtime-gpu` in a frame, answers each line with one Python run there |
| `add.cu`, `four.cu` | Programs as a learner writes them |
| `q2.cjs`, `linux-sh.cjs` | Build and run a program through the bridge; run one shell script in Linux |

Both runtimes are served from `/home/user/www` (their offline archives, unpacked).

## Later additions

| File | What it is |
|---|---|
| `q3.cjs` | Cost in a phone-sized Chromium (Pixel 7 profile): time, download, memory (PSS of the tab and of all Chrome, every 100 ms). `publish`, `measure` (Linux path), `phone` (no Linux) |
| `add.x86` | `add.cu` built in Linux by `gpucc`: the lesson's own program, ready-made |
| `build-wasm.sh` | The phone path: builds a lesson's own program ahead of time, PTX by Clang and the CPU part by Emscripten 3.1.58, to `page/NAME.js` and `.wasm` |
| `page/gpu-line.mjs` | The GPU side of the line, shared by both pages |
| `page/phone.html`, `page/phone.mjs` | The phone path: no Linux, `runtime-gpu` alone answers the program's lines |
| `wrong/` | Wrong programs for question 4 |

`gpu-host.c` has two ways to send a line: the serial line in Linux, or `Module.gpuLine` of the page when built by Emscripten.

## The simulator inside Linux (the owner's question)

| File | What it is |
|---|---|
| `in-linux/gpu-direct.c` | The host side of `gpu.h` with GPGPU-Sim and our driver in the same program: direct calls, no page, no `runtime-gpu` |
| `in-linux/build.sh` | Builds the simulator natively for x86-64 from the release's cut-down archive and our patches, and links `add` and `four` statically (5.8 MB each, not committed) |
| `in-linux/gpgpusim.config` | The 2-core model GPU of the release |

`q3.cjs inlinux` measures it.

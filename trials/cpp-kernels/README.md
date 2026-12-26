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

Both runtimes are served from `/home/user/www` (their offline archives, unpacked).

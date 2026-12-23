// SPDX-License-Identifier: MIT
// Written clean-room from docs/clean-room/driver-spec.md (section 12.6 tests).
//
// The few CUDA C++ spellings the driver test kernels use, defined from
// Clang's attributes and builtins. No CUDA header is used.
#pragma once
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
extern "C" __device__ int vprintf(const char *format, void *arguments);
extern "C" __device__ int printf(const char *format, ...);
__device__ inline int atomicAdd(int *p, int v) { return __nvvm_atom_add_gen_i(p, v); }
__device__ inline int atomicMin(int *p, int v) { return __nvvm_atom_min_gen_i(p, v); }
__device__ inline int atomicMax(int *p, int v) { return __nvvm_atom_max_gen_i(p, v); }
__device__ inline int shflDown(int v, unsigned delta) {
  int r;
  asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(delta));
  return r;
}

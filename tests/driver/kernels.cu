// SPDX-License-Identifier: MIT
// Written clean-room from docs/clean-room/driver-spec.md (section 12.6 tests).
//
// Kernels for T-23 to T-27, compiled to PTX by make-ptx.sh the way
// a course that compiles CUDA C does (CUDA device-only, sm_70, no CUDA headers).
#include "cuda-lite.h"

__global__ void vecAdd(float *a, float *b, float *c, int n) {   // T-23, T-24
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

__global__ void printValues() {                                  // T-25
  if (threadIdx.x < 2) printf("%d %f %s %lld\n", 7, 3.5, "x", 9LL);
}

__global__ void intrinsics(int *out, const int *in) {            // T-26
  int t = threadIdx.x;
  atomicAdd(&out[0], 1);
  atomicMin(&out[1], in[t]);
  atomicMax(&out[2], in[t]);
  int v = in[t];
  for (int d = 16; d > 0; d /= 2) v += shflDown(v, d);
  if ((t & 31) == 0) out[3 + t / 32] = v;
}

__global__ void writePastEnd(int *buffer, int n) {               // T-27
  if (threadIdx.x == 0) buffer[n] = 0x12345678;
}

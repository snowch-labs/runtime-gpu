#include "gpu.h"
// 1. One value from each thread.
__global__ void each(int *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = i * 10;
}
// 2. An array with a guard.
__global__ void scale(float *a, int n, float k) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = a[i] * k;
}
// 3a. A lost addition.
__global__ void count_lost(int *total) { *total = *total + 1; }
// 3b. Its repair with an atomic.
__global__ void count_atomic(int *total) { atomicAdd(total, 1); }
// 4. Shared memory with a barrier: each block adds up its 64 values.
__global__ void block_sum(const int *in, int *out) {
  __shared__ int part[64];
  int t = threadIdx.x;
  part[t] = in[blockIdx.x * 64 + t];
  __syncthreads();
  for (int step = 32; step > 0; step /= 2) {
    if (t < step) part[t] += part[t + step];
    __syncthreads();
  }
  if (t == 0) out[blockIdx.x] = part[0];
}

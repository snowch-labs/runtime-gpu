// SPDX-License-Identifier: MIT-0
#include <stdio.h>
#include "gpu.h"

__global__ void each(int *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = i * 10;
}
__global__ void count_lost(int *total) { *total = *total + 1; }
__global__ void count_atomic(int *total) { atomicAdd(total, 1); }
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

int main() {
  int h[512], *d, *total, *sums;
  cudaMalloc(&d, sizeof h);
  each<<<4, 32>>>(d);
  cudaMemcpy(h, d, 128 * sizeof(int), cudaMemcpyDeviceToHost);
  printf("each: h[0] = %d, h[127] = %d\n", h[0], h[127]);

  int count = 0;
  cudaMalloc(&total, sizeof(int));
  cudaMemcpy(total, &count, sizeof(int), cudaMemcpyHostToDevice);
  count_lost<<<1, 256>>>(total);
  cudaMemcpy(&count, total, sizeof(int), cudaMemcpyDeviceToHost);
  printf("without atomicAdd: %d of 256\n", count);
  count = 0;
  cudaMemcpy(total, &count, sizeof(int), cudaMemcpyHostToDevice);
  count_atomic<<<1, 256>>>(total);
  cudaMemcpy(&count, total, sizeof(int), cudaMemcpyDeviceToHost);
  printf("with atomicAdd: %d of 256\n", count);

  for (int i = 0; i < 512; i++) h[i] = i;
  cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
  cudaMalloc(&sums, 8 * sizeof(int));
  block_sum<<<8, 64>>>(d, sums);
  int s[8];
  cudaMemcpy(s, sums, sizeof s, cudaMemcpyDeviceToHost);
  printf("block sums: %d %d ... %d (want 2016 6112 ... 30688)\n", s[0], s[1], s[7]);
  cudaFree(d); cudaFree(total); cudaFree(sums);
  return 0;
}

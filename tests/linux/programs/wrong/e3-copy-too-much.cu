// SPDX-License-Identifier: MIT-0
#include <stdio.h>
#include "gpu.h"

__global__ void add(const float *a, const float *b, float *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main() {
  const int n = 1000;
  float a[n], b[n], c[n];
  for (int i = 0; i < n; i++) { a[i] = i; b[i] = 2 * i; }
  float *da, *db, *dc;
  cudaMalloc(&da, n * sizeof(float));
  cudaMalloc(&db, n * sizeof(float));
  cudaMalloc(&dc, n * sizeof(float));
  cudaMemcpy(da, a, n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(db, b, n * sizeof(float), cudaMemcpyHostToDevice);
  int threads = 256, blocks = (n + threads - 1) / threads;
  add<<<blocks, threads>>>(da, db, dc, n);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { printf("error: %s\n", cudaGetErrorString(e)); return 1; }
  cudaMemcpy(c, dc, (n + 1) * sizeof(float), cudaMemcpyDeviceToHost);
  printf("c[0] = %g, c[999] = %g\n", c[0], c[n - 1]);
  cudaFree(da); cudaFree(db); cudaFree(dc);
  return 0;
}

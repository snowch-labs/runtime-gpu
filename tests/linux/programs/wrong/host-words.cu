// SPDX-License-Identifier: MIT-0
// Mistakes on the CPU's side. Each gives a message and an error number, and the program goes on.
#include <stdio.h>
#include "gpu.h"
__global__ void set(int *a) { a[threadIdx.x] = 1; }
__global__ void big(int *a) { __shared__ int room[1 << 20]; room[threadIdx.x] = 1; __syncthreads(); a[0] = room[0]; }
static void tell(const char *what) { cudaError_t e = cudaGetLastError(); fflush(stdout); fprintf(stderr, "%s: %d, %s\n", what, e, cudaGetErrorString(e)); }
int main() {
  int h[4] = {0}, *g, *other;
  cudaMalloc(&g, sizeof h); tell("good");
  set<<<1, 2000>>>(g); tell("threads");
  set<<<0, 4>>>(g); tell("blocks");
  cudaMemcpy(g, h, sizeof h, cudaMemcpyDeviceToHost); tell("wrong direction");
  cudaMemcpy(g, g, sizeof h, cudaMemcpyDeviceToHost); tell("two GPU pointers");
  cudaMemset(g + 1, 0, sizeof h); tell("memset");
  cudaFree(g + 1); tell("free");
  cudaMalloc(&other, (size_t)1 << 40); tell("malloc");
  cudaFree(NULL); cudaMalloc(&other, 0); tell("nothing");
  big<<<1, 4>>>(g); tell("shared");
  set<<<1, 4>>>(g); cudaMemcpy(h, g, sizeof h, cudaMemcpyDeviceToHost);
  printf("%d %d %d %d\n", h[0], h[1], h[2], h[3]);
  cudaFree(g); cudaFree(g); tell("free twice");
  return 0;
}

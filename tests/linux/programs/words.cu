// SPDX-License-Identifier: MIT-0
// Every word of gpu.h that the other programs do not use, and every type of the atomic functions.
#include <stdio.h>
#include "gpu.h"
typedef unsigned int uint; typedef unsigned long long ull; typedef long long ll;

__device__ int twice(int x) { return 2 * x; }
__global__ void where(int *out) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = blockIdx.z * blockDim.z + threadIdx.z;
  int wide = gridDim.x * blockDim.x, high = gridDim.y * blockDim.y;
  out[(z * high + y) * wide + x] = twice(100 * z + 10 * y + x);
}
template <class T> __global__ void ends(T *v) {   // v: least, greatest
  T mine = (T)(blockIdx.x * blockDim.x + threadIdx.x) - (T)5;
  atomicMin(&v[0], mine);
  atomicMax(&v[1], mine);
}
template <class T> __global__ void sum(T *v) { atomicAdd(v, (T)(threadIdx.x + 1)); }
template <class T> __global__ void swap(T *v) { v[1 + threadIdx.x] = atomicExch(&v[0], (T)(threadIdx.x + 1)); }
// A lock-free "keep the product of all" with atomicCAS.
template <class T> __global__ void product(T *v) {
  T old = *v, seen;
  while ((seen = atomicCAS(v, old, (T)(old * (T)(threadIdx.x + 1)))) != old) old = seen;
}
template <class T> void show(const char *name, void (*kernel)(T *), T a, T b, int threads, int n) {
  T h[8] = {a, b}, *g;
  cudaMalloc(&g, sizeof h);
  cudaMemcpy(g, h, sizeof h, cudaMemcpyHostToDevice);
  kernel<<<1, threads>>>(g);
  cudaMemcpy(h, g, sizeof h, cudaMemcpyDeviceToHost);
  double total = 0;
  if (n > 2) { for (int i = 0; i < n; i++) total += (double)h[i]; printf("%s %g\n", name, total); }
  else if (n == 2) printf("%s %g %g\n", name, (double)h[0], (double)h[1]);
  else printf("%s %g\n", name, (double)h[0]);
  cudaFree(g);
}
int main() {
  int h[2 * 3 * 2 * 4], *g, *copy, right = 0;
  cudaMalloc(&g, sizeof h); cudaMalloc(&copy, sizeof h);
  where<<<dim3(2, 1, 2), dim3(2, 3, 2)>>>(g);
  cudaMemcpy(copy, g, sizeof h, cudaMemcpyDeviceToDevice);
  cudaMemcpy(h, copy, sizeof h, cudaMemcpyDeviceToHost);
  for (int z = 0; z < 4; z++) for (int y = 0; y < 3; y++) for (int x = 0; x < 4; x++) right += h[(z * 3 + y) * 4 + x] == 2 * (100 * z + 10 * y + x);
  printf("where: %d of 48 right\n", right);
  show<int>("ends int", ends<int>, 99, -99, 32, 2); show<uint>("ends unsigned", ends<uint>, 7, 7, 4, 2);
  show<ll>("ends long long", ends<ll>, 99, -99, 32, 2); show<ull>("ends unsigned long long", ends<ull>, 7, 7, 4, 2);
  show<int>("sum int", sum<int>, 0, 0, 100, 1); show<uint>("sum unsigned", sum<uint>, 0, 0, 100, 1);
  show<ull>("sum unsigned long long", sum<ull>, 5000000000ull, 0, 100, 1);
  show<float>("sum float", sum<float>, 0.5f, 0, 100, 1); show<double>("sum double", sum<double>, 0.25, 0, 100, 1);
  show<int>("exchange int", swap<int>, 10, 0, 4, 5); show<uint>("exchange unsigned", swap<uint>, 10, 0, 4, 5);
  show<ull>("exchange unsigned long long", swap<ull>, 10, 0, 4, 5); show<float>("exchange float", swap<float>, 0.5f, 0, 4, 5);
  show<int>("product int", product<int>, 1, 0, 10, 1); show<uint>("product unsigned", product<uint>, 1, 0, 10, 1);
  show<ull>("product unsigned long long", product<ull>, 1, 0, 15, 1);
  printf("%s\n", cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}

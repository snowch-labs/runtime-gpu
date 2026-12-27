// SPDX-License-Identifier: MIT-0
// What a small database asks of a GPU: choose rows, add up a column, count groups, join two tables.
#include <stdio.h>
#include "gpu.h"
#include "rows.h"

// One thread looks at one row. A row that fits takes the next free place in the answer.
__global__ void choose(const int *city, const long long *amount, int n, int wanted, int *found, int *count, unsigned long long *total) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n || city[row] != wanted) return;
  found[atomicAdd(count, 1)] = row;
  atomicAdd(total, (unsigned long long)amount[row]);
}
__global__ void groups(const int *city, const double *price, int n, unsigned int *count, double *sum, int *first, int *last) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n) return;
  int g = city[row];
  atomicAdd(&count[g], 1u);
  atomicAdd(&sum[g], price[row]);
  atomicMin(&first[g], row);
  atomicMax(&last[g], row);
}
struct pair { int left, right; };
__global__ void join(const int *left, int n, const int *right, int m, struct pair *out, int room, int *count) {
  int l = blockIdx.x * blockDim.x + threadIdx.x;
  if (l >= n) return;
  for (int r = 0; r < m; r++)
    if (left[l] == right[r]) {
      int at = atomicAdd(count, 1);
      if (at < room) { out[at].left = l; out[at].right = r; }
    }
}
template <class T> T *copy_in(const T *values, int n) {
  T *gpu;
  cudaMalloc(&gpu, n * sizeof(T));
  cudaMemcpy(gpu, values, n * sizeof(T), cudaMemcpyHostToDevice);
  return gpu;
}
template <class T> T *zeros(int n) {
  T *gpu;
  cudaMalloc(&gpu, n * sizeof(T));
  cudaMemset(gpu, 0, n * sizeof(T));
  return gpu;
}
#define ROWS 1000
#define CITIES 5
int main() {
  static int city[ROWS]; static long long amount[ROWS]; static double price[ROWS];
  for (int i = 0; i < ROWS; i++) { city[i] = i * 7 % CITIES; amount[i] = 3000000000LL + i; price[i] = i / 4.0; }
  int *gcity = copy_in(city, ROWS);
  long long *gamount = copy_in(amount, ROWS);
  double *gprice = copy_in(price, ROWS);

  int *found = zeros<int>(ROWS), *count = zeros<int>(1), n;
  unsigned long long *total = zeros<unsigned long long>(1), sum;
  choose<<<(ROWS + 63) / 64, 64>>>(gcity, gamount, ROWS, 3, found, count, total);
  cudaMemcpy(&n, count, sizeof n, cudaMemcpyDeviceToHost);
  cudaMemcpy(&sum, total, sizeof sum, cudaMemcpyDeviceToHost);
  printf("choose: %d rows, total %llu, plain C %s\n", n, sum, plain_choose(city, amount, ROWS, 3, n, sum) ? "agrees" : "differs");

  unsigned int *gcount = zeros<unsigned int>(CITIES), hcount[CITIES];
  double *gsum = zeros<double>(CITIES), hsum[CITIES];
  int *gfirst, *glast = zeros<int>(CITIES), first[CITIES], last[CITIES];
  cudaMalloc(&gfirst, sizeof first);
  cudaMemset(gfirst, 0x7f, sizeof first);
  groups<<<(ROWS + 127) / 128, 128>>>(gcity, gprice, ROWS, gcount, gsum, gfirst, glast);
  cudaMemcpy(hcount, gcount, sizeof hcount, cudaMemcpyDeviceToHost);
  cudaMemcpy(hsum, gsum, sizeof hsum, cudaMemcpyDeviceToHost);
  cudaMemcpy(first, gfirst, sizeof first, cudaMemcpyDeviceToHost);
  cudaMemcpy(last, glast, sizeof last, cudaMemcpyDeviceToHost);
  for (int g = 0; g < CITIES; g++) printf("group %d: %u rows, sum %g, rows %d to %d\n", g, hcount[g], hsum[g], first[g], last[g]);

  int names[3] = {4, 1, 4};
  int *gnames = copy_in(names, 3), *matches = zeros<int>(1);
  struct pair *pairs = zeros<struct pair>(500);
  join<<<4, dim3(8, 1)>>>(gcity, 32, gnames, 3, pairs, 500, matches);
  static struct pair hpairs[500];
  cudaMemcpy(&n, matches, sizeof n, cudaMemcpyDeviceToHost);
  cudaMemcpy(hpairs, pairs, sizeof hpairs, cudaMemcpyDeviceToHost);
  int right = 0;
  for (int i = 0; i < n; i++) right += city[hpairs[i].left] == names[hpairs[i].right];
  printf("join: %d pairs, %d right\n", n, right);
  printf("%s\n", cudaGetErrorString(cudaGetLastError()));
  return 0;
}

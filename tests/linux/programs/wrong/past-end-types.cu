// SPDX-License-Identifier: MIT-0
// The message about a write past the end names the array's own type and index. One kernel for each
// program run: the first failure ends the GPU's work. Run it with 0 to 5.
#include <stdio.h>
#include <stdlib.h>
#include "gpu.h"
struct point { int x, y, z; };
static __global__ void bytes(unsigned char *a, int n) { a[n + 2] = 1; }
__global__ void longs(const long long *a, const long long *b, int k, long long *c, int n) { c[n + 1] = a[0] + b[0] + k; }
__global__ void doubles(struct point *p, const struct point *q, double *c, double *d, int n) { d[n] = p->x + q->y + c[0]; }
__global__ void structs(struct point *p, int n) { p[n].y = 1; }
__global__ void many(int *const *a, unsigned int *c, int n) { c[n + 3] = a == 0; }
__global__ void middle(int *a, int n) { a[n] = 1; }
int main(int argc, char **argv) {
  int which = argc > 1 ? atoi(argv[1]) : 0;
  void *a, *b;
  cudaMalloc(&a, 12000); cudaMalloc(&b, 12000);
  cudaMemset(a, 0, 12000); cudaMemset(b, 0, 12000);
  if (which == 0) bytes<<<1, 1>>>((unsigned char *)a, 12000);
  if (which == 1) longs<<<1, 1>>>((long long *)a, (long long *)a, 1, (long long *)b, 1500);
  if (which == 2) doubles<<<1, 1>>>((struct point *)a, (struct point *)a, (double *)a, (double *)b, 1500);
  if (which == 3) structs<<<1, 1>>>((struct point *)a, 1000);
  if (which == 4) many<<<1, 1>>>((int **)a, (unsigned int *)b, 3000);
  if (which == 5) middle<<<1, 1>>>((int *)a + 10, 2990);
  printf("%s\n", cudaGetErrorString(cudaGetLastError()));
  return 0;
}

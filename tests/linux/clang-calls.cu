// SPDX-License-Identifier: MIT
// Two kernels and a variable, for clang-calls.sh.
#include "gpu.h"
__device__ int counter;
__global__ void alpha(int *a, float b) { a[0] = (int)b; }
__global__ void beta(int *a) { a[0] = counter; }
int main() { alpha<<<2, 3>>>(0, 1.0f); beta<<<4, 5, 6>>>(0); }

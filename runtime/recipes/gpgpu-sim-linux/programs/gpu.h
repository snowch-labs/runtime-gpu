// SPDX-License-Identifier: MIT-0
// Copyright (c) 2026 Christopher Snow. No condition and no notice to keep: the text is in MIT-0.txt.
// gpu.h: the words of CUDA C++ that a program for this project's simulated GPU uses.
//
// Written for this project from the public CUDA C++ Programming Guide and the public list of
// error numbers, which name these words and say what they do. No header of NVIDIA and no CUDA
// header of Clang was opened or copied. On the GPU's side the words are Clang's own builtins,
// on the CPU's side they are functions of ours, in gpu-direct.c.
//
// This project is independent. NVIDIA did not make, approve or support it. CUDA is NVIDIA's name, and
// stands here only for the language whose words these are.
//
// The kernels run on a simulator of a model GPU. Blocks run one after another, so a race between two
// blocks never shows. Times say nothing about a real GPU.
#pragma once
#include <stddef.h>

#define __global__ __attribute__((global))   // a kernel: the CPU starts it, many GPU threads run it
#define __device__ __attribute__((device))   // a function that runs on the GPU
#define __host__ __attribute__((host))       // a function that runs on the CPU
#define __shared__ __attribute__((shared))   // one array for all threads of a block

struct uint3 { unsigned int x, y, z; };
struct dim3 {
  unsigned int x, y, z;
  __host__ __device__ dim3(unsigned int a = 1, unsigned int b = 1, unsigned int c = 1) : x(a), y(b), z(c) {}
};

// ---- On the GPU ----------------------------------------------------------------------------

// The numbers of this thread in its block and of the block in the grid, and both sizes.
#define threadIdx (gpu_thread_index())
#define blockIdx (gpu_block_index())
#define blockDim (gpu_block_size())
#define gridDim (gpu_grid_size())
__device__ uint3 gpu_thread_index();
__device__ uint3 gpu_block_index();
__device__ dim3 gpu_block_size();
__device__ dim3 gpu_grid_size();

// void __syncthreads(): every thread of the block waits here for the others. Clang knows it.

// One step that no other thread can come between. Each gives back the old value.
#define GPU_ATOMIC(name, T) __device__ T name(T *address, T value);
GPU_ATOMIC(atomicAdd, int) GPU_ATOMIC(atomicAdd, unsigned int) GPU_ATOMIC(atomicAdd, unsigned long long)
GPU_ATOMIC(atomicAdd, float) GPU_ATOMIC(atomicAdd, double)
GPU_ATOMIC(atomicExch, int) GPU_ATOMIC(atomicExch, unsigned int) GPU_ATOMIC(atomicExch, unsigned long long)
GPU_ATOMIC(atomicExch, float)
GPU_ATOMIC(atomicMin, int) GPU_ATOMIC(atomicMin, unsigned int) GPU_ATOMIC(atomicMin, long long)
GPU_ATOMIC(atomicMin, unsigned long long)
GPU_ATOMIC(atomicMax, int) GPU_ATOMIC(atomicMax, unsigned int) GPU_ATOMIC(atomicMax, long long)
GPU_ATOMIC(atomicMax, unsigned long long)
#undef GPU_ATOMIC
// Writes value if *address is compare.
__device__ int atomicCAS(int *address, int compare, int value);
__device__ unsigned int atomicCAS(unsigned int *address, unsigned int compare, unsigned int value);
__device__ unsigned long long atomicCAS(unsigned long long *address, unsigned long long compare, unsigned long long value);

#ifdef __CUDA_ARCH__
#define GPU_XYZ(T, name) { return T{(unsigned)__nvvm_read_ptx_sreg_##name##_x(), (unsigned)__nvvm_read_ptx_sreg_##name##_y(), (unsigned)__nvvm_read_ptx_sreg_##name##_z()}; }
__device__ inline uint3 gpu_thread_index() GPU_XYZ(uint3, tid)
__device__ inline uint3 gpu_block_index() GPU_XYZ(uint3, ctaid)
__device__ inline dim3 gpu_block_size() GPU_XYZ(dim3, ntid)
__device__ inline dim3 gpu_grid_size() GPU_XYZ(dim3, nctaid)
#undef GPU_XYZ
// S is the type that Clang's builtin takes: it has the bits of T.
#define GPU_ATOMIC(name, T, builtin, S) __device__ inline T name(T *address, T value) { return (T)builtin((S *)address, (S)value); }
GPU_ATOMIC(atomicAdd, int, __nvvm_atom_add_gen_i, int)
GPU_ATOMIC(atomicAdd, unsigned int, __nvvm_atom_add_gen_i, int)
GPU_ATOMIC(atomicAdd, unsigned long long, __nvvm_atom_add_gen_ll, long long)
GPU_ATOMIC(atomicAdd, float, __nvvm_atom_add_gen_f, float)
GPU_ATOMIC(atomicAdd, double, __nvvm_atom_add_gen_d, double)
GPU_ATOMIC(atomicExch, int, __nvvm_atom_xchg_gen_i, int)
GPU_ATOMIC(atomicExch, unsigned int, __nvvm_atom_xchg_gen_i, int)
GPU_ATOMIC(atomicExch, unsigned long long, __nvvm_atom_xchg_gen_ll, long long)
GPU_ATOMIC(atomicMin, int, __nvvm_atom_min_gen_i, int)
GPU_ATOMIC(atomicMin, unsigned int, __nvvm_atom_min_gen_ui, unsigned int)
GPU_ATOMIC(atomicMin, long long, __nvvm_atom_min_gen_ll, long long)
GPU_ATOMIC(atomicMin, unsigned long long, __nvvm_atom_min_gen_ull, unsigned long long)
GPU_ATOMIC(atomicMax, int, __nvvm_atom_max_gen_i, int)
GPU_ATOMIC(atomicMax, unsigned int, __nvvm_atom_max_gen_ui, unsigned int)
GPU_ATOMIC(atomicMax, long long, __nvvm_atom_max_gen_ll, long long)
GPU_ATOMIC(atomicMax, unsigned long long, __nvvm_atom_max_gen_ull, unsigned long long)
#undef GPU_ATOMIC
__device__ inline float atomicExch(float *address, float value) {
  union { int bits; float number; } in, out;
  in.number = value; out.bits = __nvvm_atom_xchg_gen_i((int *)address, in.bits);
  return out.number;
}
__device__ inline int atomicCAS(int *address, int compare, int value) { return __nvvm_atom_cas_gen_i(address, compare, value); }
__device__ inline unsigned int atomicCAS(unsigned int *address, unsigned int compare, unsigned int value) {
  return (unsigned int)__nvvm_atom_cas_gen_i((int *)address, (int)compare, (int)value);
}
__device__ inline unsigned long long atomicCAS(unsigned long long *address, unsigned long long compare, unsigned long long value) {
  return (unsigned long long)__nvvm_atom_cas_gen_ll((long long *)address, (long long)compare, (long long)value);
}
#endif

// ---- On the CPU ----------------------------------------------------------------------------

// Each function gives back cudaSuccess or one of these numbers. The first message about a
// mistake is printed on standard error, in words.
typedef enum cudaError {
  cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2, cudaErrorInvalidConfiguration = 9,
  cudaErrorInvalidDevicePointer = 17, cudaErrorInvalidMemcpyDirection = 21, cudaErrorInvalidDeviceFunction = 98,
  cudaErrorLaunchOutOfResources = 701, cudaErrorLaunchFailure = 719, cudaErrorUnknown = 999
} cudaError_t;
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
typedef struct gpu_stream *cudaStream_t;
extern "C" {
cudaError_t cudaMalloc(void **place, size_t bytes);
cudaError_t cudaFree(void *place);
cudaError_t cudaMemcpy(void *to, const void *from, size_t bytes, enum cudaMemcpyKind kind);
cudaError_t cudaMemset(void *place, int value, size_t bytes);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaGetLastError(void);
const char *cudaGetErrorString(cudaError_t error);
// What Clang 14 calls for kernel<<<grid, block, shared, stream>>>(...). The guide's section "Execution
// Configuration" gives these four, their types and defaults. The code that Clang makes shows the rest.
cudaError_t cudaConfigureCall(dim3 grid, dim3 block, size_t shared = 0, cudaStream_t stream = 0);
cudaError_t cudaSetupArgument(const void *value, size_t bytes, size_t offset);
cudaError_t cudaLaunch(const void *kernel);
}
// So that &numbers fits for int *numbers, float *numbers and the like.
template <class T> inline cudaError_t cudaMalloc(T **place, size_t bytes) { return cudaMalloc((void **)place, bytes); }

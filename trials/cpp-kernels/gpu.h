// gpu.h: the words of CUDA C++ for this project's simulated GPU.
// Written for this trial from the public CUDA C++ Programming Guide, which
// names these words and says what they do. No NVIDIA header and no header of
// Clang's own was opened or copied. Device side: Clang's NVPTX builtins.
// Host side: functions of our own (gpu-host.c), which pass each request on.
#pragma once
#include <stddef.h>

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))

struct uint3 { unsigned int x, y, z; };
struct dim3 {
  unsigned int x, y, z;
  __host__ __device__ dim3(unsigned int a = 1, unsigned int b = 1, unsigned int c = 1) : x(a), y(b), z(c) {}
};

// threadIdx, blockIdx, blockDim and gridDim read the GPU's own registers.
__device__ uint3 gpu_thread_index();
__device__ uint3 gpu_block_index();
__device__ dim3 gpu_block_size();
__device__ dim3 gpu_grid_size();
#define threadIdx (gpu_thread_index())
#define blockIdx (gpu_block_index())
#define blockDim (gpu_block_size())
#define gridDim (gpu_grid_size())
// __syncthreads() is a builtin of Clang for the GPU side.
__device__ int atomicAdd(int *place, int value);
__device__ unsigned int atomicAdd(unsigned int *place, unsigned int value);
__device__ float atomicAdd(float *place, float value);

#ifdef __CUDA_ARCH__
__device__ inline uint3 gpu_thread_index() {
  return {(unsigned)__nvvm_read_ptx_sreg_tid_x(), (unsigned)__nvvm_read_ptx_sreg_tid_y(), (unsigned)__nvvm_read_ptx_sreg_tid_z()};
}
__device__ inline uint3 gpu_block_index() {
  return {(unsigned)__nvvm_read_ptx_sreg_ctaid_x(), (unsigned)__nvvm_read_ptx_sreg_ctaid_y(), (unsigned)__nvvm_read_ptx_sreg_ctaid_z()};
}
__device__ inline dim3 gpu_block_size() {
  return dim3(__nvvm_read_ptx_sreg_ntid_x(), __nvvm_read_ptx_sreg_ntid_y(), __nvvm_read_ptx_sreg_ntid_z());
}
__device__ inline dim3 gpu_grid_size() {
  return dim3(__nvvm_read_ptx_sreg_nctaid_x(), __nvvm_read_ptx_sreg_nctaid_y(), __nvvm_read_ptx_sreg_nctaid_z());
}
__device__ inline int atomicAdd(int *p, int v) { return __nvvm_atom_add_gen_i(p, v); }
__device__ inline unsigned int atomicAdd(unsigned int *p, unsigned int v) { return (unsigned)__nvvm_atom_add_gen_i((int *)p, (int)v); }
__device__ inline float atomicAdd(float *p, float v) { return __nvvm_atom_add_gen_f(p, v); }
#endif

// Host side: the usual names. Each returns cudaSuccess or an error number.
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2,
       cudaErrorLaunchFailure = 4, cudaErrorInvalidDevicePointer = 17,
       cudaErrorNoKernel = 98, cudaErrorUnknown = 999 };
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1,
                      cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
typedef void *cudaStream_t;
extern "C" {
cudaError_t cudaMalloc(void **place, size_t bytes);
cudaError_t cudaFree(void *place);
cudaError_t cudaMemcpy(void *to, const void *from, size_t bytes, enum cudaMemcpyKind kind);
cudaError_t cudaMemset(void *place, int value, size_t bytes);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaGetLastError(void);
const char *cudaGetErrorString(cudaError_t error);
// What Clang 14 calls for kernel<<<grid, block, shared>>>(...), as seen in
// the objects it makes: our own functions in gpu-host.c.
cudaError_t cudaConfigureCall(dim3 grid, dim3 block, size_t shared = 0, cudaStream_t stream = 0);
cudaError_t cudaSetupArgument(const void *value, size_t bytes, size_t offset);
cudaError_t cudaLaunch(const void *stub);
}
template <class T> cudaError_t cudaMalloc(T **place, size_t bytes) { return cudaMalloc((void **)place, bytes); }

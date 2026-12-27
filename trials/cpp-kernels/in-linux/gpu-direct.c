// gpu-direct.c: the host side of gpu.h with the simulator inside the program.
// For the question "what if the GPU runtime ran inside Linux": the learner's
// program is linked with GPGPU-Sim and our driver layer (built natively for
// x86-64), and each cuda... call is a direct call of our gpu_... functions.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "sim_driver.h"

typedef struct { unsigned x, y, z; } dim3c;
enum { OK = 0, INVALID_VALUE = 1, NO_MEMORY = 2, LAUNCH_FAILED = 4, NO_KERNEL = 98 };
#define GUARD_BYTES 256
static unsigned char guard[GUARD_BYTES];
static struct { sim_devptr at; size_t size; } arrays[256];
static int array_count, started, last, sticky;
static const char *ptx_text;
static sim_module module;
static struct { const void *stub; const char *name; } kernels[64];
static int kernel_count;
static dim3c grid, block;
static size_t shared_bytes;
static unsigned char args[4096];
static size_t offsets[64], sizes[64];
static int arg_count;

static void start(void) {
  if (started) return;
  started = 1;
  for (int i = 0; i < GUARD_BYTES; i++) guard[i] = 129 + 37 * i % 126;
  char here[4096];
  if (!getcwd(here, sizeof here)) here[0] = 0;
  const char *dir = getenv("GPU_SIM_DIR") ? getenv("GPU_SIM_DIR") : "/opt/gpu";
  if (chdir(dir) != 0) { fprintf(stderr, "gpu: no folder %s\n", dir); exit(70); }
  int device; sim_context context;
  // The simulator writes its own notes on standard output while it starts; keep them out.
  fflush(stdout); int saved = dup(1); FILE *quiet = fopen("/dev/null", "w"); dup2(fileno(quiet), 1);
  int e = gpu_init(0);
  if (!e) e = gpu_device_get(&device, 0);
  if (!e) e = gpu_ctx_create(&context, 0, device);
  fflush(stdout); dup2(saved, 1); close(saved); fclose(quiet);
  if (here[0] && chdir(here) != 0) {}
  if (e) { fprintf(stderr, "gpu: the simulator did not start (%d)\n", e); exit(70); }
}

int cudaMalloc(void **place, size_t bytes) {
  start();
  sim_devptr at;
  if (!place) return last = INVALID_VALUE;
  if (gpu_mem_alloc(&at, bytes + GUARD_BYTES)) return last = NO_MEMORY;
  gpu_memcpy_host_to_device(at + bytes, guard, GUARD_BYTES);
  if (array_count < 256) { arrays[array_count].at = at; arrays[array_count].size = bytes; array_count++; }
  *place = (void *)at;
  return OK;
}
int cudaFree(void *place) {
  for (int i = 0; i < array_count; i++)
    if (arrays[i].at == (sim_devptr)place) { arrays[i] = arrays[--array_count]; gpu_mem_free((sim_devptr)place); return OK; }
  return place ? (last = INVALID_VALUE) : OK;
}
static int inside(sim_devptr at, size_t n) {
  for (int i = 0; i < array_count; i++)
    if (arrays[i].at <= at && at + n <= arrays[i].at + arrays[i].size) return 1;
  return 0;
}
int cudaMemcpy(void *to, const void *from, size_t bytes, int kind) {
  start();
  if (kind == 0) { memmove(to, from, bytes); return OK; }
  sim_devptr gpu = kind == 2 ? (sim_devptr)from : (sim_devptr)to;
  if (!inside(gpu, bytes)) {
    fprintf(stderr, "cudaMemcpy: %zu bytes at this address are not inside one array from cudaMalloc.\n", bytes);
    return last = INVALID_VALUE;
  }
  int e = kind == 1 ? gpu_memcpy_host_to_device((sim_devptr)to, from, bytes)
        : kind == 2 ? gpu_memcpy_device_to_host(to, (sim_devptr)from, bytes)
        : gpu_memcpy_device_to_device((sim_devptr)to, (sim_devptr)from, bytes);
  return e ? (last = INVALID_VALUE) : OK;
}
int cudaMemset(void *place, int value, size_t bytes) {
  start();
  if (!inside((sim_devptr)place, bytes)) return last = INVALID_VALUE;
  return gpu_memset_bytes((sim_devptr)place, (unsigned char)value, bytes) ? (last = INVALID_VALUE) : OK;
}
int cudaDeviceSynchronize(void) { return sticky; }
int cudaGetLastError(void) { int e = last; last = 0; return sticky ? sticky : e; }
const char *cudaGetErrorString(int e) {
  return e == OK ? "no error" : e == INVALID_VALUE ? "invalid value" : e == NO_MEMORY ? "out of memory on the simulated GPU"
       : e == LAUNCH_FAILED ? "the kernel failed" : e == NO_KERNEL ? "no such kernel" : "unknown error";
}
int cudaConfigureCall(dim3c g, dim3c b, size_t shared, void *stream) {
  (void)stream; grid = g; block = b; shared_bytes = shared; arg_count = 0; return OK;
}
int cudaSetupArgument(const void *value, size_t bytes, size_t offset) {
  if (offset + bytes > sizeof args || arg_count >= 64) return last = INVALID_VALUE;
  memcpy(args + offset, value, bytes); offsets[arg_count] = offset; sizes[arg_count] = bytes; arg_count++;
  return OK;
}
int cudaLaunch(const void *stub) {
  const char *name = 0;
  for (int i = 0; i < kernel_count; i++) if (kernels[i].stub == stub) name = kernels[i].name;
  if (!name || !ptx_text) return last = NO_KERNEL;
  if (sticky) return sticky;
  start();
  fflush(stdout); int saved = dup(1); FILE *quiet = fopen("/dev/null", "w"); dup2(fileno(quiet), 1);
  int e = module ? 0 : gpu_module_load_data(&module, ptx_text);
  sim_function f = 0;
  if (!e) e = gpu_module_get_function(&f, module, name);
  void *params[64];
  for (int i = 0; i < arg_count; i++) params[i] = args + offsets[i];
  if (!e) e = gpu_launch_kernel(f, grid.x, grid.y, grid.z, block.x, block.y, block.z, (unsigned)shared_bytes, 0, params, 0);
  if (!e) e = gpu_ctx_synchronize();
  fflush(stdout); dup2(saved, 1); close(saved); fclose(quiet);
  if (e) { fprintf(stderr, "The kernel failed on the simulated GPU (%d).\n", e); return sticky = LAUNCH_FAILED; }
  unsigned char band[GUARD_BYTES];
  for (int i = 0; i < array_count; i++) {
    gpu_memcpy_device_to_host(band, arrays[i].at + arrays[i].size, GUARD_BYTES);
    if (memcmp(band, guard, GUARD_BYTES)) {
      int first = 0; while (band[first] == guard[first]) first++;
      int which = 0;
      for (int a = 0; a < arg_count; a++) if (sizes[a] == 8 && *(sim_devptr *)(args + offsets[a]) == arrays[i].at) which = a + 1;
      fprintf(stderr, "The kernel wrote past the end of the array that is argument %d. The array has %zu bytes; the first changed byte after it is byte %zu. "
              "A real GPU usually gives no message here. Check the index before you write, for example with: if (i < n)\n",
              which, arrays[i].size, arrays[i].size + first);
      gpu_memcpy_host_to_device(arrays[i].at + arrays[i].size, guard, GUARD_BYTES);
      return sticky = LAUNCH_FAILED;
    }
  }
  return OK;
}
struct wrapper { int magic, version; const char *data; void *unused; };
void **__cudaRegisterFatBinary(void *w) {
  const char *data = ((struct wrapper *)w)->data;
  if (data && !strncmp(data, "PTX1", 4)) ptx_text = data + 4;
  static void *handle; return &handle;
}
void __cudaRegisterFatBinaryEnd(void **h) { (void)h; }
void __cudaUnregisterFatBinary(void **h) { (void)h; }
int __cudaRegisterFunction(void **h, const void *stub, char *device_name, const char *name, int limit,
                           void *a, void *b, void *c, void *d, int *e) {
  (void)h; (void)name; (void)limit; (void)a; (void)b; (void)c; (void)d; (void)e;
  if (kernel_count < 64) { kernels[kernel_count].stub = stub; kernels[kernel_count].name = device_name; kernel_count++; }
  return 0;
}
void __cudaRegisterVar(void **h, char *host, char *dev, const char *name, int ext, size_t size, int constant, int global) {
  (void)h; (void)host; (void)dev; (void)name; (void)ext; (void)size; (void)constant; (void)global;
}

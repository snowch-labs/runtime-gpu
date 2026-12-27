// SPDX-License-Identifier: MIT-0
// Copyright (c) 2026 Christopher Snow. No condition and no notice to keep: the text is in MIT-0.txt.
// gpu-direct.c: the CPU's side of gpu.h. Each cuda... word is a call of a gpu_... function of
// libsimulated-gpu.so, in the same program. gpucc links this file into every program.
//
// Written for this project from the public CUDA C++ Programming Guide. Clang calls some functions
// by itself. What cudaSetupArgument, cudaLaunch and __cudaRegister... get is taken from the code that
// Clang 14 makes for a small program: tests/linux/clang-calls.sh shows it. For cudaConfigureCall that
// code shows the name and the order of the values between <<< and >>>. The parameters are declared in
// gpu.h, after the guide's section on them, "Execution Configuration". No header and no source of a
// compiler was opened for any of this. The README has more on it.
#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "sim_driver.h"

typedef struct { unsigned x, y, z; } dim3;
enum { OK = 0, INVALID_VALUE = 1, NO_MEMORY = 2, INVALID_CONFIGURATION = 9, INVALID_POINTER = 17,
       INVALID_DIRECTION = 21, INVALID_FUNCTION = 98, OUT_OF_RESOURCES = 701, LAUNCH_FAILED = 719 };
enum { HOST_TO_HOST, HOST_TO_DEVICE, DEVICE_TO_HOST, DEVICE_TO_DEVICE };

// Bytes after every array, to see a kernel that writes past the end.
#define GUARD 256
static unsigned char guard[GUARD];
typedef struct { sim_devptr at; size_t size; } array;
static array *arrays;
static size_t array_count, array_room;

// The GPU code of each file of the program, and the kernels in it.
typedef struct { const char *ptx; sim_module loaded; } code;
typedef struct { const void *stub; const char *name; code *from; } kernel;
static kernel *kernels;
static size_t kernel_count, kernel_room;

// The launch that Clang is preparing: its sizes, then its arguments one by one.
#define MAX_ARGS 256
static dim3 grid, block;
static size_t shared_bytes, offsets[MAX_ARGS], sizes[MAX_ARGS];
static _Alignas(16) unsigned char args[4096];
static int arg_count, args_lost;

static int last;      // the newest error, until cudaGetLastError
static int broken;    // a kernel failed: no other kernel runs in this program

static void *grow(void *rows, size_t count, size_t *room, size_t size) {
  if (count < *room) return rows;
  *room = *room ? 2 * *room : 64;
  rows = realloc(rows, *room * size);
  if (!rows) { fputs("gpu: no memory\n", stderr); exit(70); }
  return rows;
}

// 1234567 as 1,234,567. Up to four numbers in one message.
static const char *number(size_t n) {
  static char texts[4][32];
  static int next;
  char *p = texts[next = (next + 1) % 4] + 31;
  int digits = 0;
  *p = 0;
  do { if (digits && digits % 3 == 0) *--p = ','; *--p = '0' + n % 10; digits++; } while (n /= 10);
  return p;
}

// The simulator writes notes of its own on standard output. Keep them out of the program's.
static int hush(void) {
  fflush(stdout);
  int kept = dup(1), quiet = open("/dev/null", O_WRONLY);
  if (quiet >= 0) { dup2(quiet, 1); close(quiet); }
  return kept;
}
static void unhush(int kept) {
  fflush(stdout);
  if (kept >= 0) { dup2(kept, 1); close(kept); } else close(1);
}

// Start the simulator, once. It reads its settings, gpgpusim.config, from the folder it is in.
static void start(void) {
  static int started;
  if (started) return;
  started = 1;
  for (int i = 0; i < GUARD; i++) guard[i] = 129 + 37 * i % 126;
  setenv("PTX_SIM_MODE_FUNC", "1", 1);
  Dl_info library;
  char folder[4096] = ".";
  if (dladdr((void *)gpu_init, &library) && strchr(library.dli_fname, '/') && strlen(library.dli_fname) < sizeof folder)
    *strrchr(strcpy(folder, library.dli_fname), '/') = 0;
  int here = open(".", O_RDONLY | O_DIRECTORY), kept = hush(), device, error = -1;
  sim_context context;
  if (chdir(folder) == 0 && access("gpgpusim.config", R_OK) == 0) {
    error = gpu_init(0);
    if (!error) error = gpu_device_get(&device, 0);
    if (!error) error = gpu_ctx_create(&context, 0, device);
  }
  unhush(kept);
  if (here < 0 || fchdir(here) != 0) error = -2;
  if (here >= 0) close(here);
  if (error) { fprintf(stderr, "The simulated GPU did not start (%d). Its files are in %s.\n", error, folder); exit(70); }
}

// The array that holds all these bytes, or none.
static array *inside(const void *place, size_t bytes) {
  sim_devptr at = (sim_devptr)place;
  for (size_t i = 0; i < array_count; i++)
    if (arrays[i].at <= at && at - arrays[i].at <= arrays[i].size && bytes <= arrays[i].size - (at - arrays[i].at)) return &arrays[i];
  return NULL;
}

int cudaMalloc(void **place, size_t bytes) {
  start();
  sim_devptr at;
  if (!place) return last = INVALID_VALUE;
  *place = NULL;
  if (!bytes) return OK;
  if (bytes > SIZE_MAX - GUARD || gpu_mem_alloc(&at, bytes + GUARD)) {
    fprintf(stderr, "cudaMalloc: the simulated GPU has no room for %s bytes.\n", number(bytes));
    return last = NO_MEMORY;
  }
  gpu_memcpy_host_to_device(at + bytes, guard, GUARD);
  arrays = grow(arrays, array_count, &array_room, sizeof *arrays);
  arrays[array_count++] = (array){at, bytes};
  *place = (void *)at;
  return OK;
}

int cudaFree(void *place) {
  if (!place) return OK;
  for (size_t i = 0; i < array_count; i++)
    if (arrays[i].at == (sim_devptr)place) {
      gpu_mem_free(arrays[i].at);
      arrays[i] = arrays[--array_count];
      return OK;
    }
  fputs("cudaFree: this pointer is not the start of GPU memory from cudaMalloc.\n", stderr);
  return last = INVALID_POINTER;
}

static int outside(const char *word, size_t bytes) {
  fprintf(stderr, "%s: %s bytes at this address are not inside one array from cudaMalloc.\n", word, number(bytes));
  return last = INVALID_VALUE;
}

int cudaMemcpy(void *to, const void *from, size_t bytes, int kind) {
  start();
  if (kind < HOST_TO_HOST || kind > DEVICE_TO_DEVICE) return last = INVALID_DIRECTION;
  if (!bytes) return OK;
  int to_gpu = kind == HOST_TO_DEVICE || kind == DEVICE_TO_DEVICE, from_gpu = kind >= DEVICE_TO_HOST;
  if ((to_gpu && !inside(to, bytes)) || (from_gpu && !inside(from, bytes))) return outside("cudaMemcpy", bytes);
  if ((!to_gpu && inside(to, 1)) || (!from_gpu && inside(from, 1))) {
    fputs("cudaMemcpy: a pointer to GPU memory is where this direction needs a pointer to CPU memory. The order is: to, from, bytes, direction.\n", stderr);
    return last = INVALID_DIRECTION;
  }
  if (!to || !from) return last = INVALID_VALUE;
  if (kind == HOST_TO_HOST) { memmove(to, from, bytes); return OK; }
  int error = kind == HOST_TO_DEVICE ? gpu_memcpy_host_to_device((sim_devptr)to, from, bytes)
            : kind == DEVICE_TO_HOST ? gpu_memcpy_device_to_host(to, (sim_devptr)from, bytes)
            : gpu_memcpy_device_to_device((sim_devptr)to, (sim_devptr)from, bytes);
  return error ? (last = INVALID_VALUE) : OK;
}

int cudaMemset(void *place, int value, size_t bytes) {
  start();
  if (!bytes) return OK;
  if (!inside(place, bytes)) return outside("cudaMemset", bytes);
  return gpu_memset_bytes((sim_devptr)place, (unsigned char)value, bytes) ? (last = INVALID_VALUE) : OK;
}

int cudaDeviceSynchronize(void) { return broken; }
int cudaGetLastError(void) { int error = last; last = OK; return broken ? broken : error; }
const char *cudaGetErrorString(int error) {
  switch (error) {
    case OK: return "nothing went wrong";
    case INVALID_VALUE: return "invalid value";
    case NO_MEMORY: return "out of memory on the simulated GPU";
    case INVALID_CONFIGURATION: return "a block or a grid of this size is not possible";
    case INVALID_POINTER: return "not a pointer to GPU memory";
    case INVALID_DIRECTION: return "the direction of the copy does not fit its pointers";
    case INVALID_FUNCTION: return "no such kernel";
    case OUT_OF_RESOURCES: return "the kernel needs more shared memory than a block has";
    case LAUNCH_FAILED: return "the kernel failed";
    default: return "unknown error";
  }
}

// ---- Names ---------------------------------------------------------------------------------

// The compiler's name for a kernel holds its own name and the types of its parameters, such as
// _Z3addPKfS0_Pfi for add(const float *, const float *, float *, int).
static const char *skip_name(const char *mangled, int *length) {
  const char *p = mangled;
  *length = 0;
  if (strncmp(p, "_Z", 2)) return NULL;
  p += 2;
  if (*p == 'L') p++;    // a static function
  if (!isdigit((unsigned char)*p)) return NULL;
  int n = (int)strtol(p, (char **)&p, 10);
  if (n <= 0 || strlen(p) < (size_t)n) return NULL;
  *length = n;
  return p;
}
static const char *short_name(const char *mangled) {
  static char text[128];
  int n;
  const char *p = skip_name(mangled, &n);
  if (!p) return mangled;
  snprintf(text, sizeof text, "%.*s", n, p);
  return text;
}

// The type that parameter `wanted` points to, as its letter in that name, or 0: not a pointer to
// a simple type, or a name that this does not read.
static char pointed_type(const char *mangled, int wanted) {
  struct part { char type; int pointer; } seen[2 * MAX_ARGS], now;   // what S_, S0_, S1_ ... stand for
  int n, count = 0;
  const char *p = skip_name(mangled, &n);
  if (!p) return 0;
  p += n;
  for (int i = 0; *p && i <= wanted; i++) {
    char prefix[8];
    int depth = 0;
    while (*p && strchr("PKV", *p) && depth < 8) prefix[depth++] = *p++;
    if (*p == 'S' && (p[1] == '_' || isdigit((unsigned char)p[1]) || isupper((unsigned char)p[1]))) {
      p++;
      int at = 0;
      if (*p != '_') { for (; *p && *p != '_'; p++) at = 36 * at + (isdigit((unsigned char)*p) ? *p - '0' : *p - 'A' + 10); at++; }
      if (*p++ != '_' || at >= count) return 0;
      now = seen[at];
    } else if (isdigit((unsigned char)*p)) {           // a struct
      int length = (int)strtol(p, (char **)&p, 10);
      if (length <= 0 || strlen(p) < (size_t)length) return 0;
      p += length;
      now = (struct part){0, 0};
      seen[count++] = now;
    } else if (*p && strchr("cahbstijlmxyfd", *p)) now = (struct part){*p++, 0};
    else return 0;
    while (depth) {
      // const and volatile together make one step.
      int pointer = prefix[--depth] == 'P';
      if (!pointer) while (depth && prefix[depth - 1] != 'P') depth--;
      now.pointer += pointer;
      if (count >= 2 * MAX_ARGS - 1) return 0;
      seen[count++] = now;
    }
    if (i == wanted) return now.pointer == 1 ? now.type : 0;
  }
  return 0;
}
static const struct { char letter; int size; const char *name; } types[] = {
  {'c', 1, "char"}, {'a', 1, "signed char"}, {'h', 1, "unsigned char"}, {'b', 1, "bool"}, {'s', 2, "short"},
  {'t', 2, "unsigned short"}, {'i', 4, "int"}, {'j', 4, "unsigned int"}, {'f', 4, "float"}, {'l', 8, "long"},
  {'m', 8, "unsigned long"}, {'x', 8, "long long"}, {'y', 8, "unsigned long long"}, {'d', 8, "double"}};

// ---- Launches ------------------------------------------------------------------------------

int cudaConfigureCall(dim3 g, dim3 b, size_t shared, void *stream) {
  (void)stream;
  grid = g; block = b; shared_bytes = shared; arg_count = 0; args_lost = 0;
  return OK;
}
int cudaSetupArgument(const void *value, size_t bytes, size_t offset) {
  if (offset > sizeof args || bytes > sizeof args - offset || arg_count >= MAX_ARGS) { args_lost = 1; return last = INVALID_VALUE; }
  memcpy(args + offset, value, bytes);
  offsets[arg_count] = offset; sizes[arg_count++] = bytes;
  return OK;
}

// A kernel wrote after the end of this array: say where, in values of the array's own type.
static void tell_past_end(const char *name, const array *a, size_t first) {
  fprintf(stderr, "The kernel %s wrote past the end of the array", short_name(name));
  for (int i = 0; i < arg_count; i++) {
    if (sizes[i] != 8 || memcmp(args + offsets[i], &a->at, 8)) continue;
    fprintf(stderr, " that is argument %d", i + 1);
    char letter = pointed_type(name, i);
    for (size_t t = 0; letter && t < sizeof types / sizeof *types; t++)
      if (types[t].letter == letter && a->size % types[t].size == 0) {
        size_t count = a->size / types[t].size;
        fprintf(stderr, ". The array has %s values of type %s, so the last index is %s. The kernel wrote at index %s. ",
                number(count), types[t].name, number(count - 1), number((a->size + first) / types[t].size));
        goto told;
      }
    break;
  }
  fprintf(stderr, ". The array has %s bytes. ", number(a->size));
told:
  fputs("A real GPU usually gives no message here: the write can damage other data. "
        "Check the index before you write, for example with: if (i < n)\n", stderr);
}

int cudaLaunch(const void *stub) {
  kernel *k = NULL;
  for (size_t i = 0; i < kernel_count; i++) if (kernels[i].stub == stub) k = &kernels[i];
  if (!k || !k->from->ptx) return last = INVALID_FUNCTION;
  if (broken) return broken;
  if (args_lost) { fprintf(stderr, "The kernel %s has too many arguments.\n", short_name(k->name)); return last = INVALID_VALUE; }
  unsigned long long threads = (unsigned long long)block.x * block.y;
  threads = threads > 1024 ? threads : threads * block.z;
  if (threads < 1 || threads > 1024) {
    fprintf(stderr, "The launch of %s asks for %s x %s x %s threads in a block. A block can have 1 to 1,024 threads.\n",
            short_name(k->name), number(block.x), number(block.y), number(block.z));
    return last = INVALID_CONFIGURATION;
  }
  if (!grid.x || !grid.y || !grid.z) {
    fprintf(stderr, "The launch of %s asks for no block. A grid has at least 1 block.\n", short_name(k->name));
    return last = INVALID_CONFIGURATION;
  }
  start();
  void *values[MAX_ARGS];
  for (int i = 0; i < arg_count; i++) values[i] = args + offsets[i];
  sim_function function = NULL;
  int kept = hush();
  int error = k->from->loaded ? 0 : gpu_module_load_data(&k->from->loaded, k->from->ptx);
  if (!error) error = gpu_module_get_function(&function, k->from->loaded, k->name);
  if (!error) error = gpu_launch_kernel(function, grid.x, grid.y, grid.z, block.x, block.y, block.z, (unsigned)shared_bytes, 0, values, 0);
  if (!error) error = gpu_ctx_synchronize();
  unhush(kept);
  if (error == SIM_LAUNCH_OUT_OF_RESOURCES) {
    fprintf(stderr, "The kernel %s needs more shared memory than a block has.\n", short_name(k->name));
    return last = OUT_OF_RESOURCES;
  }
  if (error) {
    fprintf(stderr, "The kernel %s failed on the simulated GPU (%d).\n", short_name(k->name), error);
    return broken = LAUNCH_FAILED;
  }
  unsigned char band[GUARD];
  for (size_t i = 0; i < array_count; i++) {
    sim_devptr end = arrays[i].at + arrays[i].size;
    gpu_memcpy_device_to_host(band, end, GUARD);
    if (!memcmp(band, guard, GUARD)) continue;
    size_t first = 0;
    while (band[first] == guard[first]) first++;
    tell_past_end(k->name, &arrays[i], first);
    gpu_memcpy_host_to_device(end, guard, GUARD);
    broken = LAUNCH_FAILED;
  }
  return broken;
}

// ---- What Clang calls before main -----------------------------------------------------------

// The GPU code that gpucc puts into a program is text: "PTX1", the PTX, a zero byte. Clang gives a
// record of two ints and two pointers. The first pointer is to that text.
struct record { int numbers[2]; const char *data; void *other; };
void **__cudaRegisterFatBinary(void *given) {
  const char *data = ((struct record *)given)->data;
  code *c = calloc(1, sizeof *c);
  if (!c) { fputs("gpu: no memory\n", stderr); exit(70); }
  if (data && !strncmp(data, "PTX1", 4)) c->ptx = data + 4;
  return (void **)c;
}
// For each kernel: what __cudaRegisterFatBinary gave back, the function that cudaLaunch gets, and the
// kernel's name in the PTX. Clang passes seven values more, which this does not need.
int __cudaRegisterFunction(void **c, const void *stub, const char *name) {
  kernels = grow(kernels, kernel_count, &kernel_room, sizeof *kernels);
  kernels[kernel_count++] = (kernel){stub, name, (code *)c};
  return 0;
}
// Nothing to do: variables of the GPU are in the PTX, and the end of the program frees everything.
void __cudaRegisterVar(void) {}
void __cudaUnregisterFatBinary(void) {}

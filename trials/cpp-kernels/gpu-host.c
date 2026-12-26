// gpu-host.c: the host side of gpu.h for a C++ program in runtime-linux.
// Each request goes as one line over the serial line /dev/ttyS2 to the page,
// which runs it on the simulated GPU of runtime-gpu and answers with one line.
// Written for this trial. The functions that Clang calls (cudaConfigureCall,
// cudaSetupArgument, cudaLaunch and the __cudaRegister... ones) were read from
// the undefined names in the objects that Clang 14 makes, not from a header.
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <unistd.h>

typedef struct { unsigned x, y, z; } dim3c;
enum { OK = 0, INVALID_VALUE = 1, NO_MEMORY = 2, LAUNCH_FAILED = 4, BAD_POINTER = 17, NO_KERNEL = 98, UNKNOWN = 999 };

static int line_fd = -1, sticky = 0, last = 0;
static const char *ptx_text;
static int ptx_sent;
static struct { const void *stub; const char *name; } kernels[64];
static int kernel_count;
static dim3c grid, block;
static size_t shared_bytes;
static unsigned char args[4096];
static char arg_list[1024];   // offset:size,offset:size
static size_t args_end;

static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static char *b64(const unsigned char *in, size_t n) {
  char *out = malloc(4 * ((n + 2) / 3) + 1), *o = out;
  for (size_t i = 0; i < n; i += 3) {
    unsigned v = in[i] << 16 | (i + 1 < n ? in[i + 1] << 8 : 0) | (i + 2 < n ? in[i + 2] : 0);
    *o++ = B64[v >> 18 & 63]; *o++ = B64[v >> 12 & 63];
    *o++ = i + 1 < n ? B64[v >> 6 & 63] : '='; *o++ = i + 2 < n ? B64[v & 63] : '=';
  }
  *o = 0; return out;
}
static size_t unb64(const char *in, unsigned char *out, size_t room) {
  size_t n = 0; unsigned v = 0; int bits = 0;
  for (; *in && *in != ' ' && *in != '\n'; in++) {
    const char *p = strchr(B64, *in); if (!p) continue;
    v = v << 6 | (unsigned)(p - B64); bits += 6;
    if (bits >= 8) { bits -= 8; if (n < room) out[n] = v >> bits & 255; n++; }
  }
  return n;
}

// Send one request line, wait for the answer line "A code rest". Returns the code;
// *rest points into a buffer that lives until the next request.
static char *answer;
static size_t answer_room;

#ifdef __EMSCRIPTEN__
// Built ahead of time for the page, without Linux: the page answers each line itself.
#include <emscripten.h>
EM_ASYNC_JS(char *, gpu_line, (const char *request), {
  const answer = await Module.gpuLine(UTF8ToString(request));
  return stringToNewUTF8(answer);
});
static int ask(const char *request, char **rest) {
  char *a = gpu_line(request);
  free(answer); answer = a;
  char *after;
  int code = (int)strtol(a + 2, &after, 10);
  if (rest) *rest = *after ? after + 1 : after;
  return code;
}
#else
static void open_line(void) {
  if (line_fd >= 0) return;
  const char *path = getenv("GPU_LINE") ? getenv("GPU_LINE") : "/dev/ttyS2";
  line_fd = open(path, O_RDWR | O_NOCTTY);
  if (line_fd < 0) { fprintf(stderr, "gpu: cannot open %s: %s\n", path, strerror(errno)); exit(70); }
  struct termios t;
  if (tcgetattr(line_fd, &t) == 0) { cfmakeraw(&t); cfsetspeed(&t, B115200); tcsetattr(line_fd, TCSANOW, &t); }
}

static int ask(const char *request, char **rest) {
  open_line();
  size_t n = strlen(request);
  for (size_t done = 0; done < n;) {
    ssize_t w = write(line_fd, request + done, n - done);
    if (w < 0) { if (errno == EINTR) continue; perror("gpu: write"); exit(70); }
    done += w;
  }
  size_t len = 0;
  for (;;) {
    if (len + 4096 > answer_room) answer = realloc(answer, answer_room = answer_room * 2 + 65536);
    ssize_t r = read(line_fd, answer + len, 4096);
    if (r < 0) { if (errno == EINTR) continue; perror("gpu: read"); exit(70); }
    if (r == 0) { fprintf(stderr, "gpu: the line closed\n"); exit(70); }
    len += r;
    char *end = memchr(answer, '\n', len);
    if (end) { *end = 0; break; }
  }
  // The line starts with "A ". Skip anything before it.
  char *a = strstr(answer, "A ");
  if (!a) { fprintf(stderr, "gpu: no answer\n"); exit(70); }
  char *after;
  int code = (int)strtol(a + 2, &after, 10);
  if (rest) *rest = *after ? after + 1 : after;
  return code;
}
#endif

// An answer with a message: the page sends it in base64, and this prints it.
static int failed(int code, char *rest) {
  if (*rest) {
    size_t room = strlen(rest);
    unsigned char *text = malloc(room + 1);
    size_t n = unb64(rest, text, room); text[n] = 0;
    fprintf(stderr, "%s\n", text); free(text);
  }
  return last = code;
}

static int send_ptx(void) {
  if (ptx_sent) return OK;
  if (!ptx_text) return NO_KERNEL;
  char *e = b64((const unsigned char *)ptx_text, strlen(ptx_text));
  char *req = malloc(strlen(e) + 16), *rest;
  sprintf(req, "G ptx %s\n", e); free(e);
  int code = ask(req, &rest); free(req);
  if (code) return failed(code, rest);
  ptx_sent = 1; return OK;
}

int cudaMalloc(void **place, size_t bytes) {
  char req[64], *rest;
  if (!place) return last = INVALID_VALUE;
  snprintf(req, sizeof req, "G malloc %zu\n", bytes);
  int code = ask(req, &rest);
  if (code) return failed(code, rest);
  *place = (void *)(uintptr_t)strtoull(rest, 0, 10);
  return OK;
}
int cudaFree(void *place) {
  char req[64], *rest;
  snprintf(req, sizeof req, "G free %llu\n", (unsigned long long)(uintptr_t)place);
  int code = ask(req, &rest);
  return code ? failed(code, rest) : OK;
}
int cudaMemset(void *place, int value, size_t bytes) {
  char req[96], *rest;
  snprintf(req, sizeof req, "G memset %llu %d %zu\n", (unsigned long long)(uintptr_t)place, value & 255, bytes);
  int code = ask(req, &rest);
  return code ? failed(code, rest) : OK;
}
int cudaMemcpy(void *to, const void *from, size_t bytes, int kind) {
  char *rest; int code;
  if (kind == 1) {   // host to device
    char *e = b64(from, bytes), *req = malloc(strlen(e) + 64);
    sprintf(req, "G h2d %llu %zu %s\n", (unsigned long long)(uintptr_t)to, bytes, e); free(e);
    code = ask(req, &rest); free(req);
    return code ? failed(code, rest) : OK;
  }
  if (kind == 2) {   // device to host
    char req[96];
    snprintf(req, sizeof req, "G d2h %llu %zu\n", (unsigned long long)(uintptr_t)from, bytes);
    code = ask(req, &rest);
    if (code) return failed(code, rest);
    unb64(rest, to, bytes);
    return OK;
  }
  if (kind == 0) { memmove(to, from, bytes); return OK; }
  char req[128];
  snprintf(req, sizeof req, "G d2d %llu %llu %zu\n", (unsigned long long)(uintptr_t)to, (unsigned long long)(uintptr_t)from, bytes);
  code = ask(req, &rest);
  return code ? failed(code, rest) : OK;
}
int cudaDeviceSynchronize(void) { return sticky ? sticky : OK; }
int cudaGetLastError(void) { int e = last; last = 0; return sticky ? sticky : e; }
const char *cudaGetErrorString(int e) {
  switch (e) {
    case OK: return "no error";
    case INVALID_VALUE: return "invalid value";
    case NO_MEMORY: return "out of memory on the simulated GPU";
    case LAUNCH_FAILED: return "the kernel failed";
    case BAD_POINTER: return "not a pointer to GPU memory";
    case NO_KERNEL: return "no such kernel";
    default: return "unknown error";
  }
}

int cudaConfigureCall(dim3c g, dim3c b, size_t shared, void *stream) {
  (void)stream; grid = g; block = b; shared_bytes = shared; args_end = 0; arg_list[0] = 0;
  return OK;
}
int cudaSetupArgument(const void *value, size_t bytes, size_t offset) {
  if (offset + bytes > sizeof args) return last = INVALID_VALUE;
  memcpy(args + offset, value, bytes);
  if (offset + bytes > args_end) args_end = offset + bytes;
  size_t used = strlen(arg_list);
  snprintf(arg_list + used, sizeof arg_list - used, "%s%zu:%zu", used ? "," : "", offset, bytes);
  return OK;
}
int cudaLaunch(const void *stub) {
  const char *name = 0; char *rest;
  for (int i = 0; i < kernel_count; i++) if (kernels[i].stub == stub) name = kernels[i].name;
  if (!name) return last = NO_KERNEL;
  if (sticky) return sticky;
  int code = send_ptx();
  if (code) return code;
  char *e = b64(args, args_end), *req = malloc(strlen(e) + strlen(name) + 1200);
  sprintf(req, "G launch %s %u %u %u %u %u %u %zu %s %s\n", name, grid.x, grid.y, grid.z,
          block.x, block.y, block.z, shared_bytes, arg_list[0] ? arg_list : "-", args_end ? e : "-");
  free(e);
  code = ask(req, &rest); free(req);
  if (code) { failed(code, rest); sticky = code; }
  return code;
}

// Clang registers the embedded GPU code and each kernel before main. The
// embedded "binary" is our own wrapping of the PTX: "PTX1", then the text.
struct wrapper { int magic, version; const char *data; void *unused; };
void **__cudaRegisterFatBinary(void *w) {
  const char *data = ((struct wrapper *)w)->data;
  if (data && !strncmp(data, "PTX1", 4)) ptx_text = data + 4;
  static void *handle; return &handle;
}
void __cudaRegisterFatBinaryEnd(void **handle) { (void)handle; }
void __cudaUnregisterFatBinary(void **handle) { (void)handle; }
int __cudaRegisterFunction(void **handle, const void *stub, char *device_name, const char *name,
                            int limit, void *a, void *b, void *c, void *d, int *e) {
  (void)handle; (void)name; (void)limit; (void)a; (void)b; (void)c; (void)d; (void)e;
  if (kernel_count < 64) { kernels[kernel_count].stub = stub; kernels[kernel_count].name = device_name; kernel_count++; }
  return 0;
}
void __cudaRegisterVar(void **handle, char *host, char *device, const char *name, int ext, size_t size, int constant, int global) {
  (void)handle; (void)host; (void)device; (void)name; (void)ext; (void)size; (void)constant; (void)global;
}

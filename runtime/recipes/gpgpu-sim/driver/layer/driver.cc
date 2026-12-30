// SPDX-License-Identifier: MIT
// Written clean-room from docs/clean-room/driver-spec.md.
//
// The driver API layer over GPGPU-Sim (sections 1 to 4 and 12 of the
// specification). Numba calls it through ctypes as simulated-gpu.so; a C++ course
// calls it as a standalone Emscripten module. All work is synchronous and on
// the caller's thread: every copy and launch is complete when it returns.
//
// Section references in comments ("3.5", "O-24") are to the specification.
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "gpgpu_context.h"
#include "sim_driver.h"
#include "gpgpu-sim/timing_record.h"

// Defined in GPGPU-Sim's cuda-sim.cc; no header declares it.
unsigned max_cta(const struct gpgpu_ptx_sim_info *kernel_info,
                 unsigned threads_per_cta, unsigned int warp_size,
                 unsigned int n_thread_per_shader,
                 unsigned int gpgpu_shmem_size,
                 unsigned int gpgpu_shader_registers,
                 unsigned int max_cta_per_core);

namespace {

// ------------------------------------------------------------ constants

constexpr int kSlots = 2;                         // physical devices (3.2)
constexpr size_t kHeapStart = 0xC0000000u;        // GLOBAL_HEAP_START (2.2)
constexpr size_t kSlotSpan = 0x20000000u;         // address range per slot
constexpr size_t kPoolBytes = 64u << 20;          // 64 MiB per slot (3.5)
constexpr size_t kGranule = 256;                  // allocation unit (3.5)
// Managed memory lives at host addresses, which the simulator treats as global
// memory only below its static-allocation limit (STATIC_ALLOC_LIMIT, 2.2).
constexpr size_t kStaticAllocLimit = 0xC0000000u - (80ull * 2048 * 16384 + 80ull * 96 * 1024);
#ifdef __EMSCRIPTEN__
constexpr bool kManaged = true;
#else  // Linux: host addresses are far above that limit, so there is no managed memory (O-33).
constexpr bool kManaged = false;
#endif
constexpr int kDriverVersion = 12020;             // O-4
constexpr int kDefaultCooperativeBlocks = 80;     // O-19
constexpr unsigned kMaxBlockThreads = 1024;
constexpr char kDeviceName[] = "GPGPU-Sim";       // O-6

// Device attributes (Numba enums.py) the layer gives values (3.2).
enum {
  ATTR_MAX_THREADS_PER_BLOCK = 1,
  ATTR_MAX_BLOCK_DIM_X = 2,
  ATTR_MAX_BLOCK_DIM_Y = 3,
  ATTR_MAX_BLOCK_DIM_Z = 4,
  ATTR_MAX_GRID_DIM_X = 5,
  ATTR_MAX_GRID_DIM_Y = 6,
  ATTR_MAX_GRID_DIM_Z = 7,
  ATTR_MAX_SHARED_MEMORY_PER_BLOCK = 8,
  ATTR_TOTAL_CONSTANT_MEMORY = 9,
  ATTR_WARP_SIZE = 10,
  ATTR_MAX_REGISTERS_PER_BLOCK = 12,
  ATTR_CLOCK_RATE = 13,
  ATTR_MULTIPROCESSOR_COUNT = 16,
  ATTR_PCI_BUS_ID = 33,
  ATTR_MEMORY_CLOCK_RATE = 36,
  ATTR_GLOBAL_MEMORY_BUS_WIDTH = 37,
  ATTR_L2_CACHE_SIZE = 38,
  ATTR_MAX_THREADS_PER_MULTI_PROCESSOR = 39,
  ATTR_UNIFIED_ADDRESSING = 41,
  ATTR_COMPUTE_CAPABILITY_MAJOR = 75,
  ATTR_COMPUTE_CAPABILITY_MINOR = 76,
  ATTR_GLOBAL_L1_CACHE_SUPPORTED = 79,
  ATTR_LOCAL_L1_CACHE_SUPPORTED = 80,
  ATTR_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81,
  ATTR_MAX_REGISTERS_PER_MULTIPROCESSOR = 82,
  ATTR_MANAGED_MEMORY = 83,
  ATTR_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO = 87,
  ATTR_COOPERATIVE_LAUNCH = 95,
  ATTR_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97,
};

// Function attributes (2.2).
enum {
  FATTR_MAX_THREADS_PER_BLOCK = 0,
  FATTR_SHARED_SIZE_BYTES = 1,
  FATTR_CONST_SIZE_BYTES = 2,
  FATTR_LOCAL_SIZE_BYTES = 3,
  FATTR_NUM_REGS = 4,
  FATTR_PTX_VERSION = 5,
  FATTR_BINARY_VERSION = 6,
};

// JIT options of gpu_module_load_data_ex (2.2).
enum {
  JIT_INFO_LOG_BUFFER = 3,
  JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4,
  JIT_ERROR_LOG_BUFFER = 5,
  JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6,
};

// Pointer attributes (2.2).
enum {
  PATTR_CONTEXT = 1,
  PATTR_MEMORY_TYPE = 2,
  PATTR_DEVICE_POINTER = 3,
  PATTR_IS_MANAGED = 8,
  PATTR_DEVICE_ORDINAL = 9,
  PATTR_RANGE_START_ADDR = 11,
  PATTR_RANGE_SIZE = 12,
  PATTR_MAPPED = 13,
};
constexpr unsigned kMemoryTypeDevice = 2;
constexpr unsigned kMemAttachGlobal = 1, kMemAttachHost = 2;  // cuMemAllocManaged flags

constexpr unsigned kHostAllocDeviceMap = 2;   // also the registration flag
constexpr unsigned kContextFlagsMask = 0xff;
constexpr unsigned kEventFlagsMask = 0x7;
constexpr unsigned kEventDisableTiming = 2;
constexpr unsigned kStreamNonBlocking = 1;

// ---------------------------------------------------------------- state

struct Module;
struct Function;

struct Context {
  int slot;
  bool primary;
  unsigned retain_count = 0;
  unsigned flags = 0;
  bool active = false;     // primary: retained at least once; others: true
  std::set<Module *> modules;
  std::set<size_t> allocations;   // base addresses
  std::set<Context *> peers;      // contexts this one may access (3.9)
};

struct Function {
  Module *module;
  function_info *info;
  gpgpu_ptx_sim_info kinfo;  // what was passed to set_kernel_info (4.2)
  unsigned max_threads;      // 1024, or the .maxntid product
  unsigned live_regs;        // registers by liveness, for timed launches
};

struct Module {
  Context *owner;
  symbol_table *table;
  size_t static_start, static_end;  // static data range (4.2 step 4)
  float version;                    // .version, e.g. 7.0
  unsigned ptx_version, sm_target;  // major * 10 + minor, sm number
  std::string target_ext[2];        // .target extensions, if any
  std::map<std::string, Function *> entries;
};

struct Allocation {
  size_t base;
  size_t rounded;    // charged to the pool
  size_t requested;  // reported by gpu_mem_get_address_range (O-17)
  Context *owner;
  bool managed = false;  // gpu_mem_alloc_managed: host memory at the same address
};

struct Stream {
  unsigned flags;
};

struct Event {
  unsigned flags;
  bool recorded = false;
  double time_ms = 0;
};

struct HostBlock {
  size_t bytes;
  unsigned flags;
};

// The free ranges of one slot's pool, coalesced: base address -> length.
struct Pool {
  std::map<size_t, size_t> free_ranges;
  size_t used = 0;
};

struct Visibility {
  int count = 1;              // default: one device, slot 0 (1.3)
  int slot[kSlots] = {0, 1};  // ordinal -> slot
  unsigned links = 0;         // bit (to * 2 + from): ordinal to accesses from
};

bool g_initialized = false;
gpgpu_context *g_ctx = nullptr;
gpgpu_sim *g_gpu = nullptr;
symbol_table *g_base_table = nullptr;  // parent of every module table (4.2)
unsigned g_module_counter = 0;

Visibility g_vis;
unsigned char g_uuid[kSlots][16] = {
    // O-7: fixed, distinct per slot (differ in the last byte).
    {0x73, 0x69, 0x6d, 0x2d, 0x67, 0x70, 0x75, 0x2d, 0x73, 0x6c, 0x6f, 0x74,
     0x00, 0x00, 0x00, 0x00},
    {0x73, 0x69, 0x6d, 0x2d, 0x67, 0x70, 0x75, 0x2d, 0x73, 0x6c, 0x6f, 0x74,
     0x00, 0x00, 0x00, 0x01},
};

Context *g_primary[kSlots] = {nullptr, nullptr};
std::vector<Context *> g_stack;             // the context stack (3.3)
std::set<Context *> g_contexts;             // live contexts
std::set<Context *> g_destroyed;            // destroyed, still recognised
std::map<size_t, Allocation> g_allocations; // base -> allocation
std::set<size_t> g_reset_freed;             // released by a reset (O-16)
// One pool per slot, and one more for managed memory: an arena of host memory
// below kStaticAllocLimit, taken at the first managed allocation (O-33).
constexpr int kManagedPool = kSlots;
Pool g_pools[kSlots + 1];
size_t g_arena = 0;
std::set<Module *> g_modules;
std::set<Function *> g_functions;
std::set<Stream *> g_streams;
std::set<Event *> g_events;
std::map<void *, HostBlock> g_host_blocks;  // gpu_mem_host_alloc
std::map<size_t, size_t> g_registered;      // gpu_mem_host_register base -> size

// Functions the parser declares while a module loads (register_ptx_function).
std::vector<std::pair<std::string, function_info *>> *g_declaring = nullptr;

// Options read from gpgpusim.config that no simulator accessor exposes.
std::map<std::string, std::string> g_config_options;

// -------------------------------------------------------------- helpers

size_t round_up(size_t value, size_t unit) {
  return (value + unit - 1) / unit * unit;
}

double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

size_t slot_base(int slot) { return kHeapStart + slot * kSlotSpan; }

// The slot a device address belongs to, or -1 (static data, host, ...).
int slot_of(size_t address) {
  if (address < kHeapStart) return -1;
  size_t slot = (address - kHeapStart) / kSlotSpan;
  return slot < (size_t)kSlots ? (int)slot : -1;
}

// The visible ordinal that maps to a slot, or -1.
int ordinal_of(int slot) {
  for (int i = 0; i < g_vis.count; i++)
    if (g_vis.slot[i] == slot) return i;
  return -1;
}

bool valid_ordinal(int ordinal) {
  return ordinal >= 0 && ordinal < g_vis.count;
}

bool can_access(int to, int from) {  // ordinals (O-2)
  if (to == from || !valid_ordinal(to) || !valid_ordinal(from)) return false;
  return (g_vis.links >> (to * 2 + from)) & 1u;
}

Context *current() { return g_stack.empty() ? nullptr : g_stack.back(); }

// The current context, if it may be used for work (3.3).
Context *usable_current() {
  Context *c = current();
  if (!c || (c->primary && !c->active)) return nullptr;
  return c;
}

bool valid_stream(sim_stream s) {
  uintptr_t value = (uintptr_t)s;
  return value <= 2 || g_streams.count((Stream *)s);  // 0, 1, 2 are special
}

memory_space *global_memory() { return g_gpu->get_global_memory(); }

// Memory access in block-sized pieces through the simulator's global memory
// object (the one gpgpu_t::memcpy_to_gpu and friends use, 4.4).
constexpr size_t kChunk = 4096;

void device_write(size_t target, const void *source, size_t bytes) {
  const unsigned char *from = (const unsigned char *)source;
  while (bytes) {
    size_t n = std::min(bytes, kChunk - (target % kChunk));
    global_memory()->write(target, n, from, NULL, NULL);
    target += n;
    from += n;
    bytes -= n;
  }
}

void device_read(void *target, size_t source, size_t bytes) {
  unsigned char *to = (unsigned char *)target;
  while (bytes) {
    size_t n = std::min(bytes, kChunk - (source % kChunk));
    global_memory()->read(source, n, to);
    source += n;
    to += n;
    bytes -= n;
  }
}

void device_fill(size_t target, unsigned char value, size_t bytes) {
  unsigned char block[kChunk];
  memset(block, value, sizeof block);
  while (bytes) {
    size_t n = std::min(bytes, kChunk - (target % kChunk));
    global_memory()->write(target, n, block, NULL, NULL);
    target += n;
    bytes -= n;
  }
}

// Zero a range, writing only the blocks that hold non-zero bytes: blocks
// never written read as zero and stay unallocated in the simulator (O-24).
void device_zero(size_t target, size_t bytes) {
  unsigned char block[kChunk];
  static const unsigned char zeros[kChunk] = {0};
  while (bytes) {
    size_t n = std::min(bytes, kChunk - (target % kChunk));
    global_memory()->read(target, n, block);
    if (memcmp(block, zeros, n)) global_memory()->write(target, n, zeros, NULL, NULL);
    target += n;
    bytes -= n;
  }
}

void device_copy(size_t target, size_t source, size_t bytes) {
  unsigned char block[kChunk];
  if (target > source && target < source + bytes) {  // overlap: copy backwards
    while (bytes) {
      size_t n = std::min(bytes, kChunk);
      bytes -= n;
      device_read(block, source + bytes, n);
      device_write(target + bytes, block, n);
    }
    return;
  }
  while (bytes) {
    size_t n = std::min(bytes, kChunk);
    device_read(block, source, n);
    device_write(target, block, n);
    source += n;
    target += n;
    bytes -= n;
  }
}

// The allocation containing [address, address + bytes), or null.
Allocation *allocation_containing(size_t address, size_t bytes) {
  auto it = g_allocations.upper_bound(address);
  if (it == g_allocations.begin()) return nullptr;
  --it;
  // An allocation is the bytes requested (O-17), not its 256-byte rounding.
  Allocation &a = it->second;
  if (address < a.base || address - a.base >= a.requested) return nullptr;
  if (bytes > a.requested - (address - a.base)) return nullptr;
  return &a;
}

// Is [address, address + bytes) inside one static symbol of a live module?
bool inside_static_symbol(size_t address, size_t bytes) {
  for (Module *m : g_modules) {
    if (address < m->static_start || address >= m->static_end) continue;
    for (int pass = 0; pass < 2; pass++) {
      auto begin = pass ? m->table->const_iterator_begin()
                        : m->table->global_iterator_begin();
      auto end = pass ? m->table->const_iterator_end()
                      : m->table->global_iterator_end();
      for (auto it = begin; it != end; ++it) {
        symbol *s = *it;
        if (!s->has_valid_address()) continue;
        size_t start = s->get_address(), size = s->get_size_in_bytes();
        if (address >= start && bytes <= size && address - start <= size - bytes)
          return true;
      }
    }
  }
  return false;
}

bool valid_range(size_t address, size_t bytes) {
  return allocation_containing(address, bytes) || inside_static_symbol(address, bytes);
}

// The context that owns a device address: the allocation's owner, else the
// slot's primary context.
Context *owner_of(size_t address) {
  if (Allocation *a = allocation_containing(address, 1)) return a->owner;
  int slot = slot_of(address);
  return slot >= 0 ? g_primary[slot] : nullptr;
}

// ------------------------------------------------------------ the pools

void pool_reset(int slot) {
  g_pools[slot].free_ranges.clear();
  g_pools[slot].free_ranges[slot_base(slot)] = kPoolBytes;
  g_pools[slot].used = 0;
}

// First fit; returns 0 when nothing fits.
size_t pool_take(int slot, size_t bytes) {
  Pool &pool = g_pools[slot];
  for (auto it = pool.free_ranges.begin(); it != pool.free_ranges.end(); ++it) {
    if (it->second < bytes) continue;
    size_t base = it->first, length = it->second;
    pool.free_ranges.erase(it);
    if (length > bytes) pool.free_ranges[base + bytes] = length - bytes;
    pool.used += bytes;
    return base;
  }
  return 0;
}

void pool_give(int slot, size_t base, size_t bytes) {
  Pool &pool = g_pools[slot];
  pool.used -= bytes;
  auto next = pool.free_ranges.lower_bound(base);
  if (next != pool.free_ranges.end() && base + bytes == next->first) {
    bytes += next->second;
    pool.free_ranges.erase(next);
  }
  auto after = pool.free_ranges.lower_bound(base);
  if (after != pool.free_ranges.begin()) {
    auto prev = std::prev(after);
    if (prev->first + prev->second == base) {
      prev->second += bytes;
      return;
    }
  }
  pool.free_ranges[base] = bytes;
}

void release_allocation(size_t base) {
  auto it = g_allocations.find(base);
  if (it == g_allocations.end()) return;
  Allocation a = it->second;
  g_allocations.erase(it);
  a.owner->allocations.erase(base);
  if (a.managed) device_zero(base, a.rounded);  // a later block at this address starts clean
  pool_give(a.managed ? kManagedPool : slot_of(base), base, a.rounded);
}

// Managed memory (O-33). A block is host memory, and the simulator's global
// memory holds a copy at the same address. Every launch and copy finishes in
// the call that makes it, so the copies agree if the driver brings the
// simulator's copy up to date before each operation that reads it, and the
// host's after each operation that may write it.
bool has_managed() {
  for (auto &entry : g_allocations)
    if (entry.second.managed) return true;
  return false;
}

// The managed blocks that [address, address + bytes) touches, or all of them.
template <typename Each>
void each_managed(size_t address, size_t bytes, bool all, Each each) {
  for (auto &entry : g_allocations) {
    Allocation &a = entry.second;
    if (!a.managed) continue;
    if (all || (address < a.base + a.requested && a.base < address + bytes)) each(a);
  }
}

void managed_to_device(size_t address, size_t bytes, bool all = false) {
  each_managed(address, bytes, all, [](Allocation &a) { device_write(a.base, (const void *)a.base, a.requested); });
}

void managed_to_host(size_t address, size_t bytes, bool all = false) {
  each_managed(address, bytes, all, [](Allocation &a) { device_read((void *)a.base, a.base, a.requested); });
}

// --------------------------------------------------------- contexts

void unload_module(Module *m) {
  for (auto &entry : m->entries) g_functions.erase(entry.second);
  m->owner->modules.erase(m);
  g_modules.erase(m);
  // O-14: the parser's tables and the static address range are not
  // reclaimed; function handles stay allocated so stale ones are recognised.
}

// Free everything a context owns (3.3: reset, release to zero, destroy).
void release_resources(Context *c) {
  std::set<size_t> bases = c->allocations;
  for (size_t base : bases) {
    release_allocation(base);
    g_reset_freed.insert(base);
  }
  std::set<Module *> modules = c->modules;
  for (Module *m : modules) unload_module(m);
  c->peers.clear();
}

void remove_from_stack(Context *c) {
  g_stack.erase(std::remove(g_stack.begin(), g_stack.end(), c), g_stack.end());
}

void reset_primary(Context *c) {
  release_resources(c);
  c->retain_count = 0;
  c->active = false;
  remove_from_stack(c);
}

// -------------------------------------------------- gpgpusim.config values

// Options no simulator accessor exposes are read from the same
// gpgpusim.config the simulator parsed (in the working directory). As in the
// simulator's option parser, a later occurrence replaces an earlier one.
void read_config_options() {
  std::ifstream file("gpgpusim.config");
  std::string line;
  while (std::getline(file, line)) {
    size_t hash = line.find('#');
    if (hash != std::string::npos) line.erase(hash);
    std::istringstream words(line);
    std::string name, value;
    if (words >> name >> value && name[0] == '-') g_config_options[name] = value;
  }
}

int config_int(const char *name, int fallback) {
  auto it = g_config_options.find(name);
  if (it == g_config_options.end()) return fallback;
  char *end = nullptr;
  long value = strtol(it->second.c_str(), &end, 10);
  return end != it->second.c_str() ? (int)value : fallback;
}

// The n-th (0-based) colon-separated field of an option, or fallback.
double config_field(const char *name, int field, double fallback) {
  auto it = g_config_options.find(name);
  if (it == g_config_options.end()) return fallback;
  std::stringstream parts(it->second);
  std::string part;
  for (int i = 0; std::getline(parts, part, ':'); i++)
    if (i == field) return atof(part.c_str());
  return fallback;
}

int cooperative_block_limit() {  // O-19
  int n = config_int("-gpgpu_occupancy_sm_number", 0);
  return n > 0 ? n : kDefaultCooperativeBlocks;
}

// ------------------------------------------------------- PTX handling

// The image must be PTX text: after whitespace and comments, a .version or
// .target directive (3.4).
bool looks_like_ptx(const char *text) {
  const char *p = text;
  while (*p) {
    if (isspace((unsigned char)*p)) {
      p++;
    } else if (p[0] == '/' && p[1] == '/') {
      while (*p && *p != '\n') p++;
    } else if (p[0] == '/' && p[1] == '*') {
      const char *close = strstr(p + 2, "*/");
      if (!close) return false;
      p = close + 2;
    } else {
      break;
    }
  }
  return !strncmp(p, ".version", 8) || !strncmp(p, ".target", 7);
}

std::vector<std::string> split_lines(const std::string &text) {
  std::vector<std::string> lines;
  size_t start = 0;
  while (start <= text.size()) {
    size_t end = text.find('\n', start);
    if (end == std::string::npos) {
      if (start < text.size()) lines.push_back(text.substr(start));
      break;
    }
    lines.push_back(text.substr(start, end - start));
    start = end + 1;
  }
  return lines;
}

// GPGPU-Sim's reconvergence analysis expects one ret per function; route
// every ret of a function with several to one final ret (12.4 item 3).
// Function bodies are the blocks opened by "{" and closed by "}" at the
// start of a line, as LLVM's NVPTX backend and Numba's PTX lay them out.
std::string single_exit(const std::string &ptx) {
  static const std::regex ret("^(\\s*)(@!?%p\\w+\\s+)?ret(\\.uni)?;");
  std::vector<std::string> lines = split_lines(ptx);
  std::string out;
  std::vector<std::string> body;
  bool inside = false;
  unsigned label = 0;
  for (const std::string &line : lines) {
    if (!inside) {
      if (!line.empty() && line[0] == '{') {
        inside = true;
        body.assign(1, line);
      } else {
        out += line + "\n";
      }
      continue;
    }
    if (line.empty() || line[0] != '}') {
      body.push_back(line);
      continue;
    }
    unsigned rets = 0;
    for (const std::string &b : body) rets += std::regex_search(b, ret);
    if (rets > 1) {
      std::string name = "$L__sim_single_exit_" + std::to_string(label++);
      for (std::string &b : body) {
        std::smatch m;
        if (std::regex_search(b, m, ret))
          b = m[1].str() + m[2].str() + "bra.uni " + name + ";" + m.suffix().str();
      }
      body.push_back(name + ":");
      body.push_back("\tret;");
    }
    for (const std::string &b : body) out += b + "\n";
    out += line + "\n";
    inside = false;
  }
  for (const std::string &b : body)
    if (inside) out += b + "\n";
  return out;
}

// GPGPU-Sim's parser takes only registers inside a vector operand: split a
// vector store with an immediate element into scalar stores (12.4 item 3).
std::string scalar_stores(const std::string &ptx) {
  static const std::regex store(
      "^(\\s*)(@!?%p\\w+\\s+)?(st(?:\\.\\w+)*?)\\.v([24])\\.([bsuf])(\\d+)"
      "\\s+\\[([^\\]]+)\\],\\s*\\{([^}]*)\\};$");
  std::vector<std::string> lines = split_lines(ptx);
  std::string out;
  for (const std::string &line : lines) {
    std::smatch m;
    if (line.find(".v") == std::string::npos || !std::regex_match(line, m, store)) {
      out += line + "\n";
      continue;
    }
    std::vector<std::string> values;
    std::stringstream list(m[8].str());
    std::string value;
    bool all_registers = true;
    while (std::getline(list, value, ',')) {
      size_t a = value.find_first_not_of(" \t"), b = value.find_last_not_of(" \t");
      value = a == std::string::npos ? "" : value.substr(a, b - a + 1);
      all_registers &= !value.empty() && value[0] == '%';
      values.push_back(value);
    }
    if (all_registers) {
      out += line + "\n";
      continue;
    }
    std::string address = m[7].str(), base = address;
    long offset = 0;
    size_t plus = address.find('+');
    if (plus != std::string::npos) {
      base = address.substr(0, plus);
      offset = strtol(address.c_str() + plus + 1, nullptr, 10);
    }
    long size = strtol(m[6].str().c_str(), nullptr, 10) / 8;
    for (size_t i = 0; i < values.size(); i++) {
      out += m[1].str() + m[2].str() + m[3].str() + "." + m[5].str() + m[6].str() +
             " \t[" + base + "+" + std::to_string(offset + (long)i * size) + "], " +
             values[i] + ";\n";
    }
  }
  return out;
}

// O-15: the register count of each .entry, from its .reg declarations
// ("%r<12>" declares 12), capped at 255.
std::map<std::string, unsigned> register_counts(const std::string &ptx) {
  static const std::regex entry("\\.entry\\s+([A-Za-z_$%][A-Za-z0-9_$]*)");
  static const std::regex reg("\\.reg\\s+(?:\\.\\w+\\s+)+([^;]*);");
  static const std::regex range("<\\s*(\\d+)\\s*>");
  std::map<std::string, unsigned> counts;
  std::string function;
  for (const std::string &line : split_lines(ptx)) {
    std::smatch m;
    if (std::regex_search(line, m, entry)) {
      function = m[1].str();
      counts[function] = 0;
      continue;
    }
    if (!line.empty() && line[0] == '}') {
      function.clear();
      continue;
    }
    if (function.empty() || !std::regex_search(line, m, reg)) continue;
    std::stringstream names(m[1].str());
    std::string name;
    unsigned n = 0;
    while (std::getline(names, name, ',')) {
      std::smatch r;
      n += std::regex_search(name, r, range) ? (unsigned)atoi(r[1].str().c_str()) : 1;
    }
    counts[function] = std::min(255u, counts[function] + n);
  }
  return counts;
}

// For timed launches: the registers each .entry needs, by liveness. The
// declared count (register_counts) is what the compiler named, often far
// more than are alive at once; the timing model would then fit fewer
// blocks on an SM than a real compiler's allocation allows. Here: split the
// entry into instructions, find the values that are alive after each one
// (from uses back to definitions, until nothing changes) and take the
// largest number alive at one time. A 64-bit register counts 2, predicates
// are not counted. An entry with a call keeps its declared count, because
// the callee's registers are not seen here. An estimate of this model GPU,
// not a real compiler's allocation.
namespace live {

struct Insn {
  std::vector<std::string> defs, uses;
  std::string target;  // of a branch
  bool guarded = false, ends = false, branch = false;
};

std::string trim(const std::string &text) {
  size_t a = text.find_first_not_of(" \t\r"), b = text.find_last_not_of(" \t\r");
  return a == std::string::npos ? std::string() : text.substr(a, b - a + 1);
}

std::string prefix(const std::string &reg) {  // "%rd12" -> "rd"
  size_t end = reg.size();
  while (end > 1 && isdigit((unsigned char)reg[end - 1])) end--;
  return reg.substr(1, end - 1);
}

bool starts(const std::string &text, const char *word) {
  return text.compare(0, strlen(word), word) == 0;
}

bool no_destination(const std::string &op) {
  static const char *ops[] = {"st", "bra", "ret", "exit", "bar", "barrier", "membar", "fence",
                              "red", "call", "trap", "brkpt", "prefetch", "nanosleep", nullptr};
  std::string base = op.substr(0, op.find('.'));
  for (int i = 0; ops[i]; i++)
    if (base == ops[i]) return true;
  return starts(op, "cp.async.wait");
}

// Register names in the text, in order: "%" then a letter or "_" then word characters.
std::vector<std::string> registers(const std::string &text) {
  std::vector<std::string> out;
  for (size_t i = 0; i < text.size(); i++) {
    if (text[i] != '%' || i + 1 >= text.size()) continue;
    if (!isalpha((unsigned char)text[i + 1]) && text[i + 1] != '_') continue;
    size_t j = i + 1;
    while (j < text.size() && (isalnum((unsigned char)text[j]) || text[j] == '_')) j++;
    out.push_back(text.substr(i, j - i));
    i = j - 1;
  }
  return out;
}

unsigned count_entry(const std::vector<std::string> &body, bool &calls) {
  std::map<std::string, int> width;  // register prefix -> 1, 2, or 0 for a predicate
  std::vector<Insn> insns;
  std::map<std::string, size_t> labels;
  calls = false;
  for (const std::string &raw : body) {
    std::string line = raw.substr(0, raw.find("//"));
    line = trim(line);
    if (line.empty()) continue;
    if (starts(line, ".reg")) {
      // ".reg .b64 %rd<12>;" possibly several on one line
      size_t at = 0;
      while ((at = line.find(".reg", at)) != std::string::npos) {
        size_t type = line.find('.', at + 4);
        size_t name = line.find('%', at);
        if (type == std::string::npos || name == std::string::npos) break;
        size_t type_end = line.find_first_of(" \t", type);
        std::string t = line.substr(type + 1, type_end - type - 1);
        size_t name_end = name + 1;
        while (name_end < line.size() && (isalnum((unsigned char)line[name_end]) || line[name_end] == '_'))
          name_end++;
        std::string n = line.substr(name, name_end - name);
        if (line.compare(name_end, 1, "<") == 0) n = "%" + prefix(n + "0");
        width[n.substr(1)] = t == "pred" ? 0 : (t.size() >= 2 && t.compare(t.size() - 2, 2, "64") == 0 ? 2 : 1);
        at = name_end;
      }
      continue;
    }
    if (line[0] == '.' || line[0] == '{' || line[0] == '}') continue;
    std::stringstream statements(line);
    std::string statement;
    while (std::getline(statements, statement, ';')) {
      std::string text = trim(statement);
      if (text.empty()) continue;
      size_t colon = text.find(':');
      if (colon != std::string::npos && text.find_first_of(" \t") > colon) {
        labels[text.substr(0, colon)] = insns.size();
        text = trim(text.substr(colon + 1));
        if (text.empty()) continue;
      }
      Insn insn;
      std::string guard;
      if (text[0] == '@') {
        size_t space = text.find_first_of(" \t");
        guard = text.substr(text[1] == '!' ? 2 : 1, space - (text[1] == '!' ? 2 : 1));
        text = trim(text.substr(space));
        insn.guarded = true;
      }
      size_t space = text.find_first_of(" \t");
      std::string op = text.substr(0, space);
      std::string rest = space == std::string::npos ? std::string() : text.substr(space);
      if (starts(op, "call")) calls = true;
      std::vector<std::string> regs;
      for (const std::string &r : registers(rest))
        if (width.count(prefix(r))) regs.push_back(r);
      if (!no_destination(op) && !regs.empty()) {
        std::string first = trim(rest);
        if (!first.empty() && first[0] == '{') {
          for (const std::string &r : registers(first.substr(0, first.find('}'))))
            if (width.count(prefix(r))) insn.defs.push_back(r);
        } else {
          insn.defs.push_back(regs[0]);
          size_t bar = first.find('|');
          size_t comma = first.find(',');
          if (bar != std::string::npos && bar < comma) {  // setp ... %p|%q
            std::vector<std::string> pair = registers(first.substr(bar));
            if (!pair.empty()) insn.defs.push_back(pair[0]);
          }
        }
      }
      std::set<std::string> uses(regs.begin(), regs.end());
      for (const std::string &d : insn.defs)
        if (std::count(regs.begin(), regs.end(), d) == 1) uses.erase(d);
      if (!guard.empty()) {
        uses.insert(guard);
        // A guarded definition may not happen: the old value lives on.
        uses.insert(insn.defs.begin(), insn.defs.end());
      }
      insn.uses.assign(uses.begin(), uses.end());
      insn.branch = starts(op, "bra");
      if (insn.branch) {
        std::string target = trim(rest);
        size_t start = target.find_last_of(" \t,");
        insn.target = start == std::string::npos ? target : target.substr(start + 1);
      }
      insn.ends = insn.branch || op == "ret" || op == "exit";
      insns.push_back(insn);
    }
  }
  const size_t n = insns.size();
  std::vector<std::vector<size_t>> next(n);
  for (size_t i = 0; i < n; i++) {
    // A label before the closing brace names no instruction: nothing is live there.
    if (insns[i].branch && labels.count(insns[i].target) && labels[insns[i].target] < n)
      next[i].push_back(labels[insns[i].target]);
    if ((!insns[i].ends || insns[i].guarded) && i + 1 < n &&
        std::find(next[i].begin(), next[i].end(), i + 1) == next[i].end())
      next[i].push_back(i + 1);
  }
  std::vector<std::set<std::string>> live_in(n);
  for (bool changed = true; changed;) {
    changed = false;
    for (size_t k = n; k-- > 0;) {
      std::set<std::string> in;
      for (size_t j : next[k]) in.insert(live_in[j].begin(), live_in[j].end());
      for (const std::string &d : insns[k].defs) in.erase(d);
      in.insert(insns[k].uses.begin(), insns[k].uses.end());
      if (in.size() != live_in[k].size()) {
        live_in[k].swap(in);
        changed = true;
      }
    }
  }
  unsigned most = 0;
  for (size_t i = 0; i < n; i++) {
    std::set<std::string> at(live_in[i]);
    for (size_t j : next[i]) at.insert(live_in[j].begin(), live_in[j].end());
    at.insert(insns[i].defs.begin(), insns[i].defs.end());  // written here, alive here
    unsigned w = 0;
    for (const std::string &r : at) w += width[prefix(r)];
    most = std::max(most, w);
  }
  return most;
}

}  // namespace live

std::map<std::string, unsigned> live_register_counts(const std::string &ptx) {
  static const std::regex entry("\\.entry\\s+([A-Za-z_$%][A-Za-z0-9_$]*)");
  std::map<std::string, unsigned> counts;
  std::string function;
  std::vector<std::string> body;
  bool in_body = false;
  for (const std::string &line : split_lines(ptx)) {
    std::smatch m;
    if (std::regex_search(line, m, entry)) {
      function = m[1].str();
      body.clear();
      in_body = false;
      continue;
    }
    if (function.empty()) continue;
    if (!in_body) {
      if (!line.empty() && line[0] == '{') in_body = true;
      continue;
    }
    if (!line.empty() && line[0] == '}') {
      bool calls = false;
      unsigned n = live::count_entry(body, calls);
      if (!calls) counts[function] = std::min(255u, n);
      function.clear();
      continue;
    }
    body.push_back(line);
  }
  return counts;
}

// Write each initialised global and const variable's literal values into
// global memory (4.3). Elements are the symbol's scalar type in size.
void initialise_statics(symbol_table *table) {
  for (int pass = 0; pass < 2; pass++) {
    auto begin = pass ? table->const_iterator_begin() : table->global_iterator_begin();
    auto end = pass ? table->const_iterator_end() : table->global_iterator_end();
    for (auto it = begin; it != end; ++it) {
      symbol *s = *it;
      if (!s->has_initializer() || !s->has_valid_address()) continue;
      size_t bits = 0;
      int basic = 0;
      s->type()->get_key().type_decode(bits, basic);
      size_t element = bits >= 8 ? bits / 8 : 1;
      bool is_f32 = basic == -1 && bits == 32;  // type_decode: -1 is floating
      size_t address = s->get_address(), limit = address + s->get_size_in_bytes();
      for (const operand_info &op : s->get_initializer()) {
        if (address + element > limit) break;
        if (op.is_literal()) {
          ptx_reg_t value = op.get_literal_value();
          unsigned long long raw = value.u64;
          if (is_f32 && (raw >> 32)) {
            // A decimal literal arrives as a double; store it as float.
            float f = (float)value.f64;
            memcpy(&raw, &f, sizeof f);
          }
          device_write(address, &raw, element);  // little-endian low bytes
        }
        address += element;
      }
    }
  }
}

// The module's .version and .target (4.2 step 6).
void read_header(const std::string &ptx, Module *m) {
  static const std::regex version("\\.version\\s+(\\d+)\\.(\\d+)");
  static const std::regex target(
      "\\.target\\s+sm_(\\d+)[a-z]?(?:\\s*,\\s*(\\w+))?(?:\\s*,\\s*(\\w+))?");
  std::smatch v, t;
  unsigned major = 0, minor = 0;
  if (std::regex_search(ptx, v, version)) {
    major = atoi(v[1].str().c_str());
    minor = atoi(v[2].str().c_str());
  }
  m->version = (float)atof((std::to_string(major) + "." + std::to_string(minor)).c_str());
  m->ptx_version = major * 10 + minor;
  m->sm_target = 0;
  if (std::regex_search(ptx, t, target)) {
    m->sm_target = atoi(t[1].str().c_str());
    for (int i = 0; i < 2; i++) {
      std::string ext = t[2 + i].str();
      // Only the extensions the simulator knows; it aborts on others.
      if (ext == "texmode_independent" || ext == "texmode_unified" ||
          ext == "map_f64_to_f32")
        m->target_ext[i] = ext;
    }
  }
}

// GPGPU-Sim reads a function's PTX version and target from the root of its
// symbol-table chain (symbol_table::get_ptx_version and get_sm_target ask
// the parent when there is one), which for every module is the shared base
// table, not the module's own table that the parser wrote them to. The
// layer therefore copies the module's values to the base table before the
// simulator reads them: before set_kernel_info and before each launch.
void select_header(const Module *m) {
  g_base_table->set_ptx_version(m->version, 0);
  std::string target = std::to_string(m->sm_target);
  g_base_table->set_sm_target(
      target.c_str(), m->target_ext[0].empty() ? NULL : m->target_ext[0].c_str(),
      m->target_ext[1].empty() ? NULL : m->target_ext[1].c_str());
}

// ------------------------------------------------------------ loading

int write_log(void *buffer, void **size_slot, const char *text) {
  if (!buffer || !size_slot) return 0;
  size_t capacity = (size_t)(uintptr_t)*size_slot;
  if (!capacity) return 0;
  size_t n = std::min(strlen(text), capacity - 1);
  memcpy(buffer, text, n);
  ((char *)buffer)[n] = 0;
  *size_slot = (void *)(uintptr_t)n;
  return 0;
}

int load_module(sim_module *out, const void *image, unsigned num_options,
                int *options, void **values) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!out || !image) return SIM_INVALID_VALUE;
  if (num_options && (!options || !values)) return SIM_INVALID_VALUE;
  Context *ctx = usable_current();
  if (!ctx) return SIM_INVALID_CONTEXT;

  // Log buffers and their size slots (3.4).
  void *info_log = nullptr, *error_log = nullptr;
  void **info_size = nullptr, **error_size = nullptr;
  for (unsigned i = 0; i < num_options; i++) {
    switch (options[i]) {
      case JIT_INFO_LOG_BUFFER: info_log = values[i]; break;
      case JIT_INFO_LOG_BUFFER_SIZE_BYTES: info_size = &values[i]; break;
      case JIT_ERROR_LOG_BUFFER: error_log = values[i]; break;
      case JIT_ERROR_LOG_BUFFER_SIZE_BYTES: error_size = &values[i]; break;
      default: break;  // other options are ignored
    }
  }
  const char *text = (const char *)image;
  if (!looks_like_ptx(text)) {
    write_log(info_log, info_size, "");
    write_log(error_log, error_size, "The module image is not PTX text.");
    return SIM_INVALID_IMAGE;
  }

  std::string ptx = scalar_stores(single_exit(text));
  unsigned number = ++g_module_counter;
  char path[64];
#ifdef __EMSCRIPTEN__
  snprintf(path, sizeof path, "/tmp/gpgpusim-module-%u.ptx", number);
#else  // Linux: two programs may run at the same time.
  snprintf(path, sizeof path, "/tmp/gpgpusim-module-%ld-%u.ptx", (long)getpid(), number);
#endif
  FILE *file = fopen(path, "w");
  if (!file) {
    write_log(error_log, error_size, "Unable to write the module's PTX to /tmp.");
    return SIM_UNKNOWN;
  }
  fwrite(ptx.data(), 1, ptx.size(), file);
  fclose(file);

  // A fresh table per module, under the shared base table (4.2 step 2).
  char name[32];
  snprintf(name, sizeof name, "module_%u", number);
  symbol_table *table = new symbol_table(name, 0, g_base_table, g_ctx);
  g_ctx->g_global_allfiles_symbol_table = table;
  g_ctx->ptx_parser->g_global_symbol_table = table;
  g_ctx->ptx_parser->g_current_symbol_table = table;
  std::vector<std::pair<std::string, function_info *>> declared;
  g_declaring = &declared;
  g_ctx->gpgpu_ptx_sim_load_ptx_from_filename(path);  // aborts on syntax errors (O-13)
  g_declaring = nullptr;
  remove(path);

  Module *m = new Module();
  m->owner = ctx;
  m->table = table;
  m->static_start = g_base_table->get_global_next();
  size_t end = table->get_global_next();
  for (auto &d : declared)
    if (d.second->get_symtab()) end = std::max<size_t>(end, d.second->get_symtab()->get_global_next());
  m->static_end = std::max(end, m->static_start);
  // Advance the shared cursor past this module (4.2 step 4).
  size_t next = round_up(m->static_end, kGranule);
  // Static data and managed blocks share the simulator's low addresses: a
  // module whose data would reach a managed block is refused (O-33).
  if (g_arena && next > g_arena) {
      delete m;
      write_log(error_log, error_size, "The module's static data would overlap managed memory.");
      return SIM_OUT_OF_MEMORY;
  }
  g_base_table->alloc_global(next - g_base_table->get_global_next());
  read_header(ptx, m);
  select_header(m);

  initialise_statics(table);

  // Kernel resources (4.2 step 6).
  std::map<std::string, unsigned> regs = register_counts(ptx);
  std::map<std::string, unsigned> live_regs = live_register_counts(ptx);
  int cmem = 0;
  for (auto it = table->const_iterator_begin(); it != table->const_iterator_end(); ++it)
    cmem += (*it)->get_size_in_bytes();
  for (auto &d : declared) {
    function_info *info = d.second;
    if (!info->is_entry_point() || m->entries.count(d.first)) continue;
    gpgpu_ptx_sim_info k;
    memset(&k, 0, sizeof k);
    k.regs = regs.count(d.first) ? regs[d.first] : 0;
    unsigned shared = table->get_shared_next();
    if (info->get_symtab()) shared = std::max<unsigned>(shared, info->get_symtab()->get_shared_next());
    k.smem = shared;
    k.lmem = info->local_mem_framesize();
    k.cmem = cmem;
    k.maxthreads = info->get_maxnt_id();
    info->set_kernel_info(k);  // also records the PTX version and target
    Function *f = new Function();
    f->module = m;
    f->info = info;
    f->kinfo = *info->get_kernel_info();
    f->max_threads = info->get_maxnt_id() ? info->get_maxnt_id() : kMaxBlockThreads;
    f->live_regs = live_regs.count(d.first) ? std::min(live_regs[d.first], (unsigned)k.regs) : (unsigned)k.regs;
    m->entries[d.first] = f;
    g_functions.insert(f);
  }
  ctx->modules.insert(m);
  g_modules.insert(m);
  write_log(info_log, info_size, "");
  write_log(error_log, error_size, "");
  *out = (sim_module)m;
  return SIM_SUCCESS;
}

// ------------------------------------------------------------ launches

unsigned occupancy(const Function *f, unsigned block_threads, size_t dynamic_smem,
                   bool live = false) {
  gpgpu_ptx_sim_info k = f->kinfo;
  if (live) k.regs = f->live_regs;
  k.smem += dynamic_smem;
  if ((size_t)k.smem > (size_t)g_gpu->shared_mem_per_block()) return 0;
  return max_cta(&k, block_threads, g_gpu->wrp_size(), g_gpu->threads_per_core(),
                 g_gpu->shared_mem_size(), g_gpu->num_registers_per_core(),
                 g_gpu->max_cta_per_core());
}

// ------------------------------------------------------------- timing
// A launch in GPGPU-Sim's timing model: the kernel goes to the model GPU and
// the driver calls cycle() until it is done, or until the limit of cycles.
// The model is the one in gpgpusim.config. Its cycles are cycles of this
// model GPU, not times of a real GPU. Patch 0023 records which block ran on
// which SM, what each warp did in each cycle, and the caches.
bool g_timing = false;
unsigned long long g_timing_limit = 0;
bool g_timing_broken = false;  // a launch was stopped at the limit
std::string g_timing_report;   // JSON records since the last take

int timed_launch(kernel_info_t *kernel, unsigned registers, unsigned blocks_per_sm) {
  if (g_timing_broken) { delete kernel; return SIM_LAUNCH_FAILED; }
  // The functional launch finds the reconvergence points (and so decodes the
  // instructions) itself; the timing model expects them done.
  function_info *entry = kernel->entry();
  if (!entry->is_pdom_set()) {
    entry->do_pdom();
    entry->set_pdom();
  }
  g_gpu->init();
  g_timing_record.begin(g_gpu->get_config().num_shader());
  g_timing_record.on = true;
  g_gpu->record_caches();
  g_gpu->launch(kernel);
  bool stopped = false;
  while (g_gpu->active()) {
    if (g_timing_limit && g_gpu->gpu_sim_cycle >= g_timing_limit) { stopped = true; break; }
    g_gpu->cycle();
  }
  const bool finished = kernel->done();
  const unsigned long long cycles = g_gpu->gpu_sim_cycle, insn = g_gpu->gpu_sim_insn;
  g_gpu->record_caches();
  g_timing_record.on = false;
  while (g_gpu->finished_kernel()) {
  }
  g_gpu->update_stats();
  // A kernel's name can be long (Numba's are often 200 characters and more).
  std::string record = "{\"kernel\":\"" + kernel->name() + "\"";
  char numbers[256];
  snprintf(numbers, sizeof numbers,
           ",\"cycles\":%llu,\"threadInstructions\":%llu,\"finished\":%s,\"stopped\":%s,"
           "\"registers\":%u,\"blocksPerSM\":%u,\"sms\":%u,",
           cycles, insn, finished ? "true" : "false", stopped ? "true" : "false", registers,
           blocks_per_sm, g_gpu->get_config().num_shader());
  record += numbers;
  if (!g_timing_report.empty()) g_timing_report += ",";
  g_timing_report += record;
  g_timing_report += g_timing_record.json();
  g_timing_report += "}";
  if (!finished) {
    // The model still holds the kernel's blocks: keep the kernel, refuse
    // every later timed launch.
    g_timing_broken = true;
    return stopped ? SIM_LAUNCH_FAILED : SIM_UNKNOWN;
  }
  const bool split_warp = kernel->m_split_warp;
  delete kernel;
  return split_warp ? SIM_NOT_SUPPORTED : SIM_SUCCESS;
}

int launch_now(sim_function function, unsigned gx, unsigned gy, unsigned gz,
               unsigned bx, unsigned by, unsigned bz, unsigned shared_bytes,
               sim_stream stream, void **params, void **extra, bool cooperative) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  // 1. Handles.
  Function *f = (Function *)function;
  if (!f || !g_functions.count(f)) return SIM_INVALID_HANDLE;
  Context *ctx = usable_current();
  if (!ctx || f->module->owner != ctx) return SIM_INVALID_CONTEXT;
  if (!valid_stream(stream)) return SIM_INVALID_HANDLE;
  // The model still holds a stopped timed launch (4.7): no launch can run.
  if (g_timing_broken) return SIM_LAUNCH_FAILED;
  // 2. Dimensions.
  if (!gx || !gy || !gz || !bx || !by || !bz) return SIM_INVALID_VALUE;
  if (bx > 1024 || by > 1024 || bz > 64) return SIM_INVALID_VALUE;
  if ((unsigned long long)bx * by * bz > kMaxBlockThreads) return SIM_INVALID_VALUE;
  if (gx > 2147483647u || gy > 65535 || gz > 65535) return SIM_INVALID_VALUE;
  if (cooperative && (unsigned long long)gx * gy * gz > (unsigned)cooperative_block_limit())
    return SIM_COOPERATIVE_LAUNCH_TOO_LARGE;
  // 3. Shared memory.
  if ((unsigned long long)f->kinfo.smem + shared_bytes > (unsigned)g_gpu->shared_mem_per_block())
    return SIM_LAUNCH_OUT_OF_RESOURCES;
  // 4. Parameters, at the offsets function_info::finalize computes.
  unsigned count = f->info->num_args();
  if (count && !params) return SIM_INVALID_VALUE;
  if (extra && extra[0]) return SIM_NOT_SUPPORTED;
  std::vector<std::vector<unsigned char>> storage(count);
  gpgpu_ptx_sim_arg_list_t args;
  size_t cursor = 0;
  for (unsigned i = 0; i < count; i++) {
    const symbol *arg = f->info->get_arg(i);
    size_t size = arg->get_size_in_bytes();
    int align = arg->type()->get_key().get_alignment_spec();
    size_t alignment = align > 0 ? (size_t)align : (size ? size : 1);
    size_t offset = round_up(cursor, alignment);
    if (!params[i] && size) return SIM_INVALID_VALUE;
    storage[i].assign(round_up(size ? size : 1, 4), 0);  // finalize reads words
    if (size) memcpy(storage[i].data(), params[i], size);
    // init_grid numbers the list from its end: push so the first parameter
    // ends up last.
    args.push_front(gpgpu_ptx_sim_arg(storage[i].data(), size, offset));
    cursor = offset + size;
  }
  // 5. Launch (4.5).
  select_header(f->module);
  kernel_info_t *kernel = g_ctx->func_sim->gpgpu_opencl_ptx_sim_init_grid(
      f->info, args, dim3(gx, gy, gz), dim3(bx, by, bz), g_gpu);
  kernel->m_dynamic_smem = shared_bytes;  // %dynamic_smem_size
  kernel->m_cooperative = cooperative;    // every block resident (O-20)
  // Mark the run as functional simulation, as the simulator's own launch
  // path does (gpgpu_sim::functional_launch): instructions such as shfl and
  // the mma family read the warp from the instruction differently in that
  // mode, and assert otherwise.
  if (g_timing && !cooperative) {
    // The timing model stops the whole simulator when no block fits on an
    // SM (with the registers the driver counts): refuse the launch instead.
    const unsigned blocks_per_sm = occupancy(f, bx * by * bz, shared_bytes, true);
    if (!blocks_per_sm) {
      delete kernel;
      return SIM_LAUNCH_OUT_OF_RESOURCES;
    }
    // The timing model reads the kernel's registers from the entry: the
    // live count while the launch runs, the declared count again after.
    // The model reads its shared memory from there too: add the launch's
    // dynamic shared memory, as the fit above does.
    gpgpu_ptx_sim_info k = f->kinfo;
    k.regs = f->live_regs;
    k.smem = f->kinfo.smem + shared_bytes;
    f->info->set_kernel_info(k);
    const int result = timed_launch(kernel, f->live_regs, blocks_per_sm);
    f->info->set_kernel_info(f->kinfo);
    return result;
  }
  g_gpu->functional_launch(kernel);
  g_ctx->func_sim->gpgpu_opencl_ptx_sim_main_func(kernel);
  g_gpu->finish_functional_sim(kernel);
  // Patch 0021: threads of a warp should have waited for each other.
  const bool split_warp = kernel->m_split_warp;
  delete kernel;
  return split_warp ? SIM_NOT_SUPPORTED : SIM_SUCCESS;  // O-18
}

// A kernel may use any managed block: the simulator's copies are brought up to
// date before it, and the host's after it (O-33).
int launch(sim_function function, unsigned gx, unsigned gy, unsigned gz,
           unsigned bx, unsigned by, unsigned bz, unsigned shared_bytes,
           sim_stream stream, void **params, void **extra, bool cooperative) {
  if (!g_initialized || !has_managed())
    return launch_now(function, gx, gy, gz, bx, by, bz, shared_bytes, stream, params, extra, cooperative);
  managed_to_device(0, 0, true);
  int result = launch_now(function, gx, gy, gz, bx, by, bz, shared_bytes, stream, params, extra, cooperative);
  managed_to_host(0, 0, true);
  return result;
}

// --------------------------------------------------------------- copies

int check_copy_context() {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  return usable_current() ? SIM_SUCCESS : SIM_INVALID_CONTEXT;
}

int copy_to_device(size_t target, const void *source, size_t bytes) {
  if (int r = check_copy_context()) return r;
  if (!bytes) return SIM_SUCCESS;
  if (!source || !valid_range(target, bytes)) return SIM_INVALID_VALUE;
  managed_to_device(target, bytes);
  device_write(target, source, bytes);
  managed_to_host(target, bytes);
  return SIM_SUCCESS;
}

int copy_to_host(void *target, size_t source, size_t bytes) {
  if (int r = check_copy_context()) return r;
  if (!bytes) return SIM_SUCCESS;
  if (!target || !valid_range(source, bytes)) return SIM_INVALID_VALUE;
  managed_to_device(source, bytes);
  device_read(target, source, bytes);
  return SIM_SUCCESS;
}

int copy_on_device(size_t target, size_t source, size_t bytes) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!bytes) return SIM_SUCCESS;
  if (!valid_range(target, bytes) || !valid_range(source, bytes)) return SIM_INVALID_VALUE;
  int to = slot_of(target), from = slot_of(source);
  if (to >= 0 && from >= 0 && to != from) {
    // A peer copy: the destination's context must have enabled access to
    // the source's (3.9).
    Context *dst = owner_of(target), *src = owner_of(source);
    if (!dst || !src || !dst->peers.count(src)) return SIM_PEER_ACCESS_NOT_ENABLED;
  }
  managed_to_device(source, bytes);
  managed_to_device(target, bytes);
  device_copy(target, source, bytes);
  managed_to_host(target, bytes);
  return SIM_SUCCESS;
}

int fill(size_t target, unsigned char value, size_t bytes) {
  if (int r = check_copy_context()) return r;
  if (!bytes) return SIM_SUCCESS;
  if (!valid_range(target, bytes)) return SIM_INVALID_VALUE;
  managed_to_device(target, bytes);
  device_fill(target, value, bytes);
  managed_to_host(target, bytes);
  return SIM_SUCCESS;
}

int device_of(int ordinal, Context **primary) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_ordinal(ordinal)) return SIM_INVALID_DEVICE;
  *primary = g_primary[g_vis.slot[ordinal]];
  return SIM_SUCCESS;
}

}  // namespace

// Called by GPGPU-Sim's parser for every function it declares (1.4).
void register_ptx_function(const char *name, function_info *impl) {
  if (g_declaring) g_declaring->emplace_back(name, impl);
}

extern "C" {

// Trial 2: mode 1 runs the launches that follow in the timing model, at most
// limit cycles each (0: no limit); mode 0 goes back to functional runs.
int gpgpusim_timing_mode(int mode, unsigned int limit) {
  if (mode != 0 && mode != 1) return SIM_INVALID_VALUE;
  g_timing = mode == 1;
  g_timing_limit = limit;
  // Each switch to mode 1 starts with empty caches: the cycles of a run do
  // not depend on what runs before it read (spec 4.7).
  if (g_timing && g_gpu && !g_timing_broken) g_gpu->invalidate_caches();
  return SIM_SUCCESS;
}

const char *gpgpusim_timing_take(void) {
  static std::string out;
  out = "[" + g_timing_report + "]";
  g_timing_report.clear();
  return out.c_str();
}

// ------------------------------------------------------ initialisation

int gpu_init(unsigned int flags) {
  if (flags) return SIM_INVALID_VALUE;
  if (g_initialized) return SIM_SUCCESS;
  g_ctx = GPGPU_Context();
  g_gpu = g_ctx->gpgpu_ptx_sim_init_perf();  // reads gpgpusim.config (4.1)
  g_ctx->func_sim->set_param_gpgpu_num_shaders(g_gpu->get_config().num_shader());
  read_config_options();
  g_base_table = new symbol_table("driver_base", 0, NULL, g_ctx);
  for (int slot = 0; slot < kSlots; slot++) {
    Context *c = new Context();
    c->slot = slot;
    c->primary = true;
    g_primary[slot] = c;
    g_contexts.insert(c);
    pool_reset(slot);
  }
  g_initialized = true;
  return SIM_SUCCESS;
}

int gpu_driver_get_version(int *version) {
  if (!version) return SIM_INVALID_VALUE;
  *version = kDriverVersion;
  return SIM_SUCCESS;
}

// -------------------------------------------------------------- devices

int gpu_device_get_count(int *count) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!count) return SIM_INVALID_VALUE;
  *count = g_vis.count;
  return SIM_SUCCESS;
}

int gpu_device_get(int *device, int ordinal) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!device) return SIM_INVALID_VALUE;
  if (!valid_ordinal(ordinal)) return SIM_INVALID_DEVICE;
  *device = ordinal;
  return SIM_SUCCESS;
}

int gpu_device_get_name(char *name, int length, int device) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_ordinal(device)) return SIM_INVALID_DEVICE;
  if (!name || length <= 0) return SIM_INVALID_VALUE;
  size_t n = std::min(strlen(kDeviceName), (size_t)length - 1);
  memcpy(name, kDeviceName, n);
  name[n] = 0;
  return SIM_SUCCESS;
}

int gpu_device_get_attribute(int *value, int attribute, int device) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_ordinal(device)) return SIM_INVALID_DEVICE;
  if (!value) return SIM_INVALID_VALUE;
  if (attribute < 1 || attribute > 97 || attribute == 44 ||
      (attribute >= 92 && attribute <= 94))
    return SIM_INVALID_VALUE;
  int slot = g_vis.slot[device];
  const memory_config *memory = g_gpu->getMemoryConfig();
  int v = 0;
  switch (attribute) {
    case ATTR_MAX_THREADS_PER_BLOCK: v = kMaxBlockThreads; break;
    case ATTR_MAX_BLOCK_DIM_X: v = 1024; break;
    case ATTR_MAX_BLOCK_DIM_Y: v = 1024; break;
    case ATTR_MAX_BLOCK_DIM_Z: v = 64; break;
    case ATTR_MAX_GRID_DIM_X: v = 2147483647; break;
    case ATTR_MAX_GRID_DIM_Y: v = 65535; break;
    case ATTR_MAX_GRID_DIM_Z: v = 65535; break;
    case ATTR_MAX_SHARED_MEMORY_PER_BLOCK: v = g_gpu->shared_mem_per_block(); break;
    case ATTR_TOTAL_CONSTANT_MEMORY: v = 65536; break;
    case ATTR_WARP_SIZE: v = g_gpu->wrp_size(); break;
    case ATTR_MAX_REGISTERS_PER_BLOCK: v = g_gpu->num_registers_per_block(); break;
    case ATTR_CLOCK_RATE: v = g_gpu->shader_clock(); break;
    case ATTR_MULTIPROCESSOR_COUNT: v = g_gpu->get_config().num_shader(); break;
    case ATTR_PCI_BUS_ID: v = slot + 1; break;  // O-8
    case ATTR_MEMORY_CLOCK_RATE:
      v = (int)(config_field("-gpgpu_clock_domains", 3, 0) * 1000);
      break;
    case ATTR_GLOBAL_MEMORY_BUS_WIDTH:  // O-9: from the config
      v = memory->m_n_mem * memory->busW * 8;
      break;
    case ATTR_L2_CACHE_SIZE:  // O-9: channels x sub-partitions x bank size
      v = memory->m_n_mem * memory->m_n_sub_partition_per_memory_channel *
          memory->m_L2_config.get_num_lines() * memory->m_L2_config.get_line_sz();
      break;
    case ATTR_MAX_THREADS_PER_MULTI_PROCESSOR: v = g_gpu->threads_per_core(); break;
    case ATTR_UNIFIED_ADDRESSING: v = 1; break;
    case ATTR_MANAGED_MEMORY: v = kManaged; break;  // O-33
    case ATTR_COMPUTE_CAPABILITY_MAJOR: v = g_gpu->compute_capability_major(); break;
    case ATTR_COMPUTE_CAPABILITY_MINOR: v = g_gpu->compute_capability_minor(); break;
    case ATTR_GLOBAL_L1_CACHE_SUPPORTED: v = 1; break;
    case ATTR_LOCAL_L1_CACHE_SUPPORTED: v = 1; break;
    case ATTR_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: v = g_gpu->shared_mem_size(); break;
    case ATTR_MAX_REGISTERS_PER_MULTIPROCESSOR: v = g_gpu->num_registers_per_core(); break;
    case ATTR_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO: v = 2; break;  // O-9
    case ATTR_COOPERATIVE_LAUNCH: v = 1; break;
    case ATTR_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: v = g_gpu->shared_mem_per_block(); break;  // O-9
    default: v = 0; break;  // known but not modelled
  }
  *value = v;
  return SIM_SUCCESS;
}

int gpu_device_compute_capability(int *major, int *minor, int device) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_ordinal(device)) return SIM_INVALID_DEVICE;
  if (!major || !minor) return SIM_INVALID_VALUE;
  *major = g_gpu->compute_capability_major();
  *minor = g_gpu->compute_capability_minor();
  return SIM_SUCCESS;
}

int gpu_device_get_uuid(unsigned char *uuid, int device) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_ordinal(device)) return SIM_INVALID_DEVICE;
  if (!uuid) return SIM_INVALID_VALUE;
  memcpy(uuid, g_uuid[g_vis.slot[device]], 16);
  return SIM_SUCCESS;
}

int gpu_device_can_access_peer(int *result, int device, int peer) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_ordinal(device) || !valid_ordinal(peer)) return SIM_INVALID_DEVICE;
  if (!result) return SIM_INVALID_VALUE;
  *result = can_access(device, peer) ? 1 : 0;
  return SIM_SUCCESS;
}

// ------------------------------------------------------ primary contexts

int gpu_device_primary_ctx_get_state(int device, unsigned int *flags, int *active) {
  Context *c;
  if (int r = device_of(device, &c)) return r;
  if (!flags || !active) return SIM_INVALID_VALUE;
  *flags = c->flags;
  *active = c->active ? 1 : 0;
  return SIM_SUCCESS;
}

int gpu_device_primary_ctx_release(int device) {
  Context *c;
  if (int r = device_of(device, &c)) return r;
  if (!c->retain_count) return SIM_INVALID_CONTEXT;
  if (--c->retain_count == 0) reset_primary(c);  // O-11
  return SIM_SUCCESS;
}

int gpu_device_primary_ctx_reset(int device) {
  Context *c;
  if (int r = device_of(device, &c)) return r;
  reset_primary(c);
  return SIM_SUCCESS;
}

int gpu_device_primary_ctx_retain(sim_context *context, int device) {
  Context *c;
  if (int r = device_of(device, &c)) return r;
  if (!context) return SIM_INVALID_VALUE;
  c->retain_count++;
  c->active = true;
  *context = (sim_context)c;
  return SIM_SUCCESS;
}

int gpu_device_primary_ctx_set_flags(int device, unsigned int flags) {
  Context *c;
  if (int r = device_of(device, &c)) return r;
  if (flags & ~kContextFlagsMask) return SIM_INVALID_VALUE;
  if (c->active) return SIM_PRIMARY_CONTEXT_ACTIVE;
  c->flags = flags;
  return SIM_SUCCESS;
}

// --------------------------------------------------------- context stack

int gpu_ctx_create(sim_context *context, unsigned int flags, int device) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_ordinal(device)) return SIM_INVALID_DEVICE;
  if (!context || (flags & ~kContextFlagsMask)) return SIM_INVALID_VALUE;
  Context *c = new Context();
  c->slot = g_vis.slot[device];
  c->primary = false;
  c->flags = flags;
  c->active = true;
  g_contexts.insert(c);
  g_stack.push_back(c);
  *context = (sim_context)c;
  return SIM_SUCCESS;
}

int gpu_ctx_get_device(int *device) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!device) return SIM_INVALID_VALUE;
  Context *c = current();
  if (!c) return SIM_INVALID_CONTEXT;
  int ordinal = ordinal_of(c->slot);
  if (ordinal < 0) return SIM_INVALID_CONTEXT;  // O-12
  *device = ordinal;
  return SIM_SUCCESS;
}

int gpu_ctx_get_current(sim_context *context) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!context) return SIM_INVALID_VALUE;
  *context = (sim_context)current();
  return SIM_SUCCESS;
}

int gpu_ctx_set_current(sim_context context) {  // O-31
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Context *c = (Context *)context;
  if (!c) {
    if (!g_stack.empty()) g_stack.pop_back();
    return SIM_SUCCESS;
  }
  if (g_destroyed.count(c)) return SIM_CONTEXT_IS_DESTROYED;
  if (!g_contexts.count(c)) return SIM_INVALID_CONTEXT;
  if (g_stack.empty())
    g_stack.push_back(c);
  else
    g_stack.back() = c;
  return SIM_SUCCESS;
}

int gpu_ctx_push_current(sim_context context) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Context *c = (Context *)context;
  if (c && g_destroyed.count(c)) return SIM_CONTEXT_IS_DESTROYED;
  if (!c || !g_contexts.count(c)) return SIM_INVALID_CONTEXT;
  g_stack.push_back(c);
  return SIM_SUCCESS;
}

int gpu_ctx_pop_current(sim_context *context) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (g_stack.empty()) return SIM_INVALID_CONTEXT;
  Context *c = g_stack.back();
  g_stack.pop_back();
  if (context) *context = (sim_context)c;
  return SIM_SUCCESS;
}

int gpu_ctx_destroy(sim_context context) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Context *c = (Context *)context;
  if (!c || !g_contexts.count(c) || c->primary) return SIM_INVALID_CONTEXT;
  release_resources(c);
  for (Context *other : g_contexts) other->peers.erase(c);
  remove_from_stack(c);
  g_contexts.erase(c);
  g_destroyed.insert(c);  // kept so a later push reports CONTEXT_IS_DESTROYED
  return SIM_SUCCESS;
}

int gpu_ctx_synchronize(void) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  return usable_current() ? SIM_SUCCESS : SIM_INVALID_CONTEXT;
}

int gpu_ctx_enable_peer_access(sim_context peer, unsigned int flags) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (flags) return SIM_INVALID_VALUE;
  Context *c = usable_current();
  if (!c) return SIM_INVALID_CONTEXT;
  Context *p = (Context *)peer;
  if (!p || !g_contexts.count(p)) return SIM_INVALID_CONTEXT;
  if (p->slot == c->slot) return SIM_INVALID_DEVICE;
  if (!can_access(ordinal_of(c->slot), ordinal_of(p->slot)))
    return SIM_PEER_ACCESS_UNSUPPORTED;
  if (c->peers.count(p)) return SIM_PEER_ACCESS_ALREADY_ENABLED;
  c->peers.insert(p);
  return SIM_SUCCESS;
}

// ------------------------------------------------- modules and functions

int gpu_module_load_data(sim_module *module, const void *image) {
  return load_module(module, image, 0, NULL, NULL);
}

int gpu_module_load_data_ex(sim_module *module, const void *image,
                       unsigned int num_options, int *options, void **values) {
  return load_module(module, image, num_options, options, values);
}

int gpu_module_unload(sim_module module) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Module *m = (Module *)module;
  if (!m || !g_modules.count(m)) return SIM_INVALID_HANDLE;
  unload_module(m);
  return SIM_SUCCESS;
}

int gpu_module_get_function(sim_function *function, sim_module module,
                        const char *name) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Module *m = (Module *)module;
  if (!m || !g_modules.count(m)) return SIM_INVALID_HANDLE;
  if (!function || !name) return SIM_INVALID_VALUE;
  auto it = m->entries.find(name);
  if (it == m->entries.end()) return SIM_NOT_FOUND;
  *function = (sim_function)it->second;
  return SIM_SUCCESS;
}

int gpu_module_get_global(sim_devptr *address, size_t *bytes, sim_module module,
                      const char *name) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Module *m = (Module *)module;
  if (!m || !g_modules.count(m)) return SIM_INVALID_HANDLE;
  if (!name) return SIM_INVALID_VALUE;
  symbol *s = m->table->lookup(name);
  if (!s || s->is_reg() || s->is_func_addr() || s->is_label() ||
      !s->has_valid_address() || !(s->is_global() || s->is_const()))
    return SIM_NOT_FOUND;
  if (address) *address = (sim_devptr)s->get_address();
  if (bytes) *bytes = s->get_size_in_bytes();
  return SIM_SUCCESS;
}

int gpu_func_set_cache_config(sim_function function, unsigned int config) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!function || !g_functions.count((Function *)function)) return SIM_INVALID_HANDLE;
  return config <= 3 ? SIM_SUCCESS : SIM_INVALID_VALUE;
}

int gpu_func_get_attribute(int *value, int attribute, sim_function function) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Function *f = (Function *)function;
  if (!f || !g_functions.count(f)) return SIM_INVALID_HANDLE;
  if (!value) return SIM_INVALID_VALUE;
  switch (attribute) {
    case FATTR_MAX_THREADS_PER_BLOCK: *value = f->max_threads; break;
    case FATTR_SHARED_SIZE_BYTES: *value = f->kinfo.smem; break;
    case FATTR_CONST_SIZE_BYTES: *value = f->kinfo.cmem; break;
    case FATTR_LOCAL_SIZE_BYTES: *value = f->kinfo.lmem; break;
    case FATTR_NUM_REGS: *value = f->kinfo.regs; break;
    case FATTR_PTX_VERSION: *value = f->module->ptx_version; break;
    case FATTR_BINARY_VERSION: *value = f->module->sm_target; break;
    default: *value = 0; break;
  }
  return SIM_SUCCESS;
}

// ------------------------------------------------------------- memory

int gpu_mem_alloc(sim_devptr *address, size_t bytes) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Context *ctx = usable_current();
  if (!ctx) return SIM_INVALID_CONTEXT;
  if (!address || !bytes) return SIM_INVALID_VALUE;
  if (bytes > kPoolBytes) return SIM_OUT_OF_MEMORY;
  size_t rounded = round_up(bytes, kGranule);
  size_t base = pool_take(ctx->slot, rounded);
  if (!base) return SIM_OUT_OF_MEMORY;
  device_zero(base, rounded);  // O-24
  g_allocations[base] = Allocation{base, rounded, bytes, ctx};
  ctx->allocations.insert(base);
  g_reset_freed.erase(base);
  *address = (sim_devptr)base;
  return SIM_SUCCESS;
}

int gpu_mem_alloc_managed(sim_devptr *address, size_t bytes, unsigned int flags) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!kManaged) return SIM_NOT_SUPPORTED;
  Context *ctx = usable_current();
  if (!ctx) return SIM_INVALID_CONTEXT;
  if (!address || !bytes) return SIM_INVALID_VALUE;
  if (flags != kMemAttachGlobal && flags != kMemAttachHost) return SIM_INVALID_VALUE;
  if (bytes > kPoolBytes) return SIM_OUT_OF_MEMORY;
  if (!g_arena) {
    // The simulator must see the arena as global memory, above every module's
    // static data (O-33). Taken early, while the heap is small, it stays below
    // the limit however much memory the program uses later.
    void *p = aligned_alloc(kChunk, kPoolBytes);
    if (!p) return SIM_OUT_OF_MEMORY;
    size_t start = (size_t)p;
    if (start < round_up(g_base_table->get_global_next(), kGranule) || start > kStaticAllocLimit - kPoolBytes) {
      free(p);
      return SIM_OUT_OF_MEMORY;
    }
    g_arena = start;
    g_pools[kManagedPool].free_ranges[start] = kPoolBytes;
  }
  size_t rounded = round_up(bytes, kGranule);
  size_t base = pool_take(kManagedPool, rounded);
  if (!base) return SIM_OUT_OF_MEMORY;
  memset((void *)base, 0, rounded);  // as gpu_mem_alloc (O-24)
  device_zero(base, rounded);
  g_allocations[base] = Allocation{base, rounded, bytes, ctx, true};
  ctx->allocations.insert(base);
  g_reset_freed.erase(base);
  *address = (sim_devptr)base;
  return SIM_SUCCESS;
}

int gpu_mem_free(sim_devptr address) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (g_allocations.count(address)) {
    release_allocation(address);
    return SIM_SUCCESS;
  }
  if (g_reset_freed.erase(address)) return SIM_SUCCESS;  // O-16
  return SIM_INVALID_VALUE;
}

int gpu_mem_get_info(size_t *free_bytes, size_t *total_bytes) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Context *ctx = usable_current();
  if (!ctx) return SIM_INVALID_CONTEXT;
  if (free_bytes) *free_bytes = kPoolBytes - g_pools[ctx->slot].used;
  if (total_bytes) *total_bytes = kPoolBytes;
  return SIM_SUCCESS;
}

int gpu_mem_get_address_range(sim_devptr *base, size_t *size, sim_devptr address) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Allocation *a = allocation_containing(address, 1);
  if (!a) return SIM_NOT_FOUND;
  if (base) *base = (sim_devptr)a->base;
  if (size) *size = a->requested;  // O-17
  return SIM_SUCCESS;
}

int gpu_pointer_get_attribute(void *data, unsigned int attribute, sim_devptr address) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!data) return SIM_INVALID_VALUE;
  Allocation *a = allocation_containing(address, 1);
  if (!a) return SIM_INVALID_VALUE;
  switch (attribute) {
    case PATTR_CONTEXT: *(sim_context *)data = (sim_context)a->owner; break;
    case PATTR_MEMORY_TYPE: *(unsigned *)data = kMemoryTypeDevice; break;
    case PATTR_DEVICE_POINTER: *(sim_devptr *)data = address; break;
    case PATTR_DEVICE_ORDINAL: {
      int ordinal = ordinal_of(a->managed ? a->owner->slot : slot_of(a->base));
      if (ordinal < 0) return SIM_INVALID_VALUE;
      *(int *)data = ordinal;
      break;
    }
    case PATTR_RANGE_START_ADDR: *(sim_devptr *)data = (sim_devptr)a->base; break;
    case PATTR_RANGE_SIZE: *(size_t *)data = a->requested; break;
    case PATTR_IS_MANAGED: *(int *)data = a->managed; break;
    case PATTR_MAPPED: *(int *)data = 0; break;
    default: return SIM_NOT_SUPPORTED;
  }
  return SIM_SUCCESS;
}

int gpu_memset_bytes(sim_devptr target, unsigned char value, size_t count) {
  return fill(target, value, count);
}

int gpu_memset_bytes_async(sim_devptr target, unsigned char value, size_t count,
                    sim_stream stream) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_stream(stream)) return SIM_INVALID_HANDLE;
  return fill(target, value, count);
}

int gpu_memcpy_host_to_device(sim_devptr target, const void *source, size_t bytes) {
  return copy_to_device(target, source, bytes);
}

int gpu_memcpy_host_to_device_async(sim_devptr target, const void *source, size_t bytes,
                      sim_stream stream) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_stream(stream)) return SIM_INVALID_HANDLE;
  return copy_to_device(target, source, bytes);
}

int gpu_memcpy_device_to_device(sim_devptr target, sim_devptr source, size_t bytes) {
  return copy_on_device(target, source, bytes);
}

int gpu_memcpy_device_to_device_async(sim_devptr target, sim_devptr source, size_t bytes,
                      sim_stream stream) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_stream(stream)) return SIM_INVALID_HANDLE;
  return copy_on_device(target, source, bytes);
}

int gpu_memcpy_device_to_host(void *target, sim_devptr source, size_t bytes) {
  return copy_to_host(target, source, bytes);
}

int gpu_memcpy_device_to_host_async(void *target, sim_devptr source, size_t bytes,
                      sim_stream stream) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_stream(stream)) return SIM_INVALID_HANDLE;
  return copy_to_host(target, source, bytes);
}

int gpu_mem_alloc_v2(sim_devptr *address, size_t bytes) { return gpu_mem_alloc(address, bytes); }
int gpu_mem_free_v2(sim_devptr address) { return gpu_mem_free(address); }
int gpu_memset_bytes_v2(sim_devptr target, unsigned char value, size_t count) {
  return gpu_memset_bytes(target, value, count);
}
int gpu_memcpy_host_to_device_v2(sim_devptr target, const void *source, size_t bytes) {
  return gpu_memcpy_host_to_device(target, source, bytes);
}
int gpu_memcpy_device_to_host_v2(void *target, sim_devptr source, size_t bytes) {
  return gpu_memcpy_device_to_host(target, source, bytes);
}

// --------------------------------------------------------- host memory

int gpu_mem_host_alloc(void **host, size_t bytes, unsigned int flags) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (flags & kHostAllocDeviceMap) return SIM_NOT_SUPPORTED;
  if (!host || !bytes) return SIM_INVALID_VALUE;
  void *p = malloc(bytes);
  if (!p) return SIM_OUT_OF_MEMORY;
  g_host_blocks[p] = HostBlock{bytes, flags};
  *host = p;
  return SIM_SUCCESS;
}

int gpu_mem_free_host(void *host) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  auto it = g_host_blocks.find(host);
  if (it == g_host_blocks.end()) return SIM_INVALID_VALUE;
  g_host_blocks.erase(it);
  free(host);
  return SIM_SUCCESS;
}

int gpu_mem_host_register(void *host, size_t bytes, unsigned int flags) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (flags & kHostAllocDeviceMap) return SIM_NOT_SUPPORTED;
  if (!host || !bytes) return SIM_INVALID_VALUE;
  size_t base = (size_t)host;
  auto next = g_registered.lower_bound(base);
  if (next != g_registered.end() && next->first < base + bytes)
    return SIM_HOST_MEMORY_ALREADY_REGISTERED;
  if (next != g_registered.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second > base) return SIM_HOST_MEMORY_ALREADY_REGISTERED;
  }
  g_registered[base] = bytes;
  return SIM_SUCCESS;
}

int gpu_mem_host_unregister(void *host) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!g_registered.erase((size_t)host)) return SIM_HOST_MEMORY_NOT_REGISTERED;
  return SIM_SUCCESS;
}

int gpu_mem_host_get_device_pointer(sim_devptr *, void *, unsigned int) {
  return g_initialized ? SIM_NOT_SUPPORTED : SIM_NOT_INITIALIZED;
}

int gpu_mem_host_get_flags(unsigned int *flags, void *host) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!flags) return SIM_INVALID_VALUE;
  auto it = g_host_blocks.upper_bound(host);
  if (it == g_host_blocks.begin()) return SIM_INVALID_VALUE;
  --it;
  size_t offset = (size_t)host - (size_t)it->first;
  if (offset >= it->second.bytes) return SIM_INVALID_VALUE;
  *flags = it->second.flags;
  return SIM_SUCCESS;
}

// -------------------------------------------------------------- streams

int gpu_stream_create(sim_stream *stream, unsigned int flags) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!usable_current()) return SIM_INVALID_CONTEXT;
  if (!stream || (flags & ~kStreamNonBlocking)) return SIM_INVALID_VALUE;
  Stream *s = new Stream{flags};
  g_streams.insert(s);
  *stream = (sim_stream)s;
  return SIM_SUCCESS;
}

int gpu_stream_destroy(sim_stream stream) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Stream *s = (Stream *)stream;
  if (!g_streams.erase(s)) return SIM_INVALID_HANDLE;  // includes 0, 1 and 2
  delete s;
  return SIM_SUCCESS;
}

int gpu_stream_synchronize(sim_stream stream) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  return valid_stream(stream) ? SIM_SUCCESS : SIM_INVALID_HANDLE;
}

int gpu_stream_add_callback(sim_stream stream, sim_stream_callback callback,
                        void *user_data, unsigned int flags) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!valid_stream(stream)) return SIM_INVALID_HANDLE;
  if (flags || !callback) return SIM_INVALID_VALUE;
  callback(stream, SIM_SUCCESS, user_data);  // exactly once, now
  return SIM_SUCCESS;
}

int gpu_stream_wait_event(sim_stream stream, sim_event event, unsigned int flags) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (flags) return SIM_INVALID_VALUE;
  if (!valid_stream(stream) || !g_events.count((Event *)event)) return SIM_INVALID_HANDLE;
  return SIM_SUCCESS;
}

// ------------------------------------------------------------- launches

int gpu_launch_kernel(sim_function function, unsigned int grid_x,
                   unsigned int grid_y, unsigned int grid_z,
                   unsigned int block_x, unsigned int block_y,
                   unsigned int block_z, unsigned int shared_bytes,
                   sim_stream stream, void **params, void **extra) {
  return launch(function, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                shared_bytes, stream, params, extra, false);
}

int gpu_launch_cooperative_kernel(sim_function function, unsigned int grid_x,
                              unsigned int grid_y, unsigned int grid_z,
                              unsigned int block_x, unsigned int block_y,
                              unsigned int block_z, unsigned int shared_bytes,
                              sim_stream stream, void **params) {
  return launch(function, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                shared_bytes, stream, params, NULL, true);
}

// --------------------------------------------------------------- events

int gpu_event_create(sim_event *event, unsigned int flags) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  if (!usable_current()) return SIM_INVALID_CONTEXT;
  if (!event || (flags & ~kEventFlagsMask)) return SIM_INVALID_VALUE;
  Event *e = new Event();
  e->flags = flags;
  g_events.insert(e);
  *event = (sim_event)e;
  return SIM_SUCCESS;
}

int gpu_event_destroy(sim_event event) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Event *e = (Event *)event;
  if (!g_events.erase(e)) return SIM_INVALID_HANDLE;
  delete e;
  return SIM_SUCCESS;
}

int gpu_event_elapsed_time(float *milliseconds, sim_event start, sim_event end) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Event *a = (Event *)start, *b = (Event *)end;
  if (!g_events.count(a) || !g_events.count(b)) return SIM_INVALID_HANDLE;
  if (!milliseconds) return SIM_INVALID_VALUE;
  if (!a->recorded || !b->recorded || (a->flags & kEventDisableTiming) ||
      (b->flags & kEventDisableTiming))
    return SIM_INVALID_HANDLE;
  double elapsed = b->time_ms - a->time_ms;  // O-21: host monotonic clock
  *milliseconds = (float)(elapsed > 0 ? elapsed : 0);
  return SIM_SUCCESS;
}

int gpu_event_query(sim_event event) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  return g_events.count((Event *)event) ? SIM_SUCCESS : SIM_INVALID_HANDLE;
}

int gpu_event_record(sim_event event, sim_stream stream) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Event *e = (Event *)event;
  if (!g_events.count(e) || !valid_stream(stream)) return SIM_INVALID_HANDLE;
  e->recorded = true;
  e->time_ms = now_ms();
  return SIM_SUCCESS;
}

int gpu_event_synchronize(sim_event event) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  return g_events.count((Event *)event) ? SIM_SUCCESS : SIM_INVALID_HANDLE;
}

// ------------------------------------------------------------ occupancy

int gpu_occupancy_max_active_blocks_per_multiprocessor(int *blocks,
                                                sim_function function,
                                                int block_size,
                                                size_t dynamic_smem) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Function *f = (Function *)function;
  if (!f || !g_functions.count(f)) return SIM_INVALID_HANDLE;
  if (!blocks || block_size <= 0 || block_size > (int)kMaxBlockThreads)
    return SIM_INVALID_VALUE;
  *blocks = occupancy(f, block_size, dynamic_smem);
  return SIM_SUCCESS;
}

// O-1: the conventional five parameters; the flags are ignored.
int gpu_occupancy_max_active_blocks_per_multiprocessor_with_flags(
    int *blocks, sim_function function, int block_size, size_t dynamic_smem,
    unsigned int) {
  return gpu_occupancy_max_active_blocks_per_multiprocessor(blocks, function,
                                                     block_size, dynamic_smem);
}

int gpu_occupancy_max_potential_block_size(int *min_grid, int *block_size,
                                     sim_function function,
                                     sim_block_to_smem smem_for_block,
                                     size_t dynamic_smem, int limit) {
  if (!g_initialized) return SIM_NOT_INITIALIZED;
  Function *f = (Function *)function;
  if (!f || !g_functions.count(f)) return SIM_INVALID_HANDLE;
  if (!min_grid || !block_size || limit < 0) return SIM_INVALID_VALUE;
  unsigned warp = g_gpu->wrp_size();
  unsigned top = limit > 0 ? std::min<unsigned>(limit, kMaxBlockThreads) : kMaxBlockThreads;
  unsigned best_size = 0, best_blocks = 0, best_threads = 0;
  for (unsigned size = warp; size <= top; size += warp) {
    size_t smem = smem_for_block ? smem_for_block((int)size) : dynamic_smem;
    unsigned n = occupancy(f, size, smem);
    if (n * size >= best_threads && n > 0) {  // ties: the larger size
      best_threads = n * size;
      best_size = size;
      best_blocks = n;
    }
  }
  *block_size = (int)best_size;
  *min_grid = (int)(best_blocks * g_gpu->get_config().num_shader());
  return SIM_SUCCESS;
}

int gpu_occupancy_max_potential_block_size_with_flags(
    int *min_grid, int *block_size, sim_function function,
    sim_block_to_smem smem_for_block, size_t dynamic_smem, int limit,
    unsigned int) {
  return gpu_occupancy_max_potential_block_size(min_grid, block_size, function,
                                          smem_for_block, dynamic_smem, limit);
}

// ----------------------------------------- IPC, linker, profiler (3.10)

int gpu_ipc_get_mem_handle(sim_ipc_handle *, sim_devptr) {
  return g_initialized ? SIM_NOT_SUPPORTED : SIM_NOT_INITIALIZED;
}
int gpu_ipc_open_mem_handle(sim_devptr *, sim_ipc_handle, unsigned int) {
  return g_initialized ? SIM_NOT_SUPPORTED : SIM_NOT_INITIALIZED;
}
int gpu_ipc_close_mem_handle(sim_devptr) {
  return g_initialized ? SIM_NOT_SUPPORTED : SIM_NOT_INITIALIZED;
}

int gpu_link_create(unsigned int, int *, void **, sim_link *) {
  return g_initialized ? SIM_NOT_SUPPORTED : SIM_NOT_INITIALIZED;
}
int gpu_link_add_data(sim_link, int, void *, size_t, const char *, unsigned int,
                  int *, void **) {
  return g_initialized ? SIM_NOT_SUPPORTED : SIM_NOT_INITIALIZED;
}
int gpu_link_add_file(sim_link, int, const char *, unsigned int, int *, void **) {
  return g_initialized ? SIM_NOT_SUPPORTED : SIM_NOT_INITIALIZED;
}
int gpu_link_complete(sim_link, void **, size_t *) {
  return g_initialized ? SIM_NOT_SUPPORTED : SIM_NOT_INITIALIZED;
}
int gpu_link_destroy(sim_link) {
  return g_initialized ? SIM_SUCCESS : SIM_NOT_INITIALIZED;
}

int gpu_profiler_start(void) { return g_initialized ? SIM_SUCCESS : SIM_NOT_INITIALIZED; }
int gpu_profiler_stop(void) { return g_initialized ? SIM_SUCCESS : SIM_NOT_INITIALIZED; }

// ---------------------------------------------------------- lab helpers

int gpgpusim_set_device_uuid(int slot, const void *bytes16) {
  if (slot < 0 || slot >= kSlots || !bytes16) return SIM_INVALID_VALUE;
  memcpy(g_uuid[slot], bytes16, 16);
  return SIM_SUCCESS;
}

int gpgpusim_set_visible_devices(int count, int first, int second,
                                 unsigned int links) {
  if (count < 0 || count > kSlots) return SIM_INVALID_VALUE;
  if (count >= 1 && (first < 0 || first >= kSlots)) return SIM_INVALID_VALUE;
  if (count == 2 && (second < 0 || second >= kSlots || first == second))
    return SIM_INVALID_VALUE;
  Visibility next;
  next.count = count;
  next.slot[0] = count >= 1 ? first : 0;
  next.slot[1] = count == 2 ? second : (next.slot[0] == 0 ? 1 : 0);
  bool changed = next.count != g_vis.count ||
                 (count >= 1 && next.slot[0] != g_vis.slot[0]) ||
                 (count == 2 && next.slot[1] != g_vis.slot[1]);
  if (changed) {
    // Devices are enumerated afresh: per-ordinal peer state is cleared.
    for (Context *c : g_contexts) c->peers.clear();
    g_vis = next;
  }
  g_vis.links = links;
  return SIM_SUCCESS;
}

}  // extern "C"

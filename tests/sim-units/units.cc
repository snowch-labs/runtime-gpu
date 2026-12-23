// SPDX-License-Identifier: MIT
// Unit checks of GPGPU-Sim patches 0001-0003, 0007, 0011, 0012 and 0013,
// calling the simulator directly rather than through the driver (which does
// not reach this code: docs/clean-room/patches-spec.md section 0.3). They
// are the specification's suggested harness tests.
//
// Built by tests/sim-units/build.sh against a runtime/recipes/gpgpu-sim/build.sh
// work directory, run by tests/sim-units.test.mjs:
//
//   node units.js CHECK      (in a directory holding gpgpusim.config)
//
// Prints "PASS CHECK" and exits 0, or prints what failed and exits 1.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <list>
#include <string>

#include "gpgpu_context.h"
#include "ptx.tab.h"
#include "stream_manager.h"

bool CmpOp(int type, ptx_reg_t a, ptx_reg_t b, unsigned cmpop);  // instructions.cc

static int failures = 0;
#define CHECK(cond)                                                \
  do {                                                             \
    if (!(cond)) {                                                 \
      printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      failures++;                                                  \
    }                                                              \
  } while (0)

static const char *kPtx =
    ".version 7.0\n.target sm_70\n.address_size 64\n"
    ".func (.param .b32 r) add2(.param .b32 a, .param .b32 b)\n"
    "{\n .reg .b32 %r<4>;\n ld.param.b32 %r1, [a];\n ld.param.b32 %r2, [b];\n"
    " add.s32 %r3, %r1, %r2;\n st.param.b32 [r], %r3;\n ret;\n}\n"
    ".visible .entry k(.param .u64 out)\n"
    "{\n .reg .b64 %rd<3>;\n .reg .b32 %r<2>;\n ld.param.u64 %rd1, [out];\n"
    " cvta.to.global.u64 %rd2, %rd1;\n mov.u32 %r1, 42;\n"
    " st.global.u32 [%rd2], %r1;\n ret;\n}\n";

struct Sim {
  gpgpu_context *ctx;
  gpgpu_sim *gpu;
  symbol_table *table;
};

static Sim init_sim(unsigned source_num = 1) {
  setenv("PTX_SIM_MODE_FUNC", "1", 1);
  Sim s;
  s.ctx = GPGPU_Context();
  s.gpu = s.ctx->gpgpu_ptx_sim_init_perf();
  s.ctx->func_sim->set_param_gpgpu_num_shaders(s.gpu->get_config().num_shader());
  s.table = s.ctx->gpgpu_ptx_sim_load_ptx_from_string(kPtx, source_num);
  return s;
}

// A launch of k(out) for one thread, writing 42 to *out.
static kernel_info_t *make_kernel(Sim &s, unsigned long long out) {
  function_info *entry = s.table->lookup_function("k");
  gpgpu_ptx_sim_info info;
  memset(&info, 0, sizeof info);
  entry->set_kernel_info(info);
  static unsigned long long arg;
  arg = out;
  gpgpu_ptx_sim_arg_list_t args;
  args.push_front(gpgpu_ptx_sim_arg(&arg, 8, 0));
  return s.ctx->func_sim->gpgpu_opencl_ptx_sim_init_grid(entry, args, dim3(1, 1, 1),
                                                          dim3(1, 1, 1), s.gpu);
}

static unsigned read_u32(Sim &s, unsigned long long addr) {
  unsigned v = 0;
  s.gpu->memcpy_from_gpu(&v, addr, 4);
  return v;
}

static unsigned long long zeroed_word(Sim &s) {
  unsigned long long addr = (unsigned long long)s.gpu->gpu_malloc(4);
  unsigned zero = 0;
  s.gpu->memcpy_to_gpu(addr, &zero, 4);
  return addr;
}

// 0001: start_sim_thread creates no thread; synchronize runs queued work.
static void check_sync_stream() {
  Sim s = init_sim();
  GPGPUsim_ctx *g = s.ctx->the_gpgpusim;
  s.ctx->start_sim_thread(1);
  CHECK(!g->g_sim_done);
  s.ctx->synchronize();  // nothing queued: returns at once
  CHECK(g->g_stream_manager->empty_protected());
  unsigned long long out = zeroed_word(s);
  CUstream_st *stream = new CUstream_st();
  g->g_stream_manager->add_stream(stream);
  g->g_stream_manager->push(stream_operation(make_kernel(s, out), true, stream));
  // 0003: a non-null stream without launch blocking stays queued.
  CHECK(!g->g_stream_manager->empty_protected());
  CHECK(read_u32(s, out) == 0);
  s.ctx->synchronize();
  CHECK(read_u32(s, out) == 42);
  CHECK(g->g_stream_manager->empty_protected());
  CHECK(!g->g_sim_active);
}

// 0003: a push on stream 0 runs the kernel before returning.
static void check_push_stream0() {
  Sim s = init_sim();
  GPGPUsim_ctx *g = s.ctx->the_gpgpusim;
  s.ctx->start_sim_thread(1);
  unsigned long long out = zeroed_word(s);
  g->g_stream_manager->push(stream_operation(make_kernel(s, out), true, NULL));
  CHECK(read_u32(s, out) == 42);
  CHECK(g->g_stream_manager->empty_protected());
}

// 0002: the string is parsed once, from _7.ptx, without reading stdin (the
// test feeds stdin a module with another kernel); the file is removed unless
// -save_embedded_ptx is on (argument "keep").
static void check_load_string(bool keep) {
  Sim s = init_sim(7);
  CHECK(s.table->lookup("k") != NULL);
  CHECK(s.table->lookup("intruder") == NULL);  // stdin was not read
  FILE *f = fopen("_7.ptx", "r");
  if (!keep) {
    CHECK(f == NULL);
  } else {
    CHECK(f != NULL);
    if (f) {
      std::string text;
      char buf[4096];
      size_t n;
      while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
      fclose(f);
      CHECK(text == kPtx);
    }
  }
}

// 0007: simt_stack::run_pending_path, warp size 4.
class stack_probe : public simt_stack {
 public:
  stack_probe() : simt_stack(0, 4, NULL) {}
  void push(unsigned mask, address_type pc, address_type rpc, bool call = false) {
    simt_stack_entry e;
    e.m_pc = pc;
    e.m_recvg_pc = rpc;
    e.m_active_mask = simt_mask_t(mask);
    e.m_type = call ? STACK_ENTRY_TYPE_CALL : STACK_ENTRY_TYPE_NORMAL;
    m_stack.push_back(e);
  }
  std::string describe() const {
    std::string d;
    char buf[64];
    for (const simt_stack_entry &e : m_stack) {
      snprintf(buf, sizeof buf, "[%lu pc=%u rpc=%u %s]", e.m_active_mask.to_ulong(),
               (unsigned)e.m_pc, (unsigned)e.m_recvg_pc,
               e.m_type == STACK_ENTRY_TYPE_CALL ? "call" : "normal");
      d += buf;
    }
    return d;
  }
};

static void check_simt_stack() {
  const address_type R0 = 100, R = 50, P1 = 10, P2 = 20;
  {
    stack_probe s;
    s.push(0xF, 0, R0);
    s.push(0x3, P1, R);
    s.push(0xC, P2, R);
    std::string before = s.describe();
    CHECK(!s.run_pending_path(simt_mask_t(0xF)));
    CHECK(s.describe() == before);
    CHECK(s.run_pending_path(simt_mask_t(0xC)));
    CHECK(s.describe() == "[15 pc=0 rpc=100 normal][12 pc=20 rpc=50 normal][3 pc=10 rpc=50 normal]");
  }
  {
    stack_probe s;
    s.push(0xF, 0, R0);
    s.push(0x3, P1, R);
    s.push(0xC, 30, R, true);  // call entry directly below the top
    s.push(0xC, P2, R);
    CHECK(!s.run_pending_path(simt_mask_t(0xC)));
  }
}

// 0011-b: CmpOp on .b32/.b16 compares only the type's bits.
static void check_cmpop() {
  ptx_reg_t a, b;
  a.u64 = 0xFFFFFFFFFFFFFFFFull;
  b.u64 = 0x00000000FFFFFFFFull;
  CHECK(CmpOp(B32_TYPE, a, b, EQ_OPTION));
  CHECK(!CmpOp(B32_TYPE, a, b, NE_OPTION));
  b.u64 = 0xFFFF;
  CHECK(CmpOp(B16_TYPE, a, b, EQ_OPTION));
  CHECK(!CmpOp(B16_TYPE, a, b, NE_OPTION));
  CHECK(!CmpOp(B64_TYPE, a, b, EQ_OPTION));
}

// 0012: arg_buffer_t copies are deep.
static void check_arg_buffer() {
  Sim s = init_sim();
  function_info *add2 = s.table->lookup_function("add2");
  CHECK(add2 != NULL);
  const symbol *param = add2->get_arg(0);
  CHECK(!param->is_reg());
  operand_info src(param, s.ctx);
  unsigned value = 0x12345678;
  arg_buffer_t a(param, src, &value, 4);
  {
    arg_buffer_t b(a);
    CHECK(b.get_param_buffer() != a.get_param_buffer());
    CHECK(b.get_param_buffer_size() == 4);
    CHECK(memcmp(b.get_param_buffer(), &value, 4) == 0);
  }
  arg_buffer_t c(s.ctx);
  c = a;
  CHECK(c.get_param_buffer() != a.get_param_buffer());
  const void *own = c.get_param_buffer();
  arg_buffer_t &same = c;
  c = same;  // self-assignment keeps the buffer
  CHECK(c.get_param_buffer() == own);
  CHECK(memcmp(c.get_param_buffer(), &value, 4) == 0);
  arg_buffer_list_t list;
  for (int i = 0; i < 1000; i++) list.push_back(arg_buffer_t(param, src, &value, 4));
  for (const arg_buffer_t &e : list) CHECK(memcmp(e.get_param_buffer(), &value, 4) == 0);
  CHECK(memcmp(a.get_param_buffer(), &value, 4) == 0);
}

// 0013: gpgpu_t::set_heap_base.
static void check_heap_base() {
  Sim s = init_sim();
  s.gpu->set_heap_base(0xE0000000ull);
  CHECK((unsigned long long)s.gpu->gpu_malloc(100) == 0xE0000000ull);
  CHECK((unsigned long long)s.gpu->gpu_malloc(1) == 0xE0000100ull);
  s.gpu->set_heap_base(0xC0000000ull);
  CHECK((unsigned long long)s.gpu->gpu_malloc(256) == 0xC0000000ull);
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: units CHECK\n");
    return 2;
  }
  std::string name = argv[1];
  if (name == "sync-stream") check_sync_stream();
  else if (name == "push-stream0") check_push_stream0();
  else if (name == "load-string") check_load_string(false);
  else if (name == "load-string-keep") check_load_string(true);
  else if (name == "simt-stack") check_simt_stack();
  else if (name == "cmpop") check_cmpop();
  else if (name == "arg-buffer") check_arg_buffer();
  else if (name == "heap-base") check_heap_base();
  else {
    fprintf(stderr, "unknown check %s\n", name.c_str());
    return 2;
  }
  if (failures) return 1;
  printf("PASS %s\n", name.c_str());
  return 0;
}

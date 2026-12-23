// SPDX-License-Identifier: MIT
// Written clean-room from docs/clean-room/driver-spec.md (section 1.4).
//
// The definitions GPGPU-Sim's sources expect from the driver side: the
// gpgpu_context constructor and singleton, the ptxinfo hook and the pinned
// memory maps.
#include <map>

#include "gpgpu_context.h"

gpgpu_context::gpgpu_context()
    : the_gpgpusim(NULL),
      ptxinfo(NULL),
      ptx_parser(NULL),
      func_sim(NULL),
      device_runtime(NULL),
      stats(NULL),
      g_filename(NULL),
      g_global_allfiles_symbol_table(NULL),
      requested_synchronize(false),
      debug_tensorcore(false),
      // Decision O-3: counters start at 0, except the two whose consumers
      // treat 0 as "none": register symbols are asserted to have a uid
      // above 0 (instructions.cc, set_reg) and the stream manager ignores
      // kernel uid 0 (stream_manager.cc, register_finished_kernel).
      sm_next_access_uid(0),
      warp_inst_sm_next_uid(0),
      operand_info_sm_next_uid(0),
      kernel_info_m_next_uid(1),
      g_num_ptx_inst_uid(0),
      g_ptx_cta_info_uid(0),
      symbol_sm_next_uid(1),
      function_info_sm_next_uid(0) {
  // The order the specification gives (section 1.4).
  the_gpgpusim = new GPGPUsim_ctx(this);
  ptxinfo = new ptxinfo_data(this);
  ptx_parser = new ptx_recognizer(this);
  func_sim = new cuda_sim(this);
  device_runtime = new cuda_device_runtime(this);
  stats = new ptx_stats(this);
}

gpgpu_context *GPGPU_Context() {
  static gpgpu_context *context = new gpgpu_context();
  return context;
}

// ptxas output is never parsed (no ptxas runs in WebAssembly), so the
// ptxinfo grammar's action is never reached.
void ptxinfo_data::ptxinfo_addinfo() {}

// Declared by GPGPU-Sim for pinned host memory; nothing here uses them.
std::map<void *, void **> pinned_memory;
std::map<void *, size_t> pinned_memory_size;

// SPDX-License-Identifier: MIT
// Written clean-room from docs/clean-room/driver-spec.md (section 1.4).
//
// The simulator-wide context object GPGPU-Sim's sources reach through
// GPGPU_Context() and the gpgpu_ctx back pointers. The build places this
// file at libcuda/gpgpu_context.h in the GPGPU-Sim tree, the path the
// sources include. The members and methods are those the sources use; the
// methods are defined in GPGPU-Sim's own files, the constructor and the
// free functions at the end in the driver layer (layer/sim_context.cc).
#ifndef SIM_INTERFACE_GPGPU_CONTEXT_H
#define SIM_INTERFACE_GPGPU_CONTEXT_H

#include <map>
#include <vector>

#include "../src/abstract_hardware_model.h"
#include "../src/gpgpusim_entrypoint.h"
#include "../src/option_parser.h"
// gpgpu_sim and ptx_instruction must be complete before
// cuda_device_runtime.h, which uses them without declaring them.
#include "../src/cuda-sim/ptx_ir.h"
#include "../src/gpgpu-sim/gpu-sim.h"
#include "../src/cuda-sim/cuda-sim.h"
#include "../src/cuda-sim/cuda_device_runtime.h"
#include "../src/cuda-sim/ptx-stats.h"
#include "../src/cuda-sim/ptx_loader.h"
#include "../src/cuda-sim/ptx_parser.h"

class gpgpu_context {
 public:
  gpgpu_context();

  // Simulator components, created by the constructor in this order.
  GPGPUsim_ctx *the_gpgpusim;
  ptxinfo_data *ptxinfo;
  ptx_recognizer *ptx_parser;
  cuda_sim *func_sim;
  cuda_device_runtime *device_runtime;
  ptx_stats *stats;

  // Parser state.
  char *g_filename;
  symbol_table *g_global_allfiles_symbol_table;
  std::vector<ptx_instruction *> s_g_pc_to_insn;

  bool requested_synchronize;
  bool debug_tensorcore;

  // Unique-id counters of the simulator's objects.
  unsigned sm_next_access_uid;
  unsigned warp_inst_sm_next_uid;
  unsigned operand_info_sm_next_uid;
  unsigned kernel_info_m_next_uid;
  unsigned g_num_ptx_inst_uid;
  unsigned g_ptx_cta_info_uid;
  unsigned symbol_sm_next_uid;
  unsigned function_info_sm_next_uid;

  // Defined in GPGPU-Sim's sources (ptx_loader.cc, ptx_parser.cc,
  // gpgpusim_entrypoint.cc, ptx_ir.cc, cuda-sim.cc).
  void ptx_reg_options(option_parser_t opp);
  void print_ptx_file(const char *p, unsigned source_num, const char *filename);
  symbol_table *init_parser(const char *ptx_filename);
  symbol_table *gpgpu_ptx_sim_load_ptx_from_string(const char *p,
                                                   unsigned source_num);
  symbol_table *gpgpu_ptx_sim_load_ptx_from_filename(const char *filename);
  void gpgpu_ptx_info_load_from_filename(const char *filename,
                                         unsigned sm_version);
  void gpgpu_ptxinfo_load_from_string(const char *p_for_info,
                                      unsigned source_num, unsigned sm_version,
                                      int no_of_ptx);
  void print_simulation_time();
  void synchronize();
  bool synchronize_check();
  void exit_simulation();
  gpgpu_sim *gpgpu_ptx_sim_init_perf();
  void start_sim_thread(int api);
  int gpgpu_opencl_ptx_sim_main_perf(kernel_info_t *grid);
  const ptx_instruction *pc_to_instruction(unsigned pc);
  const warp_inst_t *ptx_fetch_inst(address_type pc);
  unsigned translate_pc_to_ptxlineno(unsigned pc);
};

// The single context, created on first use.
gpgpu_context *GPGPU_Context();

// Called by the PTX parser for every function it declares.
void register_ptx_function(const char *name, function_info *impl);

#endif

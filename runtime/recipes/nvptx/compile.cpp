// nvptx-compile IN.ll OUT.ptx
//
// The browser counterpart of NVVM for Numba: parse LLVM IR, optimise it the
// way NVVM does (-O3 over the whole module, with the NVPTX target's own
// passes), and write PTX. Every function except the kernels is internalised
// first, so device functions inline into kernels and unused code goes away;
// GPGPU-Sim then sees straight-line code where Numba's status checks would
// otherwise split warps around barriers.
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"

#include <memory>
#include <optional>

using namespace llvm;

extern "C" void LLVMInitializeNVPTXTargetInfo();
extern "C" void LLVMInitializeNVPTXTarget();
extern "C" void LLVMInitializeNVPTXTargetMC();
extern "C" void LLVMInitializeNVPTXAsmPrinter();

static constexpr const char *CPU = "sm_70";
static constexpr const char *Features = "+ptx60";

int main(int argc, char **argv) {
  if (argc < 3) {
    errs() << "usage: nvptx-compile IN.ll OUT.ptx\n";
    return 2;
  }
  LLVMInitializeNVPTXTargetInfo();
  LLVMInitializeNVPTXTarget();
  LLVMInitializeNVPTXTargetMC();
  LLVMInitializeNVPTXAsmPrinter();

  LLVMContext context;
  SMDiagnostic diagnostic;
  std::unique_ptr<Module> module = parseIRFile(argv[1], diagnostic, context);
  if (!module) {
    diagnostic.print("nvptx-compile", errs());
    return 1;
  }

  Triple triple("nvptx64-nvidia-cuda");
  std::string error;
  const Target *target = TargetRegistry::lookupTarget(triple, error);
  if (!target) {
    errs() << error << "\n";
    return 1;
  }
  TargetOptions options;
  std::unique_ptr<TargetMachine> machine(target->createTargetMachine(
      triple, CPU, Features, options, std::nullopt, std::nullopt,
      CodeGenOptLevel::Aggressive));
  module->setTargetTriple(triple);
  module->setDataLayout(machine->createDataLayout());

  // Kernels are the module's interface; everything else may be inlined.
  for (Function &function : *module) {
    if (function.isDeclaration()) continue;
    if (function.getCallingConv() == CallingConv::PTX_Kernel) continue;
    function.setLinkage(GlobalValue::InternalLinkage);
  }
  if (verifyModule(*module, &errs())) return 1;

  LoopAnalysisManager loops;
  FunctionAnalysisManager functions;
  CGSCCAnalysisManager sccs;
  ModuleAnalysisManager modules;
  PassBuilder builder(machine.get());
  builder.registerModuleAnalyses(modules);
  builder.registerCGSCCAnalyses(sccs);
  builder.registerFunctionAnalyses(functions);
  builder.registerLoopAnalyses(loops);
  builder.crossRegisterProxies(loops, functions, sccs, modules);
  builder.buildPerModuleDefaultPipeline(OptimizationLevel::O3).run(*module, modules);

  std::error_code code;
  raw_fd_ostream out(argv[2], code, sys::fs::OF_None);
  if (code) {
    errs() << argv[2] << ": " << code.message() << "\n";
    return 1;
  }
  legacy::PassManager codegen;
  if (machine->addPassesToEmitFile(codegen, out, nullptr, CodeGenFileType::AssemblyFile)) {
    errs() << "NVPTX cannot emit PTX for this module\n";
    return 1;
  }
  codegen.run(*module);
  out.flush();
  return 0;
}

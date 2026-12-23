#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Reproducible WebAssembly build of the NVPTX compiler the browser uses in
# place of NVVM: LLVM's optimiser and NVPTX backend behind compile.cpp.
#
#   runtime/recipes/nvptx/build.sh WORKDIR
#
# Outputs WORKDIR/out/nvptx.{js,wasm}, and the link map in out/record/.
set -euo pipefail

LLVM_COMMIT=ea7d852a70e8bdfaf601d6626a760f9771b2c4b4   # tag llvmorg-23.1.0
EMSDK_REPO=https://github.com/emscripten-core/emsdk
EMSDK_COMMIT=5ae2b4675db7bf3f066f9b2c74f6e45837e2c0dd   # emsdk tag 7.0.5
EMSCRIPTEN=4.0.20
EMSCRIPTEN_TREE=f5012c02c20a96779e1fd8aaeaddbf91721632dafa9955400972ceb60e6aa8a0

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mkdir -p "$1" && cd "$1" && pwd)
JOBS=${JOBS:-$(nproc)}
cd "$WORK"
# shellcheck source=../inputs.sh
source "$HERE/../inputs.sh"

# The archive holds no git data, so the build is told the commit that a checkout
# would find. LLVM can put it into its version text.
unpack "$(archive llvm 23.1.0)" llvm-project llvm cmake third-party libc
# LLVM's own tests and manual take 1 GB, and the build does not need them.
rm -rf llvm-project/llvm/{test,docs}
# Pinned emsdk and toolchain (see ../inputs.sh), checked before anything compiles.
EMSDK_DIR=${EMSDK_DIR:-$WORK/emsdk}
emsdk_install "$EMSDK_DIR" "$EMSCRIPTEN" "$EMSCRIPTEN_TREE"

# 1. Native tablegen for the cross build.
cmake -G Ninja -S llvm-project/llvm -B build-native -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_TARGETS_TO_BUILD=NVPTX -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF \
  -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_INCLUDE_DOCS=OFF >build-native.log
cmake --build build-native --target llvm-tblgen -j "$JOBS" >>build-native.log

# 2. LLVM libraries for WebAssembly.
# shellcheck disable=SC1091
source "$EMSDK_DIR/emsdk_env.sh" >/dev/null 2>&1
FLAGS="-ffile-prefix-map=$WORK=/build"
emcmake cmake -G Ninja -S llvm-project/llvm -B build-wasm -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="$FLAGS" -DCMAKE_CXX_FLAGS="$FLAGS" \
  -DLLVM_TARGETS_TO_BUILD=NVPTX -DLLVM_TARGET_ARCH=wasm32 \
  -DLLVM_DEFAULT_TARGET_TRIPLE=nvptx64-nvidia-cuda -DLLVM_HOST_TRIPLE=wasm32-unknown-emscripten \
  -DLLVM_TABLEGEN="$WORK/build-native/bin/llvm-tblgen" \
  -DLLVM_ENABLE_THREADS=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF \
  -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_LIBEDIT=OFF -DLLVM_ENABLE_PIC=OFF \
  -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_DOCS=OFF \
  -DLLVM_FORCE_VC_REVISION=$LLVM_COMMIT -DLLVM_FORCE_VC_REPOSITORY=https://github.com/llvm/llvm-project \
  -DLLVM_INCLUDE_UTILS=OFF -DLLVM_BUILD_TOOLS=OFF -DLLVM_INCLUDE_TOOLS=OFF \
  >build-wasm.log
cmake --build build-wasm -j "$JOBS" --target LLVMPasses LLVMIRReader LLVMNVPTXCodeGen \
  LLVMNVPTXDesc LLVMNVPTXInfo >>build-wasm.log

# 3. The compiler.
rm -rf out && mkdir -p out/record
em++ -O2 -std=c++17 $FLAGS -fno-exceptions -fno-rtti \
  -Illvm-project/llvm/include -Ibuild-wasm/include "$HERE/compile.cpp" \
  -Wl,--start-group build-wasm/lib/libLLVM*.a -Wl,--end-group \
  -sMODULARIZE=1 -sEXPORT_NAME=createNvptxCompiler -sENVIRONMENT=worker,node \
  -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=2MB -sEXIT_RUNTIME=0 \
  -sEXPORTED_RUNTIME_METHODS=FS,callMain -sINVOKE_RUN=0 --minify=0 \
  -Wl,-Map=out/record/nvptx.map \
  -o out/nvptx.js
sha256sum out/nvptx.js out/nvptx.wasm

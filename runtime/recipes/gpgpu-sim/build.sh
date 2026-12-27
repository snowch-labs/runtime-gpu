#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Reproducible WebAssembly build of GPGPU-Sim with the clean-room driver.
#
#   runtime/recipes/gpgpu-sim/build.sh WORKDIR
#
# Outputs in WORKDIR/out:
#   simulated-gpu.so  the driver layer and the simulator as a Pyodide side
#                    module, which Numba loads with ctypes. Served.
#   gpgpusim.config  the simulator's settings: SM80_A100 without its comment
#                    lines, with 2 cores and 2 memory channels. Served.
#   cuda-sim.js      the same driver and simulator as a module of its own, with
#   cuda-sim.wasm    the settings inside. For the tests only: not served.
#   record/          the parsers that Bison and Flex generated, and the link maps.
#
# The source is the pinned archive of ../../sources.json. It never holds the
# three files of GPGPU-Sim that are made from NVIDIA files, nor the rest of
# libcuda/ and libopencl/. The driver layer, its headers, the math helpers and
# the FindCUDAToolkit stand-in are this recipe's own, in driver/, written
# clean-room from docs/clean-room/driver-spec.md.
#
# EMSDK_DIR may name an existing emsdk directory to install into (it is
# checked against the same pins); the default is WORKDIR/emsdk-3.1.58.
set -euo pipefail

EMSDK_REPO=https://github.com/emscripten-core/emsdk
EMSDK_COMMIT=5ae2b4675db7bf3f066f9b2c74f6e45837e2c0dd   # emsdk tag 7.0.5
EMSCRIPTEN=3.1.58          # ABI of Pyodide 0.27.7
EMSCRIPTEN_TREE=7d84867705d7ad67f741009af0e2f56dec750774dc85bc550990773168f571ea
CONFIG=configs/tested-cfgs/SM80_A100/gpgpusim.config
NVIDIA_DERIVED="libcuda/cuda_runtime_api.cc libcuda/cuda_api.h src/cuda-sim/cuda-math.h"

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mkdir -p "$1" && cd "$1" && pwd)
JOBS=${JOBS:-$(nproc)}
EMSDK_DIR=${EMSDK_DIR:-$WORK/emsdk-$EMSCRIPTEN}
cd "$WORK"
# shellcheck source=../inputs.sh
source "$HERE/../inputs.sh"

# 1. Sources, from the pinned archives.
unpack "$(archive gpgpu-sim "commit c3eeb6d")" gpgpu-sim
for f in $NVIDIA_DERIVED libopencl; do
  if [ -e "gpgpu-sim/$f" ]; then echo "error: the archive holds $f" >&2; exit 1; fi
done
# The simulator sources include libcuda/gpgpu_context.h. Ours takes its place.
mkdir gpgpu-sim/libcuda
cp "$HERE/driver/include/gpgpu_context.h" gpgpu-sim/libcuda/
for p in "$HERE"/patches/*.patch; do patch -d gpgpu-sim -p1 -s -F0 --no-backup-if-mismatch <"$p"; done
unpack "$(archive zlib 1.3.1)" zlib-src

# 2. Toolchain: the pinned emsdk and Emscripten (see ../inputs.sh).
emsdk_install "$EMSDK_DIR" "$EMSCRIPTEN" "$EMSCRIPTEN_TREE"
# shellcheck disable=SC1091
source "$EMSDK_DIR/emsdk_env.sh" >/dev/null 2>&1

# 3. Compile once, position-independent (the side module needs it; the
#    standalone link accepts it). Paths of the work and recipe directories
#    are mapped away so assert() messages and the like do not depend on
#    where the build ran: same input, same bytes.
FLAGS="-fPIC -fexceptions -ffile-prefix-map=$WORK=/build -ffile-prefix-map=$HERE=/recipe"
rm -rf zlib build out
mkdir -p zlib out
for f in adler32 compress crc32 deflate gzclose gzlib gzread gzwrite infback \
         inffast inflate inftrees trees uncompr zutil; do
  emcc -O2 $FLAGS -DHAVE_UNISTD_H -MD -c "zlib-src/$f.c" -o "zlib/$f.o"
done
emar rcs zlib/libz.a zlib/*.o
cp zlib-src/zlib.h zlib-src/zconf.h zlib/
emcmake cmake -S "$HERE/driver" -B build -DCMAKE_BUILD_TYPE=Release \
  -DGPGPUSIM_SOURCE_DIR="$WORK/gpgpu-sim" \
  -DCMAKE_CXX_FLAGS="$FLAGS -Wno-register" -DCMAKE_C_FLAGS="$FLAGS" \
  -DZLIB_INCLUDE_DIR="$WORK/zlib" -DZLIB_LIBRARY="$WORK/zlib/libz.a" \
  -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=BOTH -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=BOTH \
  -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=BOTH >build-configure.log
cmake --build build -j "$JOBS" >build.log 2>&1 || { tail -50 build.log >&2; exit 1; }

LIBS="build/libdriver.a build/libentrypoint.a build/cuda-sim/libptxsim.a
      build/gpgpu-sim/libgpgpusim.a build/intersim2/libintersim.a zlib/libz.a"
# The exported functions: every function sim_driver.h declares.
EXPORTS=$(grep -oE '^(int|const char \*)[[:space:]]*(gpu_[a-z0-9_]+|gpgpusim_[a-z_]+)\(' \
            "$HERE/driver/include/sim_driver.h" |
          grep -oE '(gpu_[a-z0-9_]+|gpgpusim_[a-z_]+)' | LC_ALL=C sort -u |
          sed 's/^/_/' | paste -sd, -)
# The configuration, without its comment lines (they hold only prose and
# links; the option parser ignores them). The original describes 108 cores and
# 40 memory channels, which took 748 MB of memory. With two of each, Python
# and the simulator together took 72 MB, and the programs that we compared
# printed the same.
#
# For launches in the timing model (gpgpusim_timing_mode) four more changes:
# no 5,000 cycles of waiting before each kernel, which would hide what the
# kernel does; the simulator's statistics printed every 10^9 cycles, not
# every 500 (0 would divide by zero); no latency histograms and no statistics
# file; and an L2 of 32 KB in each of its 8 parts, 256 KB in all, so that the
# small arrays of a lesson can show what happens when the data does not fit.
# Functional launches use none of these.
grep -v '^[[:space:]]*#' "gpgpu-sim/$CONFIG" |
  sed -E 's/^(-gpgpu_n_clusters) 108$/\1 2/; s/^(-gpgpu_n_mem) 40$/\1 2/
          s/^(-gpgpu_kernel_launch_latency)[[:space:]]+5000$/\1 0/
          s/^(-gpgpu_runtime_stat)[[:space:]]+500$/\1 1000000000/
          s/^(-gpgpu_memlatency_stat)[[:space:]]+14$/\1 0/
          s/^(-enable_ptx_file_line_stats)[[:space:]]+1$/\1 0/
          s/^(-gpgpu_cache:dl2)[[:space:]]+S:128:128:16,/\1 S:32:128:8,/' >out/gpgpusim.config
for o in gpgpu_n_clusters gpgpu_n_mem; do grep -qx -- "-$o 2" out/gpgpusim.config; done
for o in "gpgpu_kernel_launch_latency 0" "gpgpu_runtime_stat 1000000000" "gpgpu_memlatency_stat 0" \
         "enable_ptx_file_line_stats 0" "gpgpu_cache:dl2 S:32:128:8,L:B:m:L:X,A:192:4,32:0,32"; do
  grep -qx -- "-$o" out/gpgpusim.config
done

# wasm-ld reports one known mismatch inside GPGPU-Sim's ptxinfo parser
# (ptxinfo_error declared int in the lexer, void in the parser; the value
# is never used). Hide that report only.
quiet_link() { "$@" 2> >(grep -v "ptxinfo_error\|^>>>" >&2); }

mkdir -p out/record/parsers
cp build/cuda-sim/{ptx,ptxinfo}.tab.[ch] build/cuda-sim/lex.ptx*.[ch] out/record/parsers/
mkdir -p out/record/parsers/intersim2   # the settings of the network
cp build/intersim2/{y.tab.[ch],lex.yy.c} out/record/parsers/intersim2/

# 4. Pyodide side module (simulated-gpu.so) for ctypes and Numba.
quiet_link em++ -O2 -fPIC -fexceptions -sSIDE_MODULE=1 -sWASM_BIGINT \
  -Wl,--whole-archive $LIBS -Wl,--no-whole-archive \
  -Wl,-Map=out/record/simulated-gpu.map -o out/simulated-gpu.so

# 5. The module for the tests (driver specification 12.2). addFunction
#    (and a growable table) lets tests pass a stream callback.
quiet_link em++ -O2 -fexceptions -sMODULARIZE=1 -sEXPORT_NAME=createCudaSim \
  -sALLOW_MEMORY_GROWTH=1 -sWASM_BIGINT -sENVIRONMENT=web,worker,node \
  -sEXPORTED_FUNCTIONS="$EXPORTS,_malloc,_free" \
  -sEXPORTED_RUNTIME_METHODS=FS,ENV,HEAPU8,UTF8ToString,addFunction \
  -sALLOW_TABLE_GROWTH=1 \
  --embed-file out/gpgpusim.config@/sim/gpgpusim.config \
  $LIBS -o out/cuda-sim.js
wait

sha256sum out/{simulated-gpu.so,gpgpusim.config,cuda-sim.js,cuda-sim.wasm}

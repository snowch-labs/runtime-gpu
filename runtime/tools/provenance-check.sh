#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Written clean-room from docs/clean-room/driver-spec.md (provenance check of
# the build it specifies).
#
#   runtime/tools/provenance-check.sh GPGPUSIM_WORKDIR
#
# GPGPUSIM_WORKDIR is the directory runtime/recipes/gpgpu-sim/build.sh built in
# (for runtime/build.sh, build/gpgpu-sim). Checks that the build of GPGPU-Sim
# and the driver has no link to NVIDIA-derived files:
#
# 1. None of the outputs (simulated-gpu.so, cuda-sim.js, cuda-sim.wasm,
#    gpgpusim.config, which is also the file embedded in cuda-sim.js) holds
#    the strings nvidia, proprietary, confidential, cuda_api or
#    cuda_runtime_api, in any letter case.
# 2. GPGPU-Sim's three NVIDIA-derived files are absent from the tree that
#    was compiled, as are the rest of libcuda/ and libopencl/ except the
#    driver's own gpgpu_context.h.
# 3. Every object file has a compiler dependency file, and every file those
#    list is under one of the expected roots (the patched GPGPU-Sim tree,
#    the build directory, zlib (zlib-src and its build folder zlib), the recipe's driver/ directory, Emscripten),
#    is not one of the three NVIDIA-derived files, and has no path
#    component that names NVIDIA or a CUDA toolkit.
#
# Prints what it checked and exits nonzero on the first kind of failure.
set -euo pipefail

WORK=$(cd "$1" && pwd)
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DRIVER="$ROOT/runtime/recipes/gpgpu-sim/driver"
OUT="$WORK/out"
TERMS='nvidia|proprietary|confidential|cuda_api|cuda_runtime_api'
fail=0

echo "== 1. strings in the outputs"
for f in simulated-gpu.so cuda-sim.js cuda-sim.wasm gpgpusim.config; do
  [ -f "$OUT/$f" ] || { echo "missing: $OUT/$f"; fail=1; continue; }
  hits=$( { strings -a -n 3 "$OUT/$f"; strings -a -n 3 -e l "$OUT/$f"; } |
          grep -icE "$TERMS" || true)
  raw=$(grep -aicE "$TERMS" "$OUT/$f" || true)
  printf '%-16s sha256 %s  matches: strings %s, raw %s\n' "$f" \
    "$(sha256sum "$OUT/$f" | cut -c1-64)" "$hits" "$raw"
  if [ "$hits" != 0 ] || [ "$raw" != 0 ]; then
    { strings -a -n 3 "$OUT/$f"; } | grep -iE "$TERMS" | head -5
    fail=1
  fi
done

echo "== 2. the compiled GPGPU-Sim tree"
for f in libcuda/cuda_runtime_api.cc libcuda/cuda_api.h src/cuda-sim/cuda-math.h; do
  if [ -e "$WORK/gpgpu-sim/$f" ]; then echo "present: $f"; fail=1; else echo "absent:  $f"; fi
done
extra=$(cd "$WORK/gpgpu-sim" && find libcuda libopencl -type f 2>/dev/null | grep -vx libcuda/gpgpu_context.h || true)
if [ -n "$extra" ]; then echo "unexpected files: $extra"; fail=1; fi
if cmp -s "$WORK/gpgpu-sim/libcuda/gpgpu_context.h" "$DRIVER/include/gpgpu_context.h"; then
  echo "libcuda/gpgpu_context.h is the driver's own"
else
  echo "libcuda/gpgpu_context.h differs from driver/include/gpgpu_context.h"; fail=1
fi

echo "== 3. compiler dependency files"
objects=$(find "$WORK/build" "$WORK/zlib" -name '*.o' | wc -l)
depfiles=$(find "$WORK/build" "$WORK/zlib" -name '*.d' | wc -l)
echo "object files: $objects, dependency files: $depfiles"
[ "$objects" = "$depfiles" ] || { echo "every object needs a dependency file"; fail=1; }
deps=$(find "$WORK/build" "$WORK/zlib" -name '*.d' -print0 |
       xargs -0 cat | tr ' \\' '\n\n' | grep -v ':$' | grep '/' |
       (cd "$WORK" && xargs -r realpath -m) | LC_ALL=C sort -u)  # zlib's are relative
echo "distinct files listed: $(echo "$deps" | wc -l)"
outside=$(echo "$deps" | grep -vE "^($WORK/gpgpu-sim|$WORK/build|$WORK/zlib|$WORK/zlib-src|$DRIVER|/.*/emsdk[^/]*/upstream)/" || true)
if [ -n "$outside" ]; then echo "files outside the expected roots:"; echo "$outside"; fail=1; fi
forbidden=$(echo "$deps" | grep -iE \
  'nvidia|/cuda/|cuda-[0-9]|/cuda_runtime|cuda\.h$|cuda_fp16|cuda_api|cuda_runtime_api|src/cuda-sim/cuda-math\.h$' || true)
if [ -n "$forbidden" ]; then echo "forbidden files listed:"; echo "$forbidden"; fail=1; fi
echo "headers from the recipe's driver/ directory:"
echo "$deps" | grep "^$DRIVER/" | sed "s#^$ROOT/#  #"
echo "roots:"
echo "$deps" | sed -E "s#^($WORK/[^/]+|$DRIVER|.*/upstream)/.*#  \1#" | LC_ALL=C sort | uniq -c

if [ "$fail" = 0 ]; then echo "provenance check: PASS"; else echo "provenance check: FAIL"; exit 1; fi

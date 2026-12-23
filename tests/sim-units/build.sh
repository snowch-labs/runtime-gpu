#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build the unit-check harness (units.cc) against a GPGPU-Sim build.
#
#   tests/sim-units/build.sh RECIPE_WORKDIR OUTDIR
#
# RECIPE_WORKDIR is where runtime/recipes/gpgpu-sim/build.sh built (for
# runtime/build.sh, build/gpgpu-sim): the patched tree, the static
# libraries and the emsdk. Writes OUTDIR/units.js and units.wasm, a Node
# program with the real file system (NODERAWFS). EMSDK_DIR may name the
# emsdk instead of RECIPE_WORKDIR/emsdk-3.1.58.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(cd "$1" && pwd)
OUT=$(mkdir -p "$2" && cd "$2" && pwd)
EMSDK_DIR=${EMSDK_DIR:-$WORK/emsdk-3.1.58}
# shellcheck disable=SC1091
source "$EMSDK_DIR/emsdk_env.sh" >/dev/null 2>&1
DRIVER=$(cd "$HERE/../../runtime/recipes/gpgpu-sim/driver" && pwd)
# The same definitions the simulator libraries were compiled with.
DEFINES=$(sed -n 's/^CXX_DEFINES = //p' "$WORK/build/CMakeFiles/entrypoint.dir/flags.make")
B=$WORK/build
# shellcheck disable=SC2086
em++ -O1 -std=gnu++17 -fexceptions -Wno-register -Wno-non-c-typedef-for-linkage $DEFINES \
  -I"$WORK/zlib" -I"$WORK/gpgpu-sim/src" -I"$WORK/gpgpu-sim/libcuda" \
  -I"$DRIVER/include" -I"$B/cuda-sim" \
  "$HERE/units.cc" \
  "$B/libdriver.a" "$B/libentrypoint.a" "$B/cuda-sim/libptxsim.a" \
  "$B/gpgpu-sim/libgpgpusim.a" "$B/intersim2/libintersim.a" "$WORK/zlib/libz.a" \
  -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sWASM_BIGINT -sEXIT_RUNTIME=1 \
  -o "$OUT/units.js" 2> >(grep -v "ptxinfo_error\|^>>>" >&2 || true)
wait

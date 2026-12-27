#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Runs the tests of the WebAssembly simulator against the library for Linux.
#
#   tests/linux/run.sh [WORKDIR]
#
# WORKDIR is where runtime/recipes/gpgpu-sim-linux/build.sh built (default: build/gpgpu-sim-linux).
# tests/driver.test.mjs and tests/patches.test.mjs reach the library through module.cjs and server.c.
# tests/sim-units.test.mjs runs units.cc, linked with the simulator's static libraries. The host's
# GCC builds server.c and units.cc.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
WORK=$(cd "${1:-$ROOT/build/gpgpu-sim-linux}" && pwd); B=$WORK/build; DRIVER=$ROOT/runtime/recipes/gpgpu-sim/driver
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cp "$WORK/out/libsimulated-gpu.so" "$WORK/out/gpgpusim.config" "$T/"; cp "$HERE/module.cjs" "$T/cuda-sim.js"
printf '\0asm\1\0\0\0' >"$T/cuda-sim.wasm"   # an empty module: the tests read this file
gcc -O1 -Wall -Wextra -no-pie "$HERE/server.c" -o "$T/server" -Wl,--no-as-needed "$T/libsimulated-gpu.so" -Wl,-rpath,'$ORIGIN'
DEFINES=$(sed -n 's/^CXX_DEFINES = //p' "$B/CMakeFiles/entrypoint.dir/flags.make")
# shellcheck disable=SC2086
g++ -O1 -std=gnu++17 -Wno-register $DEFINES -I"$WORK/zlib" -I"$WORK/gpgpu-sim/src" -I"$WORK/gpgpu-sim/libcuda" \
  -I"$DRIVER/include" -I"$B/cuda-sim" "$ROOT/tests/sim-units/units.cc" -Wl,--start-group "$B/libdriver.a" "$B/libentrypoint.a" \
  "$B/cuda-sim/libptxsim.a" "$B/gpgpu-sim/libgpgpusim.a" "$B/intersim2/libintersim.a" "$WORK/zlib/libz.a" -Wl,--end-group -o "$T/units"
cd "$ROOT"
CI=1 GPGPUSIM_ARTIFACTS=$T GPGPUSIM_POINTER=8 GPGPUSIM_WORKDIR=$WORK GPGPUSIM_UNITS=$T/units \
  node --test tests/driver.test.mjs tests/patches.test.mjs tests/sim-units.test.mjs

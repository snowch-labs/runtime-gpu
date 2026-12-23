#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Written clean-room from docs/clean-room/driver-spec.md (section 12.6 tests).
#
# Regenerates kernels.ptx from kernels.cu with a host Clang (CLANG, default
# clang++-18), as a course that compiles CUDA C does: CUDA device-only for sm_70,
# without CUDA headers or libraries.
set -euo pipefail
cd "$(dirname "$0")"
CLANG=${CLANG:-clang++-18}
"$CLANG" -x cuda --cuda-device-only --cuda-gpu-arch=sm_70 -nocudainc -nocudalib \
  -include __clang_cuda_builtin_vars.h -O2 -ffp-contract=off -S kernels.cu -o kernels.ptx

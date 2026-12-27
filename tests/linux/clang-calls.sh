#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Shows what Clang calls by itself for a program with kernels, and checks that it is what gpu-direct.c
# and gpu.h expect. This output is the source of those functions: see "What the author read" in
# runtime/recipes/gpgpu-sim-linux/README.md.
#
#   CLANG=clang-14 tests/linux/clang-calls.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
printf 'PTX1x\0' >"$T/code"
"${CLANG:-clang-14}" -x cuda --cuda-gpu-arch=sm_70 -nocudainc -nocudalib --cuda-host-only -O0 -S -emit-llvm \
  -Xclang -fcuda-include-gpubinary -Xclang "$T/code" -I"$HERE/../../runtime/recipes/gpgpu-sim-linux/programs" \
  "$HERE/clang-calls.cu" -o "$T/out.ll" 2>/dev/null
grep -E 'call .*@(cuda|__cuda)|^@[0-9]+ = |^@__cuda_fatbin_wrapper' "$T/out.ll" | sed 's/^ *//'
has() { grep -qE -- "$1" "$T/out.ll" || { echo "not as expected: $2" >&2; exit 1; }; }
has '^@__cuda_fatbin_wrapper = .*\{ i32, i32, i8\*, i8\* \} \{ i32 [0-9]+, i32 [0-9]+, i8\* getelementptr' 'the record: two ints, a pointer to the code, a pointer'
has 'call i8\*\* @__cudaRegisterFatBinary\(i8\* bitcast .*@__cuda_fatbin_wrapper' 'the record is given, and a pointer comes back'
has 'call i32 @__cudaRegisterFunction\(i8\*\* %0, i8\* bitcast .*@_Z20__device_stub__alphaPif to i8\*\), i8\* getelementptr .*@0,' 'that pointer, the function, the name'
has '^@0 = .*c"_Z5alphaPif\\00"' 'the name of the kernel'
has 'call i32 @cudaSetupArgument\(i8\* %[0-9]+, i64 4, i64 8\)' 'an argument: address, size, offset'
has 'call i32 @cudaLaunch\(i8\* bitcast .*@_Z20__device_stub__alphaPif to i8\*\)' 'the launch gets the same function'
echo 'as gpu-direct.c expects'

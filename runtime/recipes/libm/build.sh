#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Device math library for the browser NVPTX compiler.
#
#   runtime/recipes/libm/build.sh WORKDIR
#
# Numba's CUDA target lowers math.sin and friends to calls into NVIDIA's
# libdevice (__nv_sinf, ...). NVIDIA's library is not included here. This
# builds the same entry points from LLVM libc (Apache-2.0 WITH LLVM-exception)
# and, for the functions LLVM libc lacks, musl (MIT).
#
# Outputs WORKDIR/out/libm-nvptx.json: one self-contained LLVM IR snippet per
# symbol plus the symbols each one references, so the compiler appends only
# what a kernel calls (see split.py). WORKDIR/out/record/libm-objects.txt lists
# the source files that are in it.
set -euo pipefail

# LLVM 18's clang (with the NVPTX target), llvm-link and opt, all from the
# same LLVM 18: LLVM 19's opt rejects the pass name lowerswitch, and LLVM 18's
# llvm-link cannot read clang-19 bitcode. Verified with Ubuntu 24.04's 18.1.3.
CLANG=${CLANG:-clang-18}
LLVM_BIN=${LLVM_BIN:-/usr/lib/llvm-18/bin}

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mkdir -p "$1" && cd "$1" && pwd)
cd "$WORK"
# shellcheck source=../inputs.sh
source "$HERE/../inputs.sh"

unpack "$(archive llvm 23.1.0)" llvm-project libc
unpack "$(archive emscripten 4.0.20)" emscripten system/lib/libc/musl

LIBC=$WORK/llvm-project/libc
MUSL=$WORK/emscripten/system/lib/libc/musl
TARGET=(--target=nvptx64-nvidia-cuda -march=sm_70 -nogpulib -O2 -g0
        -ffreestanding -fno-builtin -fno-strict-aliasing -emit-llvm -c)
MUSL_NAMES="acosh asinh atanh cosh sinh tanh erf erfc erff erfcf tgamma tgammaf lgamma_r lgammaf_r"

rm -rf obj out all.bc && mkdir -p obj out

# 1. The __nv_* wrappers and the LLVM libc functions they call.
"$CLANG" "${TARGET[@]}" -std=c++17 -fno-exceptions -fno-rtti \
  -DLIBC_NAMESPACE=__llvm_libc -DLIBC_FULL_BUILD -I"$LIBC" -I"$LIBC/include" \
  "$HERE/nv_math.cpp" -o obj/nv_math.bc
libc() {
  "$CLANG" "${TARGET[@]}" -std=c++17 -fno-exceptions -fno-rtti \
    -DLIBC_NAMESPACE=__llvm_libc -DLIBC_FULL_BUILD -I"$LIBC" -I"$LIBC/include" \
    "$LIBC/src/math/generic/$1.cpp" -o "obj/libc_$1.bc"
}
for f in $(cat "$HERE/nv_math.cpp" "$HERE/shims.cpp" | grep -o '"src/math/[a-z0-9]*\.h"' | sed 's|.*/||; s|\.h"||' | sort -u); do
  libc "$f"
done

# 2. musl, with its public names prefixed so they cannot clash. musl's own
#    helpers (__sin, __expo2, ...) come along; standard functions it calls
#    (exp, log, ...) resolve to LLVM libc through shims.cpp.
musl() {
  local defs=()
  for n in $MUSL_NAMES; do defs+=("-D$n=musl_$n"); done
  "$CLANG" "${TARGET[@]}" -std=c99 -w -nostdinc -D_GNU_SOURCE "${defs[@]}" \
    -I"$MUSL/arch/emscripten" -I"$MUSL/arch/generic" -I"$MUSL/src/include" \
    -I"$MUSL/src/internal" -I"$MUSL/include" "$MUSL/src/math/$1.c" -o "obj/musl_$1.bc"
}
for f in acosh asinh atanh cosh sinh tanh erf erff tgamma tgammaf lgamma_r lgammaf_r; do musl "$f"; done
"$CLANG" "${TARGET[@]}" -std=c++17 -fno-exceptions -fno-rtti \
  -DLIBC_NAMESPACE=__llvm_libc -DLIBC_FULL_BUILD -I"$LIBC" -I"$LIBC/include" \
  "$HERE/shims.cpp" -o obj/shims.bc

# Pull in musl's internal helpers until nothing is undefined.
for _ in 1 2 3 4; do
  "$LLVM_BIN/llvm-link" obj/*.bc -o all.bc
  missing=$("$LLVM_BIN/llvm-nm" -u all.bc | awk '{print $2}' | grep -v '^llvm\.' || true)
  [ -z "$missing" ] && break
  for s in $missing; do
    if [[ $s =~ ^_ZN11__llvm_libc[0-9]+([a-z0-9]+) ]]; then
      f=${BASH_REMATCH[1]}
      [ -f "obj/libc_$f.bc" ] || libc "$f"
      continue
    fi
    [ -f "$MUSL/src/math/$s.c" ] && [ ! -f "obj/musl_$s.bc" ] && musl "$s" || true
  done
done
if [ -n "$missing" ]; then echo "unresolved: $missing" >&2; exit 1; fi

# 3. Keep only __nv_*, inline, and split per symbol.
"$LLVM_BIN/opt" -passes='internalize,globaldce,default<O2>,function(lowerswitch),globaldce' \
  -internalize-public-api-file=<("$LLVM_BIN/llvm-nm" --defined-only obj/nv_math.bc | awk '$3 ~ /^__nv_/ {print $3}') \
  all.bc -o obj/libm.bc
"$LLVM_BIN/llvm-dis" obj/libm.bc -o obj/libm.ll
python3 "$HERE/split.py" obj/libm.ll out/libm-nvptx.json
mkdir out/record
(cd obj && ls libc_*.bc musl_*.bc) | LC_ALL=C sort |
  sed -E 's|^libc_(.*)\.bc|LLVM libc 23.1.0  libc/src/math/generic/\1.cpp|; s|^musl_(.*)\.bc|musl 1.2.5  system/lib/libc/musl/src/math/\1.c|' >out/record/libm-objects.txt
sha256sum out/libm-nvptx.json

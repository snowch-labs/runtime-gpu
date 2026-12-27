#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#   runtime/tools/provenance-check-linux.sh WORKDIR
#
# Run it from the checkout that built: the files list its paths.
#
# WORKDIR is the directory runtime/recipes/gpgpu-sim-linux/build.sh built in (for
# runtime/build.sh, build/gpgpu-sim-linux). The check of provenance-check.sh, for the library
# for Linux:
#
# 1. No output holds the strings nvidia, proprietary, confidential, cuda_api or
#    cuda_runtime_api, in any letter case, nor a path of the machine that built it.
# 2. GPGPU-Sim's three NVIDIA-derived files are absent from the tree that was compiled, as are
#    the rest of libcuda/ and libopencl/ except the driver's own gpgpu_context.h.
# 3. Every object file has a compiler dependency file. Every file that those list is in the
#    patched GPGPU-Sim tree, the build folder, zlib, driver/, programs/ or Debian's own
#    /usr/include and /usr/lib/gcc, and no path names NVIDIA or a CUDA toolkit.
# 4. The link took only these objects and libraries, the library needs only the C and C++
#    libraries of Debian 12, and it exports only functions of sim_driver.h.
set -euo pipefail
WORK=$(cd "$1" && pwd)
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DRIVER="$ROOT/runtime/recipes/gpgpu-sim/driver"; PROGRAMS="$ROOT/runtime/recipes/gpgpu-sim-linux/programs"
OUT="$WORK/out"; LIB="$OUT/libsimulated-gpu.so"; MAP="$OUT/record/libsimulated-gpu.map"
TERMS="nvidia|proprietary|confidential|cuda_api|cuda_runtime_api|$WORK|$ROOT"
fail=0
bad() { echo "$1"; echo "$2" | head -10; fail=1; }

echo "== 1. strings in the outputs"
for f in "$LIB" "$OUT/gpgpusim.config" "$OUT/gpu-direct.o"; do
  [ -f "$f" ] || { echo "missing: $f"; exit 1; }
  hits=$( { strings -a -n 3 "$f"; strings -a -n 3 -e l "$f"; } | grep -iE "$TERMS" || true)
  raw=$(grep -aicE "$TERMS" "$f" || true)
  echo "$(basename "$f") sha256 $(sha256sum "$f" | cut -c1-64)"
  if [ -n "$hits" ] || [ "$raw" != 0 ]; then bad "forbidden strings, $raw lines:" "$hits"; fi
done

echo "== 2. the compiled GPGPU-Sim tree"
for f in libcuda/cuda_runtime_api.cc libcuda/cuda_api.h src/cuda-sim/cuda-math.h; do
  if [ -e "$WORK/gpgpu-sim/$f" ]; then bad "present:" "$f"; else echo "absent:  $f"; fi
done
extra=$(cd "$WORK/gpgpu-sim" && find libcuda libopencl -type f 2>/dev/null | grep -vx libcuda/gpgpu_context.h || true)
[ -z "$extra" ] || bad "unexpected files:" "$extra"
cmp "$WORK/gpgpu-sim/libcuda/gpgpu_context.h" "$DRIVER/include/gpgpu_context.h" || fail=1

echo "== 3. compiler dependency files"
objects=$(find "$WORK/build" "$WORK/zlib" -name '*.o' | wc -l)
depfiles=$(find "$WORK/build" "$WORK/zlib" -name '*.d' | wc -l)
echo "object files: $objects, dependency files: $depfiles"
if [ "$objects" != "$depfiles" ] || [ "$objects" = 0 ]; then bad "every object needs a dependency file" ""; fi
# Debian's files are in the container, so their paths are made plain without looking at the disk.
deps=$(find "$WORK/build" "$WORK/zlib" -name '*.d' -print0 | xargs -0 cat | tr ' \\' '\n\n' | grep -v ':$' | grep '/' |
       (cd "$WORK" && xargs -r realpath -ms) | LC_ALL=C sort -u)
echo "distinct files listed: $(echo "$deps" | wc -l)"
outside=$(echo "$deps" | grep -vE "^($WORK/gpgpu-sim|$WORK/build|$WORK/zlib|$WORK/zlib-src|$DRIVER|$PROGRAMS|/usr/include|/usr/lib/gcc/x86_64-linux-gnu/12/include)/" || true)
[ -z "$outside" ] || bad "files outside the expected roots:" "$outside"
forbidden=$(echo "$deps" | grep -iE \
  'nvidia|/cuda/|cuda-[0-9]|/cuda_runtime|cuda\.h$|cuda_fp16|cuda_api|cuda_runtime_api|src/cuda-sim/cuda-math\.h$' || true)
[ -z "$forbidden" ] || bad "forbidden files listed:" "$forbidden"
echo "roots:"
echo "$deps" | sed -E "s#^($WORK/[^/]+|$DRIVER|/usr/include|/usr/lib/gcc)/.*#  \1#; s#$WORK#WORKDIR#; s#$ROOT/##" | LC_ALL=C sort | uniq -c

for f in gpu.h gpucc; do cmp "$OUT/$f" "$PROGRAMS/$f" || fail=1; done
cmp "$OUT/gpu-direct.o" "$WORK/build/programs/gpu-direct.o" || fail=1

# For GCC's exception: every object is GCC 12.2's own output, without the compiler's inner form.
marks=0
while read -r o; do
  readelf -p .comment "$o" 2>/dev/null | grep -q 'GCC: (Debian 12\.2\.0-14+deb12u1) 12\.2\.0' || bad "not made by GCC 12.2 of Debian 12:" "$o"
  ! readelf -SW "$o" | grep -q '\.gnu\.lto_' || bad "holds link-time code:" "$o"
  marks=$((marks + 1))
done < <(find "$WORK/build" "$WORK/zlib" -name '*.o')
echo "objects made by Debian's GCC 12.2 without link-time code: $marks"

echo "== 4. the link"
gcc=/usr/lib/gcc/x86_64-linux-gnu/12
loads=$(sed -n 's/^LOAD //p' "$MAP" | LC_ALL=C sort -u | (cd "$WORK" && xargs realpath -ms))
unknown=$(echo "$loads" | grep -vE "^($WORK/(build|zlib)/|$gcc/(crt(begin|end)S\.o|libgcc\.a|libgcc_s\.so|libstdc\+\+\.so)$|/usr/lib/x86_64-linux-gnu/(crt[in]\.o|lib[cm]\.so|libc_nonshared\.a|libgcc_s\.so\.1)$|(/usr)?/lib/x86_64-linux-gnu/(libc\.so\.6|libm\.so\.6|libmvec\.so\.1)$|/lib64/ld-linux-x86-64\.so\.2$)" || true)
[ -z "$unknown" ] || bad "the link read other files:" "$unknown"
echo "objects of Debian with bytes in the library, by section:"
# The map's part before "Linker script and memory map" also names what the linker read and threw away.
# The tables that it makes itself (.dynsym and others) stand under the first object, crti.o.
live=$(sed '1,/^Linker script and memory map/d' "$MAP" | awk '
  NF == 1 && /^ \.[a-z]/ { name = $1; next }
  /^ \.[a-z]/ && $2 ~ /^0x/ && $4 ~ /^\/usr\// { print $1, $3, $4 }
  /^  +0x/ && name && $3 ~ /^\/usr\// { print name, $2, $3 }
  { name = "" }' | grep -v ' 0x0 ' | grep -vE '^\.(gnu\.hash|gnu\.version[_a-z]*|dynsym|dynstr|rela\.[^ ]+|plt(\.got)?|got(\.plt)?|dynamic|eh_frame_hdr|note\.[-a-zA-Z.]+|comment|interp) ' |
  sed 's#/usr/[^ ]*/##' | LC_ALL=C sort)
echo "$live" | sed 's/^/  /'
[ -n "$live" ] || bad "the map was not understood" ""
other=$(echo "$live" | grep -vE ' (crti|crtn|crtbeginS|crtendS)\.o$' || true)
[ -z "$other" ] || bad "other objects of Debian are inside. The notices do not name them:" "$other"
needed=$(readelf -d "$LIB" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | LC_ALL=C sort | paste -sd' ')
echo "needs: $needed"
[ "$needed" = 'libc.so.6 libgcc_s.so.1 libm.so.6 libstdc++.so.6' ] || bad "other libraries are expected" "$needed"
newest=$(objdump -T "$LIB" | grep -oE 'GLIBC_[0-9.]+' | sort -uV | tail -1)
echo "newest C library version asked for: $newest (Debian 12 has 2.36)"
[ "$(printf '%s\nGLIBC_2.36\n' "$newest" | sort -V | tail -1)" = GLIBC_2.36 ] || bad "too new:" "$newest"
exports=$(nm -D --defined-only "$LIB" | awk '{print $3}' | LC_ALL=C sort)
declared=$(grep -oE '\b(gpu_[a-z0-9_]+|gpgpusim_[a-z_]+)\(' "$DRIVER/include/sim_driver.h" | tr -d '(' | LC_ALL=C sort -u)
echo "exported functions: $(echo "$exports" | wc -l)"
[ "$exports" = "$declared" ] || bad "the exports are not those of sim_driver.h:" "$(diff <(echo "$exports") <(echo "$declared") || true)"

if [ "$fail" = 0 ]; then echo "provenance check: PASS"; else echo "provenance check: FAIL"; exit 1; fi

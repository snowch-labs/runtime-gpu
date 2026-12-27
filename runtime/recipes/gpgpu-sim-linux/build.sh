#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Reproducible build of GPGPU-Sim and the clean-room driver for x86-64 Linux, as a shared
# library for programs in the C set of runtime-linux (Debian 12, glibc 2.36).
#
#   runtime/recipes/gpgpu-sim-linux/build.sh WORKDIR
#
# Outputs in WORKDIR/out:
#   libsimulated-gpu.so  the driver layer and the simulator. It exports only the functions of
#                        driver/include/sim_driver.h.
#   gpgpusim.config      the simulator's settings, made as for the WebAssembly build.
#   gpu.h, gpucc, gpu-direct.o  what a C++ program for the simulated GPU is built with.
#   LICENSE              the terms of these three and of the driver layer.
#   record/              the parsers that Bison and Flex wrote, the link map, the versions of the
#                        Debian packages that compiled and linked, and Debian's headers that a
#                        file used. notices.py reads it.
#
# The source is that of ../gpgpu-sim: the same archives, patches and driver/, and one patch more in
# patches/. The host's CMake, Bison and Flex run as they do there. The compiler, the C library
# and the linker are Debian 12's
# own, in a container without a network. Its image is pinned by digest, so nothing is installed.
set -euo pipefail

IMAGE=buildpack-deps@sha256:7b33840603e93b1a5ce7bcca1ea536e8bfcc2c2916f176a361641678fb125e4a   # bookworm
PACKAGES='binutils=2.40-2 g++-12=12.2.0-14+deb12u1 gcc-12=12.2.0-14+deb12u1 libc6-dev=2.36-9+deb12u15 libgcc-12-dev=12.2.0-14+deb12u1 linux-libc-dev=6.1.195-1 libstdc++-12-dev=12.2.0-14+deb12u1'
CONFIG=configs/tested-cfgs/SM80_A100/gpgpusim.config
NVIDIA_DERIVED="libcuda/cuda_runtime_api.cc libcuda/cuda_api.h src/cuda-sim/cuda-math.h"

HERE=$(cd "$(dirname "$0")" && pwd)
BASE=$(cd "$HERE/../gpgpu-sim" && pwd)
WORK=$(mkdir -p "$1" && cd "$1" && pwd)
JOBS=${JOBS:-$(nproc)}
cd "$WORK"
# shellcheck source=../inputs.sh
source "$HERE/../inputs.sh"

# 1. Sources, as in ../gpgpu-sim/build.sh.
unpack "$(archive gpgpu-sim "commit c3eeb6d")" gpgpu-sim
for f in $NVIDIA_DERIVED libopencl; do
  if [ -e "gpgpu-sim/$f" ]; then echo "error: the archive holds $f" >&2; exit 1; fi
done
mkdir gpgpu-sim/libcuda
cp "$BASE/driver/include/gpgpu_context.h" gpgpu-sim/libcuda/
for p in "$BASE"/patches/*.patch "$HERE"/patches/*.patch; do patch -d gpgpu-sim -p1 -s -F0 --no-backup-if-mismatch <"$p"; done
unpack "$(archive zlib 1.3.1)" zlib-src

# 2. The compiler: one container for the whole build, and a small command for each tool that
#    runs it there, in the same folder. The container sees the work folder and the recipes only.
rm -rf zlib build out tools
mkdir -p zlib out/record/parsers tools
box=$(docker run -d --rm --init --network none --platform linux/amd64 --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e LC_ALL=C -e SOURCE_DATE_EPOCH=0 -v "$WORK:$WORK" -v "$HERE/..:$HERE/..:ro" "$IMAGE" sleep infinity)
trap 'docker kill "$box" >/dev/null 2>&1 || true' EXIT
for tool in gcc g++ ar ranlib ld nm strip; do
  printf '#!/bin/sh\nexec docker exec -w "$PWD" %s %s "$@"\n' "$box" "$tool" >"tools/$tool"
  chmod +x "tools/$tool"
done
for pin in $PACKAGES; do
  got=$(docker exec "$box" dpkg-query -W -f '${Version}' "${pin%%=*}")
  [ "$got" = "${pin#*=}" ] || { echo "error: ${pin%%=*} is $got, expected ${pin#*=}" >&2; exit 1; }
done
docker exec "$box" dpkg-query -W -f '${source:Package} ${source:Version} ${Package} ${Version}\n' \
  $(sed 's/=[^ ]*//g' <<<"$PACKAGES") | LC_ALL=C sort >out/record/packages.txt
T=$WORK/tools

# 3. Compile. Paths are mapped away, as in the WebAssembly build: same input, same bytes.
FLAGS="-fPIC -fexceptions -ffunction-sections -fdata-sections -ffile-prefix-map=$WORK=/build -ffile-prefix-map=$BASE=/recipe"
for f in adler32 compress crc32 deflate gzclose gzlib gzread gzwrite infback \
         inffast inflate inftrees trees uncompr zutil; do
  "$T/gcc" -O2 $FLAGS -DHAVE_UNISTD_H -MD -c "zlib-src/$f.c" -o "zlib/$f.o"
done
"$T/ar" rcsD zlib/libz.a zlib/*.o
cp zlib-src/zlib.h zlib-src/zconf.h zlib/
cmake -S "$BASE/driver" -B build -G 'Unix Makefiles' -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$T/gcc" -DCMAKE_CXX_COMPILER="$T/g++" -DCMAKE_AR="$T/ar" -DCMAKE_RANLIB="$T/ranlib" \
  -DGPGPUSIM_SOURCE_DIR="$WORK/gpgpu-sim" -DGPGPUSIM_BUILD_STRING=gpgpu-sim_git-commit-c3eeb6d_linux-driver \
  -DCMAKE_CXX_FLAGS="$FLAGS -Wno-register" -DCMAKE_C_FLAGS="$FLAGS" \
  -DZLIB_INCLUDE_DIR="$WORK/zlib" -DZLIB_LIBRARY="$WORK/zlib/libz.a" >build-configure.log
cmake --build build -j "$JOBS" >build.log 2>&1 || { tail -50 build.log >&2; exit 1; }
# The CPU's side of programs (programs/).
mkdir build/programs
"$T/gcc" -O2 -Wall -Wextra -Werror -ffile-prefix-map="$HERE"=/recipe -I"$BASE/driver/include" \
  -MD -c "$HERE/programs/gpu-direct.c" -o build/programs/gpu-direct.o
cp build/cuda-sim/{ptx,ptxinfo}.tab.[ch] build/cuda-sim/lex.ptx*.[ch] out/record/parsers/
mkdir out/record/parsers/intersim2; cp build/intersim2/{y.tab.[ch],lex.yy.c} out/record/parsers/intersim2/

# Debian's headers that a compiled file used, and its copyright files, for notices.py.
find build zlib -name '*.d' -print0 | xargs -0 cat | tr ' \\' '\n\n' | grep -E '^/usr/(include|lib)/' | grep -v ':$' |
  xargs realpath -ms | LC_ALL=C sort -u >build/debian-headers.txt
mkdir out/record/debian
docker exec "$box" tar -chf - -C / -T "$WORK/build/debian-headers.txt" /usr/share/doc/libgcc-12-dev/copyright 2>/dev/null |
  tar -xf - --no-same-owner -C out/record/debian

grep -v '^[[:space:]]*#' "gpgpu-sim/$CONFIG" |
  sed -E 's/^(-gpgpu_n_clusters) 108$/\1 2/; s/^(-gpgpu_n_mem) 40$/\1 2/' >out/gpgpusim.config
for o in gpgpu_n_clusters gpgpu_n_mem; do grep -qx -- "-$o 2" out/gpgpusim.config; done

# 4. Link. Only what sim_driver.h declares can be seen from outside.
{ echo '{ global:'
  grep -oE '^(int|const char \*)[[:space:]]*(gpu_[a-z0-9_]+|gpgpusim_[a-z_]+)\(' "$BASE/driver/include/sim_driver.h" |
    grep -oE '(gpu_[a-z0-9_]+|gpgpusim_[a-z_]+)' | LC_ALL=C sort -u | sed 's/$/;/'
  echo 'local: *; };'; } >build/exports.map
"$T/g++" -shared -O2 -s -o out/libsimulated-gpu.so \
  -Wl,-soname,libsimulated-gpu.so -Wl,--version-script=build/exports.map -Wl,-z,defs -Wl,--as-needed -Wl,--gc-sections \
  -Wl,--whole-archive build/libdriver.a build/libentrypoint.a build/cuda-sim/libptxsim.a \
  build/gpgpu-sim/libgpgpusim.a build/intersim2/libintersim.a zlib/libz.a -Wl,--no-whole-archive \
  -Wl,-Map=out/record/libsimulated-gpu.map
# 5. The files that a program is built with (programs/). They are used from one folder, with the library.
cp build/programs/gpu-direct.o out/
cp "$HERE"/programs/{gpu.h,gpucc} "$HERE/../../../LICENSE" out/
chmod 644 out/gpu-direct.o out/gpu.h out/LICENSE; chmod 755 out/gpucc

chmod 755 out/libsimulated-gpu.so; chmod 644 out/record/libsimulated-gpu.map

sha256sum out/{libsimulated-gpu.so,gpgpusim.config,gpu-direct.o,gpu.h,gpucc}

#!/bin/sh
# in-linux/build.sh: the simulator inside Linux (the owner's question in issue 92).
# Builds GPGPU-Sim and our driver layer natively for x86-64, from the same cut-down
# archive and patches as runtime/recipes/gpgpu-sim/build.sh, then links each program
# statically with gpu-direct.c. The three NVIDIA-derived files are not in the archive.
# Needs: cmake, make, bison, flex, g++, clang, zlib (static), and the archive
# gpgpu-sim-c3eeb6d-files-removed.tar.gz of the runtime-gpu release in $W.
set -e
here=$(cd "$(dirname "$0")/.." && pwd); H=$here/../../runtime/recipes/gpgpu-sim; W=${W:-/home/user/native}
cd "$W"; rm -rf gpgpu-sim build; mkdir gpgpu-sim
tar xf gpgpu-sim-c3eeb6d-files-removed.tar.gz --no-same-owner -C gpgpu-sim --strip-components=1
for f in libcuda/cuda_runtime_api.cc libcuda/cuda_api.h src/cuda-sim/cuda-math.h libopencl; do
  if [ -e "gpgpu-sim/$f" ]; then echo "stop: the archive holds $f" >&2; exit 1; fi; done
mkdir gpgpu-sim/libcuda; cp "$H/driver/include/gpgpu_context.h" gpgpu-sim/libcuda/
for p in "$H"/patches/*.patch; do patch -d gpgpu-sim -p1 -s -F0 --no-backup-if-mismatch < "$p"; done
# -fpermissive: our include/cuda-math.h declares isnanf static, and glibc declares it extern.
cmake -S "$H/driver" -B build -DCMAKE_BUILD_TYPE=Release -DGPGPUSIM_SOURCE_DIR="$W/gpgpu-sim" \
  -DCMAKE_CXX_FLAGS="-O2 -fexceptions -Wno-register -fpermissive" -DCMAKE_C_FLAGS="-O2 -fexceptions" > conf.log
cmake --build build -j "$(nproc)" > build.log
gcc -O2 -I"$H/driver/include" -c "$here/in-linux/gpu-direct.c" -o gpu-direct.o
for p in add four; do
  clang -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_70 -O2 -S -I"$here" "$here/$p.cu" -o $p.ptx
  { printf PTX1; cat $p.ptx; printf '\0'; } > $p.bin
  clang -x cuda --cuda-host-only -nocudainc -nocudalib -O1 -I"$here" -Xclang -fcuda-include-gpubinary -Xclang $p.bin -c "$here/$p.cu" -o $p.o
  g++ -static $p.o gpu-direct.o -Wl,--start-group build/libdriver.a build/libentrypoint.a build/cuda-sim/libptxsim.a \
    build/gpgpu-sim/libgpgpusim.a build/intersim2/libintersim.a -Wl,--end-group -lz -lpthread -o "$here/in-linux/$p"
done

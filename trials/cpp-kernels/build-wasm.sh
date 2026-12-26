#!/bin/sh
# build-wasm.sh FILE.cu: builds a lesson's own program ahead of time, for a page without Linux.
# PTX by Clang; the CPU part by Emscripten's Clang for WebAssembly; out: page/FILE.js and page/FILE.wasm.
set -e
export EM_CONFIG=/home/user/emsdk/.emscripten
here=$(cd "$(dirname "$0")" && pwd); src=$1; base=$(basename "${src%.cu}"); w=$(mktemp -d)
clang -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_70 -O2 -S -I"$here" "$src" -o "$w/$base.ptx" 2>/dev/null
{ printf PTX1; cat "$w/$base.ptx"; printf '\0'; } > "$w/$base.bin"
em=/home/user/emsdk/upstream; sysroot=$em/emscripten/cache/sysroot
"$em/bin/clang" --target=wasm32-unknown-emscripten -x cuda --cuda-host-only -nocudainc -nocudalib \
  --sysroot="$sysroot" -D__EMSCRIPTEN__ -O2 -I"$here" -Xclang -fcuda-include-gpubinary -Xclang "$w/$base.bin" -c "$src" -o "$w/$base.o"
"$em/emscripten/emcc" -O2 "$w/$base.o" "$here/gpu-host.c" -o "$here/page/$base.js" -sMODULARIZE -sEXPORT_ES6 -sEXPORT_NAME=makeProgram -sASYNCIFY \
  -sINVOKE_RUN=0 -sEXPORTED_RUNTIME_METHODS=ccall -sEXPORTED_FUNCTIONS=_main '-sDEFAULT_LIBRARY_FUNCS_TO_INCLUDE=$stringToNewUTF8' -sEXIT_RUNTIME=1 -sENVIRONMENT=web,worker -sALLOW_MEMORY_GROWTH
ls -l "$here/page/$base.js" "$here/page/$base.wasm"

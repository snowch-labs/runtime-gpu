#!/usr/bin/env bash
# Patch 0004 check: does GPGPU-Sim's AccelWattch target get the x86 SSE
# options (-msse2, -mfpmath=sse)?
#
#   tests/sim-units/accelwattch-flags.sh GPGPUSIM_TREE {emscripten|native}
#
# Configures src/accelwattch/ of the tree on its own (GPGPU-Sim's top-level
# CMakeLists.txt needs a CUDA toolkit), with emcmake for "emscripten" (emcmake
# must be on PATH) or the host compiler for "native", and prints the number of
# AccelWattch compile commands and how many hold an SSE option. Nothing is
# compiled.
set -euo pipefail
TREE=$(cd "$1" && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir "$TMP/src"
cat >"$TMP/src/CMakeLists.txt" <<CMAKE
cmake_minimum_required(VERSION 3.17)
project(accelwattch-flags LANGUAGES C CXX)
add_subdirectory("$TREE/src/accelwattch" accelwattch)
CMAKE
case $2 in
  emscripten) configure=(emcmake cmake) ;;
  native) configure=(cmake) ;;
  *) echo "usage: $0 GPGPUSIM_TREE {emscripten|native}" >&2; exit 2 ;;
esac
"${configure[@]}" -S "$TMP/src" -B "$TMP/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON >/dev/null
commands=$(grep -c '"command"' "$TMP/build/compile_commands.json" || true)
sse=$(grep '"command"' "$TMP/build/compile_commands.json" | grep -cE -- '-msse2|-mfpmath=sse' || true)
echo "accelwattch compile commands: $commands, with SSE options: $sse"

#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Builds the runtime from the pinned archives of sources.json.
#
#   runtime/build.sh [PART...]
#
# Parts: gpgpu-sim, libm, nvptx, python-packages, and pages, which puts the
# built files together in out/runtime. Without a PART: all, in this order. The work
# goes to build/ (or $BUILD), the archives to downloads/ (or $DOWNLOADS).
# README.md says what is needed and how long it takes.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/.." && pwd)
B=${BUILD:-$ROOT/build}; mkdir -p "$B"; B=$(cd "$B" && pwd)
O=${OUT:-$ROOT/out}
"$HERE/tools/check-tools.sh"
[ $# -gt 0 ] || set -- gpgpu-sim libm nvptx python-packages pages
for part; do
  echo "== $part"
  case $part in
    gpgpu-sim|python-packages) EMSDK_DIR=${EMSDK_3:-$B/emsdk-3.1.58} "$HERE/recipes/$part/build.sh" "$B/$part" ;;
    nvptx) EMSDK_DIR=${EMSDK_4:-$B/emsdk-4.0.20} "$HERE/recipes/$part/build.sh" "$B/$part" ;;
    libm) "$HERE/recipes/$part/build.sh" "$B/$part" ;;
    pages) "$HERE/tools/pages.sh" "$B" "$O/runtime" ;;
    *) echo "no part $part" >&2; exit 2 ;;
  esac
done

#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Builds the runtime from the pinned archives of sources.json.
#
#   runtime/build.sh [PART...]
#   runtime/build.sh where      print the folders it would use, and build nothing
#
# Parts: gpgpu-sim, libm, nvptx, python-packages, and pages, which puts the
# built files together in out/runtime. Without a PART: all, in this order. One more part,
# gpgpu-sim-linux, is built only when it is named: the simulator as a library for x86-64
# Linux. No release of this repository holds it. The work
# goes to build/ (or $BUILD), the archives to downloads/ (or $DOWNLOADS).
# README.md says what is needed and how long it takes.
set -euo pipefail
umask 022
HERE=$(cd "$(dirname "$0")" && pwd -P); ROOT=$(dirname "$HERE")
# Plain paths only: no "..", no links, no spaces.
plain() { mkdir -p "$1"; (cd "$1" && pwd -P); }
B=$(plain "${BUILD:-$ROOT/build}"); O=$(plain "${OUT:-$ROOT/out}")
case $B in *[!A-Za-z0-9/._+~@-]*) echo "the build folder's path has a character that the build cannot take: $B" >&2; exit 1;; esac
if [ "${1:-}" = where ]; then printf 'build %s\nout %s\n' "$B" "$O"; exit; fi
"$HERE/tools/check-tools.sh"
[ $# -gt 0 ] || set -- gpgpu-sim libm nvptx python-packages pages
for part; do
  echo "== $part"
  case $part in
    gpgpu-sim|python-packages) EMSDK_DIR=${EMSDK_3:-$B/emsdk-3.1.58} "$HERE/recipes/$part/build.sh" "$B/$part" ;;
    nvptx) EMSDK_DIR=${EMSDK_4:-$B/emsdk-4.0.20} "$HERE/recipes/$part/build.sh" "$B/$part" ;;
    gpgpu-sim-linux) "$HERE/recipes/$part/build.sh" "$B/$part" ;;
    libm) "$HERE/recipes/$part/build.sh" "$B/$part" ;;
    pages) "$HERE/tools/pages.sh" "$B" "$O/runtime" ;;
    *) echo "no part $part" >&2; exit 2 ;;
  esac
done

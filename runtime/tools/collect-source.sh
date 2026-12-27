#!/bin/bash
# SPDX-License-Identifier: MIT
# Collects the complete corresponding source for the files in out/runtime into out/source: the
# pinned archives, the lists of files taken out, this repository at the current commit with the
# parsers that Bison and Flex wrote, the lists of what is linked into each program, and BUILD.md.
# It also checks the licence texts in git against the archives. Run after build.sh, on a clean commit.
#
#   collect-source.sh own   only this project's own files, for tests. Not a release.
set -euo pipefail
umask 022   # the source archive holds file modes
HERE=$(cd "$(dirname "$0")/.." && pwd); ROOT=$(dirname "$HERE")
B=${BUILD:-$ROOT/build}; OUT=${OUT:-$ROOT/out}
S=$OUT/source; own=${1:-}
[ -z "$own" ] || [ "$own" = own ] || { echo "usage: collect-source.sh [own]" >&2; exit 1; }
if [ -n "$(git -C "$ROOT" status --porcelain -- .)" ]; then echo "commit first" >&2; exit 1; fi
rm -rf "$S"; mkdir -p "$S"

if [ -z "$own" ]; then
  # Archives, each checked against its pin. Hard links save space here.
  archives=$("$HERE/tools/source.sh" all)
  while read -r file; do ln "$file" "$S/" 2>/dev/null || cp "$file" "$S/"; done <<<"$archives"
  # The licence texts in git are the archives' own.
  python3 -I "$ROOT/tools/licences.py" check "$S"
fi
# What was taken out of an archive, as files of their own.
for name in gpgpu-sim numba; do
  python3 -I "$HERE/tools/cut_down.py" list "$("$HERE/tools/source.sh" $name "$([ $name = numba ] && echo 0.68.1 || echo 'commit c3eeb6d')")" >"$S/$name-files-removed.txt"
done
# Git gives the group the right to write, and tar keeps that only when it runs as root. So say the modes here.
T=$(mktemp -d); (cd "$ROOT" && git -c tar.umask=022 archive --prefix=runtime-gpu/ HEAD .) | tar xf - -C "$T"
mkdir -p "$T/runtime-gpu/runtime/generated"
cp -r "$B"/gpgpu-sim/out/record/parsers/* "$T/runtime-gpu/runtime/generated/"
# Of the library for Linux: its own copies of the parsers, the link map and the versions of Debian's packages.
mkdir -p "$T/runtime-gpu/runtime/generated-linux"
cp -r "$B"/gpgpu-sim-linux/out/record/{parsers,libsimulated-gpu.map,packages.txt} "$T/runtime-gpu/runtime/generated-linux/"
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@1704067200 -C "$T" -cf - runtime-gpu | gzip -n9 >"$S/runtime-gpu-source.tar.gz"
rm -rf "$T"
python3 -I "$HERE/tools/linked.py" "$B" >"$S/linked-objects.txt"
node "$HERE/tools/build-md.mjs" "$HERE/sources.json" "$S"
du -sch --apparent-size "$S" | tail -1

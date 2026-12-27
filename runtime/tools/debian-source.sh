#!/bin/bash
# SPDX-License-Identifier: MIT
# debian-source.sh ARCHIVE OUT: makes gcc-and-glibc-debian-source.tar, Debian's own source of the GCC
# and the glibc that have pieces in the library for Linux. ARCHIVE is complete-corresponding-source.tar.gz
# of a release of runtime-linux, which holds the six files. They keep Debian's names here, so that
# dpkg-source can unpack them. The same input gives the same bytes. source.sh checks both by SHA-256.
set -euo pipefail
archive=$(realpath "$1"); mkdir -p "$(dirname "$2")"; out=$(realpath "$2")
umask 022
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
top=gcc-and-glibc-debian-source; mkdir "$T/$top"
tar xzf "$archive" -C "$T/$top" --no-same-owner --wildcards --transform='s|.*/||' '*/gcc-12_12.2.0*' '*/glibc_2.36*'
# What Debian's maintainers signed, with the hashes in the signed files.
cat >"$T/want" <<'W'
3aed0b189189c744dc9f4b74798a51d3e512ea85e492568db788a927c88e20ba  gcc-12_12.2.0-14+deb12u1.dsc
59f7f7763a0c355e3f27ff9e7ac80d06382b29939361a87e7b139226bfe7402e  gcc-12_12.2.0-14+deb12u1.debian.tar.xz
b8298be16aeeb96a889c6afed0a8e2241b47452e89cc81fe65ea849d5c740fcb  gcc-12_12.2.0.orig.tar.gz
9990603d1c3cb9c732d6a78d47f01311cf6b874db1bb859f74744ab8033a6500  glibc_2.36-9+deb12u15.dsc
d1c14cfb165f1c81f5adf11a8bc49f51362ca476ff411f7569401c57e0677ed1  glibc_2.36-9+deb12u15.debian.tar.xz
a543c02070d46ccaf866957efd13f10c924daa74c86a90a0254db09a92a708ee  glibc_2.36.orig.tar.xz
W
(cd "$T/$top" && sha256sum -c --quiet "$T/want" && [ "$(ls | wc -l)" = 6 ])
chmod 644 "$T/$top"/*
tar --format=ustar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -C "$T" -cf "$out" "$top"

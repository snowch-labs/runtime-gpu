#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Reproducible build of the Python packages of the runtime.
#
#   runtime/recipes/python-packages/build.sh WORKDIR
#
# Outputs in WORKDIR/out:
#   numba-0.68.1-cp312-cp312-pyodide_2024_0_wasm32.whl
#                    Pyodide build of Numba 0.68.1, from the pinned archive
#                    without NVIDIA's numba/cuda/cuda_fp16.h and cuda_fp16.hpp;
#   llvmlite-ir.zip  the 13 files of llvmlite 0.50.0 that the runtime uses.
#
# Every input is pinned and checked before use: the archives by SHA-256
# (../../sources.json), the Pyodide cross-build environment by SHA-256, emsdk
# by commit and the Emscripten install by tree hash (../inputs.sh), the build
# tools by --require-hashes (build-tools.txt), setuptools in the isolated build
# environment by build-constraints.txt (and the wheel's Generator line). The
# archives are then rewritten by normalize_zip.py, which fixes file order,
# timestamps, attributes and compression, so the build time, the umask and
# the work directory do not reach the output bytes.
#
# EMSDK_DIR may name an existing emsdk directory to install into (it is
# checked against the same pins); the default is WORKDIR/emsdk-3.1.58.
# Network: PyPI (files.pythonhosted.org), GitHub, and uv's CPython download.
set -euo pipefail

XBUILDENV_URL=https://github.com/pyodide/pyodide/releases/download/0.27.7/xbuildenv-0.27.7.tar.gz
XBUILDENV_HASH=dec5c6945b398076f3d31b79ec285e83491257fafe32b05912bd1bc40051c8a8
PYTHON=cpython-3.12.13-linux-x86_64-gnu   # uv-managed, python-build-standalone 20260718
PYTHON_VERSION=3.12.13
ZLIB_VERSION=1.3.2                        # zlib of that CPython; normalize_zip.py checks it
EMSDK_REPO=https://github.com/emscripten-core/emsdk
EMSDK_COMMIT=5ae2b4675db7bf3f066f9b2c74f6e45837e2c0dd   # emsdk tag 7.0.5
EMSCRIPTEN=3.1.58          # ABI of Pyodide 0.27.7
EMSCRIPTEN_TREE=7d84867705d7ad67f741009af0e2f56dec750774dc85bc550990773168f571ea
NUMBA_WHEEL=numba-0.68.1-cp312-cp312-pyodide_2024_0_wasm32.whl

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mkdir -p "$1" && cd "$1" && pwd)
EMSDK_DIR=${EMSDK_DIR:-$WORK/emsdk-$EMSCRIPTEN}
cd "$WORK"
# shellcheck source=../inputs.sh
source "$HERE/../inputs.sh"

# 1. Sources, checked before anything reads them.
numba=$(archive numba 0.68.1)
llvmlite=$(archive llvmlite 0.50.0)
xbuildenv=${DOWNLOADS:-$HERE/../../../downloads}/${XBUILDENV_URL##*/}
"$HERE/../../tools/fetch.sh" "$xbuildenv" "$XBUILDENV_HASH" "$XBUILDENV_URL"
xbuildenv=$(realpath "$xbuildenv")

# 2. Toolchain: emsdk and Emscripten (../inputs.sh), the pinned CPython, and
#    the build tools from build-tools.txt.
emsdk_install "$EMSDK_DIR" "$EMSCRIPTEN" "$EMSCRIPTEN_TREE"
uv python install "$PYTHON"
rm -rf tools
uv venv -q --python "$PYTHON" --managed-python tools
TOOLS_PY="$WORK/tools/bin/python"
"$TOOLS_PY" -I -c 'import sys, zlib
want_python, want_zlib = sys.argv[1:]
got = "%d.%d.%d" % sys.version_info[:3]
if (got, zlib.ZLIB_RUNTIME_VERSION) != (want_python, want_zlib):
    sys.exit(f"error: Python {got} with zlib {zlib.ZLIB_RUNTIME_VERSION}, expected {want_python} with {want_zlib}")' \
  "$PYTHON_VERSION" "$ZLIB_VERSION"
uv pip install -q --python "$TOOLS_PY" --require-hashes --no-deps --only-binary :all: \
  -r "$HERE/build-tools.txt"

# 3. Numba: a Pyodide build of the sdist. SOURCE_DATE_EPOCH and the umask
#    only make the intermediate wheel steadier; normalize_zip.py fixes both.
rm -rf numba-0.68.1 out
mkdir out
unpack "$numba" numba-0.68.1
(
  # shellcheck disable=SC1091
  source "$EMSDK_DIR/emsdk_env.sh" >/dev/null 2>&1
  export PATH="$WORK/tools/bin:$PATH" SOURCE_DATE_EPOCH=315532800 \
         PIP_CONSTRAINT="$HERE/build-constraints.txt" \
         PIP_NO_CACHE_DIR=1 NUMBA_DISABLE_OPENMP=1 NUMBA_DISABLE_TBB=1
  umask 022
  cd numba-0.68.1
  pyodide xbuildenv install --url "file://$xbuildenv"
  pyodide build .
)
built="numba-0.68.1/dist/$NUMBA_WHEEL"
generator=$("$TOOLS_PY" -I -c 'import sys, zipfile
print(zipfile.ZipFile(sys.argv[1]).read("numba-0.68.1.dist-info/WHEEL").decode().splitlines()[1])' "$built")
want_generator="Generator: $(sed -n 's/^setuptools==\([^ ]*\).*/setuptools (\1)/p' "$HERE/build-constraints.txt")"
if [ "$generator" != "$want_generator" ]; then
  echo "error: $built was made by '$generator', expected '$want_generator'" >&2
  exit 1
fi

# 4. Write both archives deterministically. normalize_zip.py stops if one of
#    NVIDIA's headers is in the wheel.
"$TOOLS_PY" -I "$HERE/normalize_zip.py" wheel "$built" "out/$NUMBA_WHEEL"
"$TOOLS_PY" -I "$HERE/normalize_zip.py" llvmlite "$llvmlite" out/llvmlite-ir.zip
(cd out && sha256sum "$NUMBA_WHEEL" llvmlite-ir.zip)

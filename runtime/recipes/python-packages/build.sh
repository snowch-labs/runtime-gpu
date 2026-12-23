#!/usr/bin/env bash
# Reproducible build of the prebuilt Python inputs of the runtime.
#
#   recipes/python-packages/build.sh WORKDIR
#
# Outputs in WORKDIR/out:
#   numba-0.68.1-cp312-cp312-pyodide_2024_0_wasm32.whl
#                    Pyodide build of the Numba 0.68.1 sdist, without NVIDIA's
#                    numba/cuda/cuda_fp16.h and cuda_fp16.hpp;
#   llvmlite-ir.zip  the 13 llvmlite 0.50.0 files the runtime uses, from the
#                    llvmlite sdist.
#
# Every input is pinned and checked before use: the two sdists and the
# Pyodide cross-build environment by sha256, emsdk by commit and the
# Emscripten install by tree hash (../inputs.sh), the build tools by
# --require-hashes (build-tools.txt), setuptools in the isolated build
# environment by build-constraints.txt (and the wheel's Generator line). The
# archives are then rewritten by normalize_zip.py, which fixes file order,
# timestamps, attributes and compression, so the build time, the umask and
# the work directory do not reach the output bytes.
#
# EMSDK_DIR may name an existing emsdk directory to install into (it is
# checked against the same pins); the default is WORKDIR/emsdk-3.1.58.
# XBUILDENV_DIR may name an empty or new directory, outside WORKDIR, for the
# cross-build environment (extracted from the checked tarball, with its host
# NumPy and SciPy, about 220 MB); the default is inside the Numba source tree.
# Network: PyPI (files.pythonhosted.org), GitHub, and uv's CPython download.
set -euo pipefail

NUMBA_SDIST_URL=https://files.pythonhosted.org/packages/0f/a4/a60b14d955b898ce00d815dfe14435ae3b30c1dd2587aa0a172e92310cf8/numba-0.68.1.tar.gz
NUMBA_SDIST_HASH=9de461812470173a14eeb7e0bbd27c897dffe835402a33861166842fc5f6ea57
LLVMLITE_SDIST_URL=https://files.pythonhosted.org/packages/11/c5/907cec40688a34eb489cded74d555e1ee4af8cf49d83e03dba2c2d4cfe27/llvmlite-0.50.0.tar.gz
LLVMLITE_SDIST_HASH=f2a2cd6ec9ffcc1b7147dea0d7a49efebf17a2b434e0c2844fe175999d571eb4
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

# expect_sha256 FILE SHA256: stop unless FILE has the pinned content.
expect_sha256() {
  local got
  got=$(sha256sum "$1" | cut -c1-64)
  if [ "$got" != "$2" ]; then
    echo "error: $1 has sha256 $got, expected the pinned $2" >&2
    exit 1
  fi
}

# 1. Sources, checked before anything reads them.
mkdir -p dl
for pin in "$NUMBA_SDIST_URL $NUMBA_SDIST_HASH" "$LLVMLITE_SDIST_URL $LLVMLITE_SDIST_HASH" \
           "$XBUILDENV_URL $XBUILDENV_HASH"; do
  read -r url sha <<<"$pin"
  file="dl/${url##*/}"
  [ -f "$file" ] || { curl -fsSL --retry 3 -o "$file.part" "$url" && mv "$file.part" "$file"; }
  expect_sha256 "$file" "$sha"
done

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
tar --no-same-owner -xzf dl/numba-0.68.1.tar.gz
(
  # shellcheck disable=SC1091
  source "$EMSDK_DIR/emsdk_env.sh" >/dev/null 2>&1
  export PATH="$WORK/tools/bin:$PATH" SOURCE_DATE_EPOCH=315532800 \
         PIP_CONSTRAINT="$HERE/build-constraints.txt" \
         PIP_NO_CACHE_DIR=1 NUMBA_DISABLE_OPENMP=1 NUMBA_DISABLE_TBB=1
  umask 022
  cd numba-0.68.1
  if [ -n "${XBUILDENV_DIR:-}" ]; then
    mkdir -p "$XBUILDENV_DIR"
    ln -s "$XBUILDENV_DIR" .pyodide-xbuildenv-0.27.3   # where pyodide-build looks
  fi
  pyodide xbuildenv install --url "file://$WORK/dl/xbuildenv-0.27.7.tar.gz"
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

# 4. Remove NVIDIA's headers by path (skipped by offset, never decompressed),
#    then write both archives deterministically.
"$TOOLS_PY" -I "$HERE/remove_nvidia_headers.py" "$built" "numba-0.68.1/dist/stripped.whl"
"$TOOLS_PY" -I "$HERE/normalize_zip.py" wheel "numba-0.68.1/dist/stripped.whl" "out/$NUMBA_WHEEL"
"$TOOLS_PY" -I "$HERE/normalize_zip.py" llvmlite dl/llvmlite-0.50.0.tar.gz out/llvmlite-ir.zip
(cd out && sha256sum "$NUMBA_WHEEL" llvmlite-ir.zip)

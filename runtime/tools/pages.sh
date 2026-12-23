#!/bin/bash
# SPDX-License-Identifier: MIT
# pages.sh BUILD OUT: puts the served files together in OUT, from what runtime/build.sh made in BUILD.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
B=$(cd "$1" && pwd); mkdir -p "$2"; O=$(cd "$2" && pwd)
D=${DOWNLOADS:-$HERE/../../downloads}
# esbuild, fflate and Pyodide, each checked against package-lock.json. No install script runs.
npm ci --prefix "$HERE" --ignore-scripts --no-audit --no-fund --silent
numpy=numpy-2.0.2-cp312-cp312-pyodide_2024_0_wasm32.whl
"$HERE/fetch.sh" "$D/$numpy" ebb61241d962b98b21597d7ce43b67668a6d5bab3acec4fbe958657320d7cd08 "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/$numpy"
node "$HERE/pages.mjs" "$B" "$D/$numpy" "$O"

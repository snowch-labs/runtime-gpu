# Input checks shared by the recipes (sourced, not run). Each recipe pins
# what it fetches and calls these before compiling anything, so a build from
# an input other than the pinned one stops instead of producing other bytes.
# The same values are recorded in manifest.json; tests/manifest.test.mjs
# checks that the two agree.

# expect_head DIR COMMIT: stop unless the git checkout in DIR is at COMMIT.
expect_head() {
  local got
  got=$(git -C "$1" rev-parse HEAD)
  if [ "$got" != "$2" ]; then
    echo "error: $1 is at $got, expected the pinned $2" >&2
    exit 1
  fi
}

# tree_sha256 DIR PATH...: one sha256 over the files and symlinks under the
# PATHs (relative to DIR), skipping Emscripten's build cache and Python
# bytecode, which the build itself writes there.
tree_sha256() {
  local dir=$1; shift
  (cd "$dir" && {
    find "$@" \( -path upstream/emscripten/cache -o -name __pycache__ \) -prune -o -type f -print0 |
      LC_ALL=C sort -z | xargs -0 sha256sum
    find "$@" \( -path upstream/emscripten/cache -o -name __pycache__ \) -prune -o -type l -printf '%p -> %l\n' |
      LC_ALL=C sort
  } | sha256sum | cut -c1-64)
}

# expect_tree DIR SHA256 PATH...: stop unless tree_sha256 DIR PATH... is SHA256.
expect_tree() {
  local dir=$1 want=$2 got; shift 2
  got=$(tree_sha256 "$dir" "$@")
  if [ "$got" != "$want" ]; then
    echo "error: files under $dir ($*) hash to $got, expected the pinned $want." >&2
    echo "       Use a new work directory if this one was made by another recipe version." >&2
    echo "       Emscripten toolchain pins are for emsdk's Linux x86_64 binaries; another" >&2
    echo "       host platform installs other binaries and needs its own verified pin." >&2
    exit 1
  fi
}

# emsdk_install DIR VERSION TREE_SHA256: emsdk at EMSDK_COMMIT in DIR, with
# Emscripten VERSION installed and activated. Stops unless the emsdk commit is
# the pin and the installed toolchain (Emscripten, its LLVM and binaryen, and
# emsdk's Node.js) has the pinned content. emsdk itself does not check the
# archives it downloads.
emsdk_install() {
  local dir=$1 version=$2 tree=$3
  [ -d "$dir/.git" ] || git init -q "$dir"
  git -C "$dir" fetch -q --depth 1 "$EMSDK_REPO" "$EMSDK_COMMIT"
  git -C "$dir" -c advice.detachedHead=false checkout -q --force FETCH_HEAD
  expect_head "$dir" "$EMSDK_COMMIT"
  "$dir/emsdk" install "$version" >/dev/null
  "$dir/emsdk" activate "$version" >/dev/null
  expect_tree "$dir" "$tree" upstream node
}

# archive NAME VERSION: print the path of a source archive of ../sources.json,
# after fetching it or making it again. Every archive is checked by SHA-256.
archive() { "$(dirname "${BASH_SOURCE[0]}")/../tools/source.sh" "$1" "$2"; }

# unpack ARCHIVE DIR [PATH...]: put an archive, without its top folder, into a
# new folder. With PATHs, only those files and folders of it.
unpack() {
  local file=$1 dir=$2 top paths=(); shift 2
  # tar stops early here, so its complaint about the closed pipe is not an error.
  top=$(tar tf "$file" 2>/dev/null | head -1 || true); top=${top%%/*}
  for path; do paths+=("$top/$path"); done
  rm -rf "$dir"; mkdir -p "$dir"
  tar xf "$file" --no-same-owner -C "$dir" --strip-components=1 "${paths[@]}"
}

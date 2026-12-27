#!/bin/bash
# SPDX-License-Identifier: MIT
# source.sh NAME VERSION: prints the path of one archive of ../sources.json, and
# fetches it first when it is not there. Archives go to downloads/ (or $DOWNLOADS).
# source.sh all: every archive.
# An archive with files taken out is also on this project's release. When it is not in
# the folder, cut_down.py makes it again from the original. Its SHA-256 is pinned too.
# debian-source.sh does the same for the source of GCC and glibc.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
D=${DOWNLOADS:-$ROOT/downloads}; mkdir -p "$D"; D=$(cd "$D" && pwd)
rows() {
  node -e '
const {sources} = JSON.parse(require("fs").readFileSync(process.argv[1])), [, , name, version] = process.argv;
const found = sources.filter(s => name === "all" || s.name === name && s.version.split(",")[0] === version);
if (!found.length) { console.error("no archive " + name + " " + version + " in sources.json"); process.exit(1); }
for (const s of found) console.log([s.sha256, s.file, s.url, ...(s.made ?? [])].join("\t"));' "$HERE/../sources.json" "$@"
}
list=$(rows "$@")
while IFS=$'\t' read -r sum file url made from pin; do
  if [ -z "$made" ]; then "$HERE/fetch.sh" "$D/$file" "$sum" "$url"
  elif ! "$HERE/fetch.sh" "$D/$file" "$sum" 2>/dev/null; then
    echo "making $file" >&2
    if [ -n "$from" ]; then
      "$HERE/fetch.sh" "$D/$made-original.part.tar.gz" "$pin" "$from"
      if [ "$made" = debian ]; then "$HERE/debian-source.sh" "$D/$made-original.part.tar.gz" "$D/$file" >&2
      else python3 -I "$HERE/cut_down.py" "$made" "$D/$made-original.part.tar.gz" "$D/$file" >&2; fi
      rm "$D/$made-original.part.tar.gz"
    else python3 -I "$HERE/cut_down.py" "$made" "$D/$file" >&2; fi
    "$HERE/fetch.sh" "$D/$file" "$sum" || { echo "$file is not the pinned file" >&2; exit 1; }
  fi
  echo "$D/$file"
done <<<"$list"

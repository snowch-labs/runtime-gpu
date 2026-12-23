#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Write the prebuilt Python inputs as deterministic ZIP archives.

    python3 -I normalize_zip.py wheel IN.whl OUT.whl
    python3 -I normalize_zip.py llvmlite LLVMLITE_SDIST.tar.gz OUT.zip

Both archives depend only on the bytes of their members, never on when,
where or by whom they were built:

- file order: sorted by UTF-8 name; in a wheel the .dist-info/ entries come
  last and RECORD is the very last entry (as `wheel pack` orders them);
- timestamps: every entry 1980-01-01 00:00:00, the earliest ZIP date;
- attributes: Unix (create_system 3), mode 0644, or 0755 for entries that
  had any execute bit in the input; no extra fields, comments or data
  descriptors; UTF-8 flag only for non-ASCII names;
- compression: deflate at level 9 with zlib ZLIB_VERSION below (the zlib of
  the pinned CPython). Another zlib may compress differently, so the script
  stops unless it runs with that one.

`wheel` rewrites the Numba wheel after remove_nvidia_headers.py: every entry
keeps its content, and RECORD is checked against the result. It does not
open NVIDIA's headers; it stops if they are still in the input.

`llvmlite` takes MEMBERS (below) from the llvmlite sdist, unchanged, and
stores them under llvmlite/. MEMBERS is the set the runtime needs
(recipes/python-packages/README.md explains each one); any other member
count, or a member missing from the sdist, stops the script.
"""
import base64
import hashlib
import sys
import tarfile
import zipfile
import zlib

ZLIB_VERSION = "1.3.2"
LEVEL = 9
DATE_TIME = (1980, 1, 1, 0, 0, 0)
NVIDIA_HEADERS = ("numba/cuda/cuda_fp16.h", "numba/cuda/cuda_fp16.hpp")
LLVMLITE_TOP = "llvmlite-0.50.0/"
MEMBERS = (  # path in the sdist (under LLVMLITE_TOP) -> path in the zip
    ("LICENSE", "llvmlite/LICENSE"),
    ("llvmlite/__init__.py", "llvmlite/__init__.py"),
    ("llvmlite/_version.py", "llvmlite/_version.py"),
    ("llvmlite/ir/__init__.py", "llvmlite/ir/__init__.py"),
    ("llvmlite/ir/_utils.py", "llvmlite/ir/_utils.py"),
    ("llvmlite/ir/builder.py", "llvmlite/ir/builder.py"),
    ("llvmlite/ir/context.py", "llvmlite/ir/context.py"),
    ("llvmlite/ir/instructions.py", "llvmlite/ir/instructions.py"),
    ("llvmlite/ir/module.py", "llvmlite/ir/module.py"),
    ("llvmlite/ir/transforms.py", "llvmlite/ir/transforms.py"),
    ("llvmlite/ir/types.py", "llvmlite/ir/types.py"),
    ("llvmlite/ir/values.py", "llvmlite/ir/values.py"),
    ("llvmlite/utils.py", "llvmlite/utils.py"),
)


def check_zlib():
    if zlib.ZLIB_RUNTIME_VERSION != ZLIB_VERSION:
        sys.exit(f"zlib {zlib.ZLIB_RUNTIME_VERSION} found, {ZLIB_VERSION} pinned: "
                 "run with the pinned CPython (recipes/python-packages/build.sh)")


def wheel_order(name):
    top = name.split("/", 1)[0]
    in_dist_info = top.endswith(".dist-info")
    return (in_dist_info, in_dist_info and name == f"{top}/RECORD", name.encode())


def write(target, entries):
    """entries: (name, bytes, executable) in archive order."""
    with zipfile.ZipFile(target, "w") as out:
        for name, data, executable in entries:
            info = zipfile.ZipInfo(name, DATE_TIME)
            info.create_system = 3
            info.external_attr = (0o100755 if executable else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            out.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=LEVEL)
    with zipfile.ZipFile(target) as result:
        if result.testzip() is not None:
            sys.exit(f"{target}: corrupt entry {result.testzip()}")
        if [(e.filename, result.read(e)) for e in result.infolist()] != [(n, d) for n, d, _ in entries]:
            sys.exit(f"{target}: entries differ from what was written")


def record_digest(data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
    return "sha256=" + digest.rstrip(b"=").decode()


def wheel(source, target):
    archive = zipfile.ZipFile(source)
    infos = archive.infolist()
    names = [e.filename for e in infos]
    if len(set(names)) != len(names):
        sys.exit(f"{source}: duplicate entries")
    if any(name in NVIDIA_HEADERS for name in names):
        sys.exit(f"{source}: still holds NVIDIA's headers; run remove_nvidia_headers.py first")
    if any(e.is_dir() for e in infos):
        sys.exit(f"{source}: directory entries are not expected in a wheel")
    records = [n for n in names if n.endswith(".dist-info/RECORD") and n.count("/") == 1]
    if len(records) != 1:
        sys.exit(f"{source}: expected one .dist-info/RECORD")
    entries = [(e.filename, archive.read(e), bool((e.external_attr >> 16) & 0o111))
               for e in sorted(infos, key=lambda e: wheel_order(e.filename))]
    write(target, entries)

    content = dict((n, d) for n, d, _ in entries)
    listed = set()
    for line in content[records[0]].decode().splitlines():
        path, digest, size = line.rsplit(",", 2)
        listed.add(path)
        if path == records[0]:
            continue
        data = content.get(path)
        if data is None or digest != record_digest(data) or int(size) != len(data):
            sys.exit(f"{target}: RECORD entry for {path} does not match")
    if listed != set(content):
        sys.exit(f"{target}: RECORD and archive list different files")
    print(f"{target}: {len(entries)} entries, RECORD checked")


def llvmlite(source, target):
    with tarfile.open(source, "r:gz") as sdist:
        found = {}
        for member in sdist.getmembers():
            if member.name.startswith(LLVMLITE_TOP):
                found[member.name[len(LLVMLITE_TOP):]] = member
        entries = []
        for path, name in MEMBERS:
            member = found.get(path)
            if member is None or not member.isfile():
                sys.exit(f"{source}: no file {LLVMLITE_TOP}{path}")
            entries.append((name, sdist.extractfile(member).read(), False))
    entries.sort(key=lambda entry: entry[0].encode())
    write(target, entries)
    print(f"{target}: {len(entries)} members")


if __name__ == "__main__":
    commands = {"wheel": wheel, "llvmlite": llvmlite}
    if len(sys.argv) != 4 or sys.argv[1] not in commands:
        sys.exit(__doc__.split("\n\n")[1])
    check_zlib()
    commands[sys.argv[1]](sys.argv[2], sys.argv[3])

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Remove NVIDIA's CUDA half-precision headers from the Numba wheel.

    python3 -I recipes/python-packages/remove_nvidia_headers.py IN.whl OUT.whl

Numba 0.68.1 vendors numba/cuda/cuda_fp16.h and cuda_fp16.hpp from the CUDA
Toolkit (under NVIDIA's licence). Numba reads them only when NVRTC compiles
CUDA C++ for linking; the lab has no NVRTC and links no CUDA C++, so the
runtime never uses them.

The output wheel holds every other entry of the input byte for byte (same
order, compressed data, timestamps and attributes) and a RECORD without the
two files' lines, stored uncompressed. Nothing is recompressed, so the
output depends only on the input. The script then checks the result: every
kept entry decompresses to the input's bytes and every RECORD hash matches.
"""
import base64
import hashlib
import struct
import sys
import zipfile
import zlib

REMOVED = ("numba/cuda/cuda_fp16.h", "numba/cuda/cuda_fp16.hpp")
LOCAL, CENTRAL, END = b"PK\x03\x04", b"PK\x01\x02", b"PK\x05\x06"


def record_digest(data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
    return "sha256=" + digest.rstrip(b"=").decode()


def main(source, target):
    raw = open(source, "rb").read()
    archive = zipfile.ZipFile(source)
    entries = archive.infolist()
    names = [e.filename for e in entries]
    for name in REMOVED:
        if names.count(name) != 1:
            sys.exit(f"{source}: expected one {name}")
    records = [n for n in names if n.endswith(".dist-info/RECORD")]
    if len(records) != 1:
        sys.exit(f"{source}: expected one .dist-info/RECORD")
    if any(e.flag_bits & 0x01 for e in entries) or len(entries) >= 0xFFFF:
        sys.exit(f"{source}: encrypted or ZIP64 archives are not handled")

    # Each entry's local header and data run up to the next entry's header
    # (or the central directory); check that before copying them.
    starts = sorted(e.header_offset for e in entries)
    central_start = raw.rindex(END)
    central_start = struct.unpack("<I", raw[central_start + 16:central_start + 20])[0]
    if starts[0] != 0:
        sys.exit(f"{source}: data before the first entry")
    span = dict(zip(starts, starts[1:] + [central_start]))

    old_record = archive.read(records[0]).decode()
    lines = old_record.splitlines(keepends=True)
    kept_lines = [l for l in lines if l.split(",", 1)[0] not in REMOVED]
    if len(lines) - len(kept_lines) != len(REMOVED):
        sys.exit(f"{source}: RECORD does not list each removed file once")
    record = "".join(kept_lines).encode()

    body, directory, count = bytearray(), bytearray(), 0
    for e in entries:
        if e.filename in REMOVED:
            continue
        name = e.filename.encode("utf-8" if e.flag_bits & 0x800 else "cp437")
        offset = len(body)
        if e.filename == records[0]:
            flags, method, crc = e.flag_bits & 0x800, zipfile.ZIP_STORED, zlib.crc32(record)
            size = csize = len(record)
            dos_time = (e.date_time[3] << 11) | (e.date_time[4] << 5) | (e.date_time[5] // 2)
            dos_date = ((e.date_time[0] - 1980) << 9) | (e.date_time[1] << 5) | e.date_time[2]
            body += struct.pack("<4s5H3I2H", LOCAL, 20, flags, method, dos_time, dos_date,
                                crc, csize, size, len(name), 0) + name + record
            version_needed, extra = 20, b""
        else:
            start = e.header_offset
            if raw[start:start + 4] != LOCAL:
                sys.exit(f"{source}: no local header for {e.filename}")
            body += raw[start:span[start]]
            flags, method, crc = e.flag_bits, e.compress_type, e.CRC
            size, csize = e.file_size, e.compress_size
            dos_time, dos_date = struct.unpack("<2H", raw[start + 10:start + 14])
            version_needed, extra = e.extract_version, e.extra
        directory += struct.pack(
            "<4s6H3I5H2I", CENTRAL, (e.create_system << 8) | e.create_version,
            version_needed, flags, method, dos_time, dos_date, crc, csize, size,
            len(name), len(extra), len(e.comment), 0, e.internal_attr,
            e.external_attr, offset) + name + extra + e.comment
        count += 1
    end = struct.pack("<4s4H2IH", END, 0, 0, count, count, len(directory), len(body),
                      len(archive.comment)) + archive.comment
    with open(target, "wb") as out:
        out.write(bytes(body + directory + end))

    # Check the result against the input.
    result = zipfile.ZipFile(target)
    if result.testzip() is not None:
        sys.exit(f"{target}: corrupt entry {result.testzip()}")
    got = [e.filename for e in result.infolist()]
    if got != [n for n in names if n not in REMOVED]:
        sys.exit(f"{target}: entries differ from the input")
    for name in got:
        if name != records[0] and result.read(name) != archive.read(name):
            sys.exit(f"{target}: {name} differs from the input")
    for line in result.read(records[0]).decode().splitlines():
        path, digest, size = line.rsplit(",", 2)
        if path == records[0]:
            continue
        data = result.read(path)
        if digest != record_digest(data) or int(size) != len(data):
            sys.exit(f"{target}: RECORD entry for {path} does not match")
    listed = {l.rsplit(",", 2)[0] for l in result.read(records[0]).decode().splitlines()}
    if listed != set(got):
        sys.exit(f"{target}: RECORD and archive list different files")
    print(f"{target}: removed {', '.join(REMOVED)}; {count} entries; RECORD checked")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__.split("\n\n")[1])
    main(sys.argv[1], sys.argv[2])

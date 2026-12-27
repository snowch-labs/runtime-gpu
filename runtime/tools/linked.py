#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""linked.py BUILD: which object files are inside the programs that this repository links.

From the linker's own maps, and for the maths library from the build's list. The linker leaves
out unused parts, so an object can be there with only some of its functions. Pyodide, NumPy and
Numba's extension modules were linked by others or by Numba's own build, without a map.
"""
from pathlib import Path
import re
import sys

# In a map of GNU ld: a section with bytes, and the object that it comes from.
PLACED = re.compile(r'^ (?:\S+)?\s+0x[0-9a-f]+\s+0x([0-9a-f]+) (\S+?)(?:\(([^()\s]+\.o)\))?$')
OBJECT = re.compile(r'(\S+?)\(([^()\s]+\.o(?:bj)?)\):\(|(\S+\.o):\(')


def objects(path):
    """'archive  object' of every section that the map lists with a size."""
    found = set()
    for line in open(path, errors='replace'):
        hit = OBJECT.search(line)
        if hit:
            archive, member, alone = hit.groups()
            name = f'{Path(archive).name}  {member}' if archive else Path(alone).name
            # The compiler gives an object of the command line a random name.
            found.add(re.sub(r'\b\w+_\w{8}(_\d+)?\.o$|^compile_\d+\.o$', 'compile.o', name) if not archive else name)
    return sorted(found)


def placed(path):
    """The same for the library for Linux, from GNU ld's map."""
    text = Path(path).read_text(errors='replace').split('\nLinker script and memory map\n', 1)[1]
    found = set()
    for hit in map(PLACED.match, text.splitlines()):
        if hit and int(hit[1], 16) and hit[2].endswith(('.o', '.a')):
            found.add(f'{Path(hit[2]).name}  {hit[3]}' if hit[3] else Path(hit[2]).name)
    return sorted(found)


def main(build):
    build = Path(build)
    for program, listing, read in (('simulated-gpu.so', build/'gpgpu-sim/out/record/simulated-gpu.map', objects),
                                   ('linux/libsimulated-gpu.so', build/'gpgpu-sim-linux/out/record/libsimulated-gpu.map', placed),
                                   ('nvptx.wasm', build/'nvptx/out/record/nvptx.map', objects)):
        rows = read(listing)
        if not rows:
            sys.exit(f'{listing} names no object')
        print(f'# {program}: {len(rows)} objects')
        print('\n'.join(rows) + '\n')
    rows = (build/'libm/out/record/libm-objects.txt').read_text().splitlines()
    print(f"# libm-nvptx.json: runtime/recipes/libm/nv_math.cpp, shims.cpp and {len(rows)} source files")
    print('\n'.join(rows))


if __name__ == '__main__':
    main(sys.argv[1])

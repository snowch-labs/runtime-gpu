#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The licence texts in licences/, taken from the source archives themselves.

    python3 -I licences.py write DOWNLOADS [GENERATED]
    python3 -I licences.py check DOWNLOADS

DOWNLOADS holds the archives that runtime/sources.json lists. write makes every
file in licences/ again. check says whether the files are still the ones that
the archives give. Each file names, for each part, the archive and the path
that the part comes from. The words are the original's.

GENERATED holds the parsers that Bison wrote (build/gpgpu-sim/out/record/parsers).
Their notice comes from no archive, so only write reads them.

Some notices come from single files of projects that we do not ship, which
runtime/notice-files.json pins. write and check fetch each one into
downloads/notice-files/ (or $DOWNLOADS/notice-files/) and stop when its size or
SHA-256 is not the pinned one. Each pin must end up in the notice file it names.
"""
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT/'runtime'/'sources.json').read_text())['sources']
NOTICE_PINS = json.loads((ROOT/'runtime'/'notice-files.json').read_text())['files']
PIN_KEYS = {'repository', 'commit', 'path', 'url', 'size', 'sha256', 'licence', 'take', 'notice', 'why'}
TAKES = ('whole', 'copyright and SPDX lines')
LINE = '=' * 78
GRANT = re.compile(r'Redistribution and use|Permission to use|Permission is|freely granted|public domain', re.I)
COPYRIGHT = re.compile(r'copyright', re.I)
COMMENT = re.compile(r'/\*.*?\*/|(?:^[ \t]*//[^\n]*\n)+|(?:^[ \t]*#[^\n]*\n(?:[ \t]*\n(?=[ \t]*#))?)+', re.S | re.M)
TAG = 'SPDX-License-Identifier'

SIM, LLVM, EM3, EM4 = 'gpgpu-sim-c3eeb6d', 'llvm-project', 'emscripten-3.1.58', 'emscripten-4.0.20'
PYODIDE, PYTHON, NUMPY = 'pyodide-', 'cpython-', 'numpy-'


def whole(heading, archive, path, note=''):
    return dict(heading=heading, archive=archive, path=path, note=note, kind='whole')


def blocks(heading, archive, *patterns, note='', copyrights=False, tags=False, headers=False):
    """Each different notice in the comments of these files, once. With copyrights: each wording once,
    with every copyright line of the files that use it. With tags: also a comment that only names its
    licence. With headers: also the copyright lines of a file's first comment that holds no notice, for
    the files that we hand on compiled, without their comments."""
    return dict(heading=heading, archive=archive, patterns=patterns, note=note, kind='blocks', copyrights=copyrights, tags=tags,
                headers=headers)


def part(heading, archive, path, start, end=None, note=''):
    return dict(heading=heading, archive=archive, path=path, start=start, end=end, note=note, kind='part')


def pinned(row):
    """One file of runtime/notice-files.json: whole, or only the copyright and SPDX lines at its top."""
    return dict(heading=f"{row['repository']}, {row['path']}" + (', the copyright and SPDX lines at its top' if row['take'] != 'whole' else ''),
                pin=row, kind='pinned')


def from_pins(name):
    return [pinned(row) for row in NOTICE_PINS if row['notice'] == name]


def emscripten(archive):
    lib = 'system/lib/'
    return [
        whole('Emscripten', archive, 'LICENSE'),
        whole('musl, the C library', archive, lib + 'libc/musl/COPYRIGHT'),
        blocks('Notices in single files of musl', archive, lib + 'libc/musl/src/*'),
        whole('libc++', archive, lib + 'libcxx/LICENSE.TXT'),
        blocks('Notices in single files of libc++', archive, lib + 'libcxx/src/*'),
        whole('libc++abi', archive, lib + 'libcxxabi/LICENSE.TXT'),
        whole('compiler-rt', archive, lib + 'compiler-rt/LICENSE.TXT'),
        part('dlmalloc, the memory allocator', archive, lib + 'dlmalloc.c', 'This is a version (aka dlmalloc)', 'publicdomain/zero/1.0/'),
    ]


TEXTS = {
    'gpgpu-sim.txt': ('GPGPU-Sim, inside simulated-gpu.so and gpgpusim.config', [
        whole('GPGPU-Sim', SIM, 'COPYRIGHT',
              'The two files in NOTE 1, and the power model of NOTE 3 in src/accelwattch, are not in our files. We took them '
              'out before the build.\nsrc/gpgpu-sim/power_stat.cc, which counts for the power model, is inside, under a notice '
              'of its own, which is below.'),
        blocks('Every wording in the source files, with its copyright lines', SIM, 'src/*', copyrights=True)]),
    'bison.txt': ('The parsers that GNU Bison wrote, inside simulated-gpu.so', []),
    'zlib.txt': ('zlib', [
        whole('zlib 1.3.1, inside simulated-gpu.so', 'zlib-1.3.1', 'LICENSE'),
        whole('zlib 1.2.13, inside pyodide.asm.wasm', 'zlib-1.2.13', 'LICENSE')]),
    'emscripten-4.0.20.txt': ('Support code of Emscripten 4.0.20, inside nvptx.wasm', emscripten(EM4)),
    'emscripten-3.1.58.txt': ('Support code of Emscripten 3.1.58, inside pyodide.asm.js, pyodide.asm.wasm, '
                              'simulated-gpu.so, NumPy and Numba', emscripten(EM3)),
    'llvm.txt': ('LLVM 23.1.0, inside nvptx.wasm', [
        whole('LLVM', LLVM, 'llvm/LICENSE.TXT'),
        blocks("Notices in single files of LLVM's Support library: regular expressions, xxHash, Unicode, MD5", LLVM,
               'llvm/lib/Support/reg*', 'llvm/lib/Support/xxhash.cpp', 'llvm/lib/Support/ConvertUTF.cpp',
               'llvm/lib/Support/UnicodeNameToCodepointGenerated.cpp', 'llvm/lib/Support/MD5.cpp',
               'llvm/include/llvm/Support/xxhash.h'),
        whole('Regular expressions', LLVM, 'llvm/lib/Support/COPYRIGHT.regex'),
        whole('BLAKE3', LLVM, 'llvm/lib/Support/BLAKE3/LICENSE')]),
    'libm.txt': ('The maths library, libm-nvptx.json', [
        whole("LLVM's C library, 23.1.0", LLVM, 'libc/LICENSE.TXT'),
        whole('musl, as it is in Emscripten 4.0.20', EM4, 'system/lib/libc/musl/COPYRIGHT'),
        blocks("Notices in single files of musl's maths functions", EM4, 'system/lib/libc/musl/src/math/*',
               note='The library holds only some of these functions. linked-objects.txt on the release names them.')]),
    'MPL-2.0.txt': ('Pyodide 0.27.7 and hiwire', [
        whole('Pyodide', PYODIDE, 'LICENSE', "Our worker.mjs holds Pyodide's loader, pyodide.mjs, with one line "
              'changed: the loader takes its files from our own folder and not from another site.'),
        whole('hiwire', 'hiwire-', 'LICENSE')]),
    'pyodide-javascript.txt': ("The error parser in Pyodide's JavaScript", [
        whole('ErrorStackParser and stackframe', PYODIDE, 'src/js/vendor/stackframe/LICENSE')]),
    'cpython.txt': ('Python 3.12.7, inside pyodide.asm.wasm and python_stdlib.zip', [
        whole('Python', PYTHON, 'LICENSE'),
        part('Parts of Python with a licence of their own', PYTHON, 'Doc/license.rst',
             'Licenses and Acknowledgements for Incorporated Software',
             note="This is Python's own list. Pyodide leaves out some of the parts, such as OpenSSL."),
        whole('expat', PYTHON, 'Modules/expat/COPYING'),
        blocks('Notices in single files of Python', PYTHON, 'Include/*', 'Lib/*', 'Modules/*', 'Objects/*', 'Parser/*', 'Python/*')]),
    'libffi.txt': ('libffi, inside pyodide.asm.wasm', [
        whole('libffi', 'libffi-', 'LICENSE'),
        blocks('Notices in single files of libffi', 'libffi-', 'src/closures.c', 'src/prep_cif.c', 'src/types.c',
               'src/raw_api.c', 'src/java_raw_api.c', 'src/wasm32/*', copyrights=True)]),
    'bzip2.txt': ('bzip2 1.0.6, inside pyodide.asm.wasm', [whole('bzip2', 'bzip2-', 'LICENSE')]),
    'numpy.txt': ('NumPy 2.0.2', [
        whole('NumPy', NUMPY, 'LICENSE.txt'),
        whole("NumPy's list of bundled parts", NUMPY, 'LICENSES_bundled.txt'),
        whole('lapack-lite', NUMPY, 'numpy/linalg/lapack_lite/LICENSE.txt'),
        whole('libdivide', NUMPY, 'numpy/_core/include/numpy/libdivide/LICENSE.txt'),
        whole('PocketFFT', NUMPY, 'numpy/fft/pocketfft/LICENSE.md'),
        whole('Random numbers', NUMPY, 'numpy/random/LICENSE.md'),
        whole('Masked arrays', NUMPY, 'numpy/ma/LICENSE'),
        part('Overlap of memory', NUMPY, 'numpy/_core/src/common/mem_overlap.c', 'Copyright (c) 2015 Pauli Virtanen',
             'see LICENSE.txt.', note="This file's notice names the licence of NumPy, at the top of this file."),
        blocks('Notices in single files of NumPy, dragon4 included', NUMPY, 'numpy/_core/src/multiarray/*',
               'numpy/_core/src/npymath/*', 'numpy/_core/src/common/*', 'numpy/_core/src/umath/*.[ch]*', 'numpy/fft/*',
               'numpy/random/src/*', 'numpy/_utils/*')]),
    'numba.txt': ('Numba 0.68.1', [
        whole('Numba', 'numba-0.68.1', 'LICENSE'),
        whole("Numba's list of parts with a licence of their own", 'numba-0.68.1', 'LICENSES.third-party',
              "This is Numba's own list. Only spaces at the ends of lines are taken out. Two files that it names are not in "
              'our copy of Numba: cuda_fp16.h and cuda_fp16.hpp. We took them out before the build.'),
        blocks('Notices in single files of Numba', 'numba-0.68.1', 'numba/*', tags=True, headers=True,
               note='SPDX-License-Identifier: BSD-2-Clause means the BSD 2-Clause licence. Its conditions and its disclaimer are '
                    "those of Numba's own licence, at the top of this file.\n"
                    'Our copy of Numba is compiled, and compiling takes out comments. So the copyright lines at the top of a '
                    'file are here too when that comment names no licence. The licence of such a file is in the list above.')]),
    'numba-docstrings.txt': ('NVIDIA notices for words in Numba 0.68.1 and other parts of this runtime\n\n'
                         'Some docstrings of Numba 0.68.1, and some strings in this runtime\'s copies of NumPy, CPython, LLVM, Pyodide, '
                         'llvmlite and Emscripten, hold runs of six or more words that match NVIDIA\'s documentation. Each run '
                         'is also in a file of an NVIDIA repository, under an open licence. So this runtime '
                         "carries that file's copyright lines and licence, below, with the reason for each. This runtime holds no file of "
                         "these repositories. Numba's own notices are in numba.txt. runtime/notice-files.json, in the source of this "
                         'runtime, pins each file by repository, commit, path and SHA-256.', from_pins('numba-docstrings.txt')),
    'llvmlite.txt': ('llvmlite 0.50.0, llvmlite.zip', [
        whole('llvmlite', 'llvmlite-', 'LICENSE'),
        whole("llvmlite's list of parts with a licence of their own", 'llvmlite-', 'LICENSE.thirdparty')]),
}


def pin(prefix):
    rows = [r for r in PINS if r['file'].startswith(prefix)]
    if len(rows) != 1:
        raise SystemExit(f'{prefix} names {len(rows)} archives')
    return rows[0]['file']


def check_pins(rows=None, texts=None):
    """Each pin of runtime/notice-files.json is well formed and is a part of the notice file it names."""
    rows, texts = NOTICE_PINS if rows is None else rows, TEXTS if texts is None else texts
    for row in rows:
        what = f"notice-files.json: {row.get('repository')} {row.get('path')}"
        if set(row) != PIN_KEYS or row['take'] not in TAKES or type(row['size']) is not int or row['size'] <= 0:
            raise SystemExit(what + ': unexpected fields')
        if not re.fullmatch('[0-9a-f]{40}', row['commit']) or not re.fullmatch('[0-9a-f]{64}', row['sha256']):
            raise SystemExit(what + ': not pinned to a full commit and a SHA-256')
        if row['url'] != f"https://raw.githubusercontent.com/{row['repository']}/{row['commit']}/{row['path']}":
            raise SystemExit(what + ': the address is not the pinned commit and path')
        if not any(p['kind'] == 'pinned' and p['pin'] == row for p in texts.get(row['notice'], ('', []))[1]):
            raise SystemExit(what + f": {row['notice']} does not carry it")
    for name, (_, parts) in texts.items():
        if any(p['kind'] == 'pinned' and p['pin'] not in rows for p in parts):
            raise SystemExit(f'{name} carries a file that notice-files.json does not pin')


def fetched(row):
    """The text of a pinned file, fetched once and checked against its pin."""
    folder = Path(os.environ.get('DOWNLOADS') or ROOT/'downloads')/'notice-files'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/row['sha256']
    subprocess.run(['bash', str(ROOT/'runtime'/'tools'/'fetch.sh'), str(path), row['sha256'], row['url']], check=True)
    data = path.read_bytes()
    if len(data) != row['size'] or hashlib.sha256(data).hexdigest() != row['sha256']:
        raise SystemExit(f"{row['url']} is not the pinned file")
    return data.decode('utf-8').replace('\r\n', '\n')


def top_lines(text):
    """The copyright and SPDX lines of the first comment of a file."""
    first = COMMENT.search(text)
    lines = [' '.join(line.split()) for line in bare(first[0]).splitlines()] if first and not text[:first.start()].strip() else []
    lines = [line for line in lines if COPYRIGHT.search(line) or TAG in line]
    if not any(COPYRIGHT.search(line) for line in lines):
        raise SystemExit('No copyright line at the top of the file')
    return '\n'.join(lines)


def wanted(archive):
    """Which paths of this archive a text needs."""
    exact, patterns = set(), []
    for _, parts in TEXTS.values():
        for p in parts:
            if p['kind'] != 'pinned' and pin(p['archive']) == archive:
                if p['kind'] == 'blocks':
                    patterns += p['patterns']
                else:
                    exact.add(p['path'])
    skip = re.compile(r'/(tests?|idlelib|tkinter|turtledemo|_tkinter\.c|_winapi\.c|_cursesmodule\.c)(/|$)')
    return lambda path: path in exact or not skip.search(path) and any(fnmatch.fnmatchcase(path, p) for p in patterns)


def read(folder, archive):
    want, found = wanted(archive), {}
    path = Path(folder)/archive
    if archive.endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                inner = name.partition('/')[2]
                if inner and want(inner):
                    found[inner] = z.read(name)
    else:
        with tarfile.open(path, 'r|*') as tar:
            for member in tar:
                inner = member.name.partition('/')[2]
                if member.isfile() and want(inner):
                    found[inner] = tar.extractfile(member).read()
    return {k: v.decode('utf-8', 'replace').replace('\r\n', '\n').replace('\f', '') for k, v in found.items()}


def bare(comment):
    lines = [re.sub(r'^[ \t]*(?:/\*+!?|\*+/|//+|#+|\*+(?!\w))? ?', '', line).rstrip(' \t*/') for line in comment.splitlines()]
    text = '\n'.join(lines).strip('\n')
    return re.sub(r'\n{3,}', '\n\n', text)


def notices(text, tags=False):
    for m in COMMENT.finditer(text):
        # Some notices are set with more than one space between words.
        flat = ' '.join(m[0].split())
        if (GRANT.search(flat) or tags and TAG in flat) and COPYRIGHT.search(m[0]) or 'public domain' in m[0].lower() and len(m[0]) < 4000:
            yield bare(m[0])


def header(text, tags=False):
    """The copyright lines of the comment at the top of a file, when that comment is not a notice of its own."""
    first = COMMENT.search(text)
    if not first or text[:first.start()].strip() or next(notices(first[0], tags), None) is not None:
        return []
    return [' '.join(line.split()) for line in bare(first[0]).splitlines() if COPYRIGHT.search(line)]


def split(notice):
    """The copyright lines, up to the terms, and the terms."""
    at = re.search(r'(All rights reserved\.?\s*)?(Redistribution and use|Permission is|Permission to use)', notice, re.I)
    first = COPYRIGHT.search(notice)
    if not at or not first or first.start() > at.start():
        return None, notice
    return ' '.join(notice[first.start():at.start()].split()), notice[at.start():]


def section(p, files):
    top = f"{LINE}\n{p['heading']}\n"
    if p['kind'] == 'pinned':
        row = p['pin']
        text = files if row['take'] == 'whole' else top_lines(files)
        return (f"{top}From {row['repository']} at commit {row['commit']}, {row['path']}: {row['size']:,} bytes, "
                f"SHA-256 {row['sha256']}\nWhy it is here: {row['why']}\n{LINE}\n\n{tidy(text)}\n")
    if p['kind'] == 'blocks':
        found = {}
        for path in sorted(files):
            if any(fnmatch.fnmatchcase(path, q) for q in p['patterns']):
                for text in notices(files[path], p['tags']):
                    who, terms = split(text) if p['copyrights'] else (None, text)
                    row = found.setdefault(' '.join(terms.split()), (terms, {}))
                    row[1].setdefault(who, path)
        if not found:
            raise SystemExit(f"{p['heading']}: no notice found")
        body = []
        for terms, who in found.values():
            head = '\n'.join(sorted(w for w in who if w))
            if p['copyrights'] and None in who and not head and not GRANT.search(terms):
                continue
            body.append(f'From {next(iter(who.values()))}' + (' and others' if len(who) > 1 else '') + ':\n\n' + (head + '\n\n' if head else '') + terms)
        for path in sorted(files) if p['headers'] else ():
            lines = any(fnmatch.fnmatchcase(path, q) for q in p['patterns']) and header(files[path], p['tags'])
            if lines:
                body.append(f'From {path}, the copyright lines at its top, in a comment that names no licence:\n\n' + '\n'.join(lines))
        text, where = ('\n\n' + '-' * 40 + '\n').join(body), ', '.join(p['patterns'])
    else:
        text, where = files[p['path']], p['path']
        if p['kind'] == 'part':
            text = text[text.rindex(p['start']):]
            text = text[:text.index(p['end']) + len(p['end'])] if p['end'] else text
    return f"{top}From {pin(p['archive'])}, {where}\n" + (p['note'] + '\n' if p['note'] else '') + f'{LINE}\n\n{tidy(text)}\n'


def tidy(text):
    return '\n'.join(line.rstrip() for line in text.expandtabs(8).split('\n')).strip('\n')


def make(folder, fetch=fetched):
    needed = sorted({pin(p['archive']) for _, parts in TEXTS.values() for p in parts if p['kind'] != 'pinned'})
    files = {archive: read(folder, archive) for archive in needed}
    out = {}
    for name, (title, parts) in TEXTS.items():
        if parts:
            out[name] = title + '\n\n' + '\n'.join(
                section(p, fetch(p['pin']) if p['kind'] == 'pinned' else files[pin(p['archive'])]) for p in parts)
    return out


def bison(generated):
    text = next(Path(generated).glob('*.tab.c')).read_text(errors='replace')
    notice = '\n\n'.join(bare(m[0]) for m in list(COMMENT.finditer(text))[:3] if 'Bison' in m[0])
    if 'special exception' not in notice:
        raise SystemExit('The parsers do not hold the exception that we rely on')
    return (TEXTS['bison.txt'][0] + '\n\nThe exception in the notice below lets us hand on the simulator under our own terms: '
            'the simulator is not a parser generator.\n\n' + f'{LINE}\nFrom the first lines of the parsers\n{LINE}\n\n' + tidy(notice) + '\n')


def main(args):
    target = ROOT/'licences'
    # Here, and not in make(): the recipe for Linux makes a few texts of its own with make().
    check_pins()
    if args[:1] == ['write'] and len(args) in (2, 3):
        texts = make(args[1])
        if len(args) == 3:
            texts['bison.txt'] = bison(args[2])
        target.mkdir(exist_ok=True)
        for name, text in texts.items():
            (target/name).write_text(text)
            print(f'{name}: {len(text)} characters')
    elif args[:1] == ['check'] and len(args) == 2:
        wrong = [name for name, text in make(args[1]).items() if (target/name).read_text() != text]
        if wrong:
            raise SystemExit(f'These licence texts are not the ones in the archives: {", ".join(wrong)}')
        print('The licence texts are the ones in the archives')
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])

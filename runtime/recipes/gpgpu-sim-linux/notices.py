#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The notices for libsimulated-gpu.so, in licences/linux/.

    python3 -I notices.py write DOWNLOADS WORKDIR
    python3 -I notices.py check DOWNLOADS WORKDIR

DOWNLOADS holds the archives of runtime/sources.json, WORKDIR is where build.sh built. The texts are
made by tools/licences.py, as for the WebAssembly build, with the names of the files changed. New is
gcc-and-glibc.txt, the pieces of GCC and glibc that the compiler puts into every shared library,
flex.txt, the two GNU licences, which are those of Debian, and our own MIT-0.txt and MIT.txt.
numba.txt and numba-docstrings.txt are copies of those in licences/: some strings in the library match
NVIDIA's documentation, and those two files carry the notices that cover them (LC-29's record).
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'tools'))
import licences as l  # noqa: E402

LIBRARY = 'libsimulated-gpu.so'
BOOST = Path(__file__).resolve().parent/'BSL-1.0.txt'   # https://www.boost.org/LICENSE_1_0.txt
TARGET = ROOT/'licences'/'linux'

GCC = '''Small pieces of GCC and of the GNU C Library, inside libsimulated-gpu.so

Debian 12's GCC and the GNU binutils compiled and linked the library. Like every C++ library that GCC
makes, it holds the pieces below. The C and C++ libraries themselves are not inside: a program loads those
that are in Linux.

From GCC 12.2.0 (Debian gcc-12 12.2.0-14+deb12u1). Copyright (C) 1991-2022 Free Software Foundation, Inc.,
for the start-up code, and up to 2022 for the headers. Under the GNU General Public License, version 3 or
later, with the GCC Runtime Library Exception, version 3.1:

  crtbeginS.o, crtendS.o     GCC's start-up code, 185 bytes of code and a few of data, from
                             libgcc/crtstuff.c
  the C++ library's headers  code of the templates and inline functions that the simulator uses

No member of libgcc.a is inside. For these pieces the project relies on the exception, which is below.

From the GNU C Library 2.36 (Debian glibc 2.36-9+deb12u15). Copyright (C) 2012-2022 Free Software
Foundation, Inc. Under the GNU Lesser General Public License, version 2.1 or later, with a permission of
its own:

  crti.o, crtn.o             the first and last instructions of _init and _fini, 32 bytes

Their sources, crti.S and crtn.S, say: "In addition to the permissions in the GNU Lesser General Public
License, the Free Software Foundation gives you unlimited permission to link the compiled version of this
file with other programs, and to distribute those programs without any restriction coming from the use of
this file. (The GNU Lesser General Public License restrictions do apply in other respects; for example,
they cover modification of the file, and distribution when not linked into another program.)" The library
also uses names, numbers, layouts and small inline functions of the C library's headers.

The source of both packages is gcc-and-glibc-debian-source.tar on the release of runtime-gpu that holds
the library. The C set of runtime-linux holds the same versions, and their source is also in the base
source on each of its releases: linux-base-source.tar, or complete-corresponding-source.tar.gz up to
v0.2.0-rc.3. The texts of the two GNU licences are beside this file, in GPL-3.0.txt and LGPL-2.1.txt.

'''

FLEX = '''The scanners that Flex wrote, inside libsimulated-gpu.so

Flex 2.6.4 wrote three scanners from GPGPU-Sim's own grammars: two for PTX and one for the settings of the
network. Flex's licence says: "Note that the "flex.skl" scanner skeleton carries no copyright notice. You are
free to do whatever you please with scanners generated using flex; for them, you are not even bound by the
above copyright." So they add no terms to those of GPGPU-Sim.
'''


def boost(headers):
    """tools/licences.py does not know the words of this licence, so it has a section of its own."""
    named = [name for name, text in headers.items() if 'Boost Software License' in text]
    lines = {line.strip(' /*') for name in named for line in headers[name].split('Boost Software License')[0].splitlines()
             if 'Copyright' in line and 'Free Software Foundation' not in line}
    if not named or not lines:
        raise SystemExit('no header names the Boost licence: look at this part again')
    return (f'{l.LINE}\nParts of the C++ library that began in Boost: shared_ptr\nFrom {", ".join(named)}\n'
            'The licence asks for no notice in compiled code. It is here so that the list is whole.\n'
            f'{l.LINE}\n\n' + '\n'.join(sorted(lines)) + '\n\n' + BOOST.read_text())


def make(downloads, work):
    texts = l.TEXTS
    sim, bison = texts['gpgpu-sim.txt'], texts['bison.txt']
    l.TEXTS = {
        'gpgpu-sim.txt': (sim[0].replace('simulated-gpu.so', LIBRARY), sim[1]),
        'bison.txt': (bison[0].replace('simulated-gpu.so', LIBRARY), []),
        'zlib.txt': ('zlib', [l.whole(f'zlib 1.3.1, inside {LIBRARY}', 'zlib-1.3.1', 'LICENSE')])}
    record = Path(work)/'out'/'record'
    out = l.make(downloads)
    out['bison.txt'] = l.bison(record/'parsers')
    out['flex.txt'] = FLEX

    debian = record/'debian'
    for name, file in (('GPL-3.0.txt', 'GPL-3'), ('LGPL-2.1.txt', 'LGPL-2.1')):
        out[name] = (debian/'usr/share/common-licenses'/file).read_text().replace('\f', '')
    out['MIT-0.txt'] = (Path(__file__).resolve().parent/'programs'/'MIT-0.txt').read_text()
    out['MIT.txt'] = (ROOT/'LICENSE').read_text()
    for name in ('numba.txt', 'numba-docstrings.txt'):
        out[name] = (ROOT/'licences'/name).read_text()
    text = (debian/'usr/share/doc/libgcc-12-dev/copyright').read_text()
    start = text.index('GCC RUNTIME LIBRARY EXCEPTION')
    last = 'requirements of the license of GCC.'
    exception = text[start:text.index(last, start) + len(last)]
    headers = {str(p.relative_to(debian)): p.read_text(errors='replace').replace('\r\n', '\n').replace('\f', '')
               for p in sorted(debian.glob('usr/include/**/*')) if p.is_file()}
    # section() names the archive that a text comes from. Here that is Debian's packages.
    l.pin = lambda name: name
    rows = l.blocks('Notices in single headers of the C and C++ libraries that the simulator used', 'the headers of Debian 12',
                    'usr/include/*', copyrights=True, tags=True)
    out['gcc-and-glibc.txt'] = (GCC + f'{l.LINE}\nThe GCC Runtime Library Exception\nFrom the copyright file of Debian\'s libgcc-12-dev\n{l.LINE}\n\n'
                                + l.tidy(exception) + '\n\n' + l.section(rows, headers) + '\n' + boost(headers))
    return out


def main(args):
    if len(args) != 3 or args[0] not in ('write', 'check'):
        raise SystemExit(__doc__)
    texts = make(args[1], args[2])
    if args[0] == 'write':
        TARGET.mkdir(parents=True, exist_ok=True)
        for name, text in texts.items():
            (TARGET/name).write_text(text)
            print(f'{name}: {len(text)} characters')
        return
    wrong = sorted({p.name for p in TARGET.iterdir()} - set(texts))
    wrong += [name for name, text in texts.items() if not (TARGET/name).is_file() or (TARGET/name).read_text() != text]
    if wrong:
        raise SystemExit(f'These notices are not the ones that the build gives: {", ".join(wrong)}')
    print('The notices are the ones that the build gives')


if __name__ == '__main__':
    main(sys.argv[1:])

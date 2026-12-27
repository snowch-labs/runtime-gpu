#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The draft notices for libsimulated-gpu.so, in notices-draft/.

    python3 -I notices.py write DOWNLOADS WORKDIR
    python3 -I notices.py check DOWNLOADS WORKDIR

DOWNLOADS holds the archives of runtime/sources.json, WORKDIR is where build.sh built. The texts are
made by tools/licences.py, as for the WebAssembly build, with the names of the files changed. New is
gcc-and-glibc.txt: the pieces of GCC and glibc that the compiler puts into every shared library.
A draft: no release holds them, and the owner has not approved them.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'tools'))
import licences as l  # noqa: E402

LIBRARY = 'libsimulated-gpu.so'
TARGET = Path(__file__).resolve().parent/'notices-draft'

GCC = '''Small pieces of GCC and of the GNU C Library, inside libsimulated-gpu.so

Debian 12's GCC compiled and linked the library. Like every shared library that GCC makes, it holds
the pieces below. The C and C++ libraries themselves are not inside: the program loads those that are
in Linux.

From GCC 12.2.0 (Debian gcc-12 12.2.0-14+deb12u1), under the GNU General Public License, version 3 or
later, with the GCC Runtime Library Exception, version 3.1:

  crtbeginS.o, crtendS.o   GCC's start-up code, 185 bytes of code, from libgcc/crtstuff.c
  the C++ library's headers  code of templates and inline functions that the simulator uses

No member of libgcc.a is inside. The exception, below, lets us hand on the library under our own terms:
GCC alone compiled it, in the ordinary way.

From the GNU C Library 2.36 (Debian glibc 2.36-9+deb12u15), under the GNU Lesser General Public
License, version 2.1 or later, with a permission of its own:

  crti.o, crtn.o                    the first and last bytes of _init and _fini, 32 bytes
  atexit.oS of libc_nonshared.a     one function, 14 bytes

The sources of all three (crti.S, crtn.S and atexit.c) say: "In addition to the permissions in the
GNU Lesser General Public License, the Free Software Foundation gives you unlimited permission to link
the compiled version of this file with other programs, and to distribute those programs without any
restriction coming from the use of this file. (The GNU Lesser General Public License restrictions do
apply in other respects; for example, they cover modification of the file, and distribution when not
linked into another program.)" The library also uses names, numbers and small inline functions of the
C library's headers.

The C set of runtime-linux holds the same versions of both packages. Their source is in
complete-corresponding-source.tar.gz of its releases, and the texts of the GNU licences are in its
licences/common-licenses/.

'''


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

    debian = record/'debian'
    text = (debian/'usr/share/doc/libgcc-12-dev/copyright').read_text()
    start = text.index('GCC RUNTIME LIBRARY EXCEPTION')
    last = 'requirements of the license of GCC.'
    exception = text[start:text.index(last, start) + len(last)]
    headers = {str(p.relative_to(debian)): p.read_text(errors='replace').replace('\r\n', '\n').replace('\f', '')
               for p in sorted(debian.glob('usr/include/**/*')) if p.is_file()}
    # section() names the archive that a text comes from. Here that is Debian's packages.
    l.pin = lambda name: name
    rows = l.blocks('Notices in single headers of the C and C++ libraries that the simulator used', 'the headers of Debian 12',
                    'usr/include/*', copyrights=True)
    out['gcc-and-glibc.txt'] = (GCC + f'{l.LINE}\nThe GCC Runtime Library Exception\nFrom the copyright file of Debian\'s libgcc-12-dev\n{l.LINE}\n\n'
                                + l.tidy(exception) + '\n\n' + l.section(rows, headers))
    return out


def main(args):
    if len(args) != 3 or args[0] not in ('write', 'check'):
        raise SystemExit(__doc__)
    texts = make(args[1], args[2])
    if args[0] == 'write':
        TARGET.mkdir(exist_ok=True)
        for name, text in texts.items():
            (TARGET/name).write_text(text)
            print(f'{name}: {len(text)} characters')
        return
    wrong = [name for name, text in texts.items() if not (TARGET/name).is_file() or (TARGET/name).read_text() != text]
    if wrong:
        raise SystemExit(f'These drafts are not the ones that the build gives: {", ".join(wrong)}')
    print('The drafts are the ones that the build gives')


if __name__ == '__main__':
    main(sys.argv[1:])

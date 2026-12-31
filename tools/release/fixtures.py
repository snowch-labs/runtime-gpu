# SPDX-License-Identifier: MIT
# Follows tools/release/fixtures.py of snowch-labs/runtime-riscv (MIT), which came from snowch-labs/runtime-linux.
"""Small fixtures for the release tool tests: a built runtime, source files, a policy and a site."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

import common
import inventory as inv
import make
import offline_files

VERSION = 'v0.1.0-rc.1'
TAG = 'runtime-gpu-' + VERSION
COMMIT = '1' * 40
SITE = {'runtime': 'runtime-gpu', 'version': VERSION, 'repository': 'snowch-labs/runtime-gpu',
        'origin': 'https://snowch-labs.github.io/', 'folder': 'runtime-gpu/',
        'report': 'https://example.invalid/report'}
STATE = b'\0asm simulator bytes'
def zipped(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w') as z:
        for name, data in files.items():
            z.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data)
    return out.getvalue()


BUILT = {n: ('stand-in for ' + n).encode() for n in offline_files.BUILT}
BUILT[offline_files.NUMBA_WHEEL] = zipped({'numba/__init__.pyc': b'', 'numba/cuda/random.pyc': b''})
BUILT.update({'worker.mjs': b'export default 1;\n', 'nvptx.wasm': b'\0asm', 'gpgpusim.config': b'-one\n', 'simulated-gpu.so': STATE})
KERNEL, TOOL = b'kernel source\n' * 10, b'tool source\n' * 10
LIST = b'files taken out\n\nTerms of their own.\n\n    numba/cuda/cuda_fp16.h\n    numba/cuda/cuda_fp16.hpp\n'


def shortened(files):
    """An archive as runtime/tools/cut_down.py makes it. The checks know the name of its folder."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w') as tar:
        for name, data in files.items():
            info = tarfile.TarInfo('numba-0.68.1/' + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return gzip.compress(raw.getvalue(), mtime=0)


SHORT = shortened({'FILES-REMOVED.txt': LIST, 'kept.py': b'1\n'})
SOURCES = {'short.tar.gz': SHORT, 'short-files-removed.txt': LIST, 'linux.tar.xz': KERNEL, 'tool_1.dfsg.tar.xz': TOOL, 'own.tar.gz': b'own', 'BUILD.md': b'# Build\n'}
PAGE = ['frame.html', *offline_files.SCRIPTS, *offline_files.PYTHON, 'worker.mjs', 'offline-manifest.json']
REST = [n for n in offline_files.BUILT if n not in ('worker.mjs', 'nvptx.wasm', 'gpgpusim.config', 'simulated-gpu.so')]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pin(name, file, data):
    return {'name': name, 'version': '1', 'part': name + ' in the simulator', 'file': file, 'url': 'https://example.invalid/' + file,
            'size': len(data), 'sha256': sha(data)}


PINS = {'sources': [pin('linux', 'linux.tar.xz', KERNEL), pin('tool', 'tool_1~dfsg.tar.xz', TOOL),
                    {**pin('short', 'short.tar.gz', SHORT), 'removed': 'short-files-removed.txt'}]}
POLICY = {
    'about': 'test',
    'notices': ['index.html', 'SHA256SUMS', 'licences/*'],
    'sources': {'own.tar.gz': {'title': 'This project'}, 'BUILD.md': {'title': 'Steps'}, 'short-files-removed.txt': {'title': 'Taken out'}},
    'components': [
        {'name': 'page', 'title': 'Page', 'licences': ['MIT'], 'files': PAGE, 'notices': ['licences/MIT.txt'],
         'source': ['own.tar.gz']},
        {'name': 'compiler', 'title': 'Compiler', 'licences': ['MIT'], 'files': ['nvptx.*', *REST],
         'notices': ['licences/MIT.txt'], 'source': ['own.tar.gz', 'BUILD.md', 'short.tar.gz', 'short-files-removed.txt']},
        {'name': 'linux', 'title': 'Kernel <b>', 'statement': 'One patch & more', 'licences': ['GPL-2.0-only'],
         'files': ['simulated-gpu.so'], 'notices': ['licences/linux.txt', 'licences/GPL-2.0.txt'], 'source': ['linux.tar.xz', 'BUILD.md']},
        {'name': 'tool', 'title': 'Tool', 'licences': ['LGPL-2.1-or-later'], 'files': ['simulated-gpu.so'],
         'notices': ['licences/LGPL-2.1.txt'], 'source': ['tool_1.dfsg.tar.xz']},
        {'name': 'simulator', 'title': 'Simulator with its parts', 'includes': ['linux', 'tool'], 'licences': ['MIT'],
         'files': ['simulated-gpu.so', 'gpgpusim.config'], 'notices': ['licences/MIT.txt'], 'source': ['own.tar.gz']},
    ],
}
TEXTS = {'GPL-2.0-only': 'licences/GPL-2.0.txt', 'MIT': 'licences/MIT.txt', 'LGPL-2.1-or-later': 'licences/LGPL-2.1.txt'}
ROOT = {'LICENSE': b'MIT licence\n', 'licences/GPL-2.0.txt': b'GPL-2 text\n', 'licences/linux.txt': b'linux notice\n',
        'licences/LGPL-2.1.txt': b'LGPL text\n',
        'release/assets.json': json.dumps({'built': [{'file': n, 'size': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
                                                     for n, b in BUILT.items()]}).encode()}
DIRECTIONS = (f'// runtime-gpu {VERSION}\n// Notices and source: https://snowch-labs.github.io/runtime-gpu/{VERSION}/index.html\n'
              f'// Release page: https://github.com/snowch-labs/runtime-gpu/releases/tag/{TAG}\n').encode()


def write(root, files):
    for name, data in files.items():
        path = Path(root)/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return Path(root)


def policy(root, change=None):
    """inventory.policy() of the fixture. change edits the component list first."""
    data = json.loads(json.dumps(POLICY))
    if change:
        change(data)
    write(root, {'components.json': json.dumps(data).encode(), 'pins.json': json.dumps(PINS).encode(),
                 'licences.json': json.dumps({'about': 'test', 'texts': TEXTS}).encode()})
    return inv.policy(root/'components.json', root/'licences.json', root/'pins.json')


def made(tmp, commit=COMMIT, s=SITE):
    """Run make.py on the fixture. Return the output folder and the report."""
    report = make.make(write(tmp/'runtime', BUILT), write(tmp/'collected', SOURCES), VERSION, commit, sha(STATE),
                       len(STATE), tmp/'out', s, policy(tmp/'policy'), write(tmp/'root', ROOT))
    return tmp/'out', report


def folder(out):
    return out/'site'/'runtime-gpu'/VERSION

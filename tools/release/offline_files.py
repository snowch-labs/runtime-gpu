# SPDX-License-Identifier: MIT
# Ported from tools/release/offline_files.py of snowch-labs/runtime-riscv (MIT), which came from snowch-labs/runtime-linux.
"""Make the version folder that Pages serves (contract section 3, "Offline copies").

make.py calls add() first and manifest() last, over the final folder:

- the page's modules and sw.js from runtime/js, and worker.mjs from the
  build, each with the directions comment of contract section 2,
  "Directions for third parties", put first;
- the other built files and the Python files, byte for byte. pyodide.asm.js is
  Pyodide's own file, unchanged, so it has no comment of ours. Numba's package
  must not hold what components.json says it leaves out: its tests, its CUDA
  tests, numba/pycc, and C, C++, CUDA C++, PTX and .pyi files;
- frame.html, with the runtime's name and version, a link to the notices
  page, and the source files, the offline archive, the release page and the
  reporting route as plain links beside the save control;
- LICENSE and licences/, byte for byte;
- offline-manifest.json: path, size, SHA-256 and inventory kind of every
  file in the folder except itself. The kind lets the worker find the
  notice and licence rows, which it keeps before any other file (contract
  section 3, save rule 9). It cannot read inventory.json. This runtime has
  two sets: linux, the simulator for programs in Linux, and core, every other
  file, with the notices of both.

The folder's SHA256SUMS is written before the manifest, so it lists every
file except itself and the manifest. The manifest lists SHA256SUMS. The
inventory has a row for both. The site's status.json is not in any version
folder, so neither list holds it.
"""
import hashlib
import html
import json
from pathlib import Path
import shutil
import zipfile

import common
from common import require

JS, PY = common.ROOT/'runtime'/'js', common.ROOT/'runtime'/'python'
# The modules, and sw.js. Each starts with directions() (decision 29 of the contract).
SCRIPTS = ('frame.mjs', 'download.mjs', 'sw.js', 'execution-trace.mjs', 'launch-observation.mjs', 'peer-transport.mjs')
# Our Python files. The browser reads them as text.
PYTHON = ('numba-runtime.py', 'cpu-runner.py', 'timeline.py')
BUILT = ('worker.mjs', 'simulated-gpu.so', 'gpgpusim.config', 'nvptx.wasm', 'libm-nvptx.json', 'llvmlite.zip',
         'numba-0.68.1-cp312-cp312-pyodide_2024_0_wasm32.whl', 'numpy-2.0.2-cp312-cp312-pyodide_2024_0_wasm32.whl',
         'pyodide.asm.js', 'pyodide.asm.wasm', 'pyodide-lock.json', 'python_stdlib.zip',
         'linux/libsimulated-gpu.so', 'linux/gpgpusim.config', 'linux/gpu-host.o', 'linux/gpu.h', 'linux/gpucc')
DIRECTED = (*SCRIPTS, 'worker.mjs')
FRAME = 'frame.html'
MANIFEST = 'offline-manifest.json'
PLACEHOLDERS = ('runtime', 'version', 'sources', 'archive', 'release', 'report')
# No page here uses the files for Linux: runtime-linux takes them. So a save leaves them out unless it asks.
LINUX = [n for n in BUILT if n.startswith('linux/')]
SETS = {'core': {'title': 'Python programs'}, 'linux': {'title': 'The simulator for C programs in Linux', 'files': LINUX}}


# What runtime/tools/precompile.mjs leaves out of Numba's package (see components.json). The source archive keeps it.
NUMBA_WHEEL = 'numba-0.68.1-cp312-cp312-pyodide_2024_0_wasm32.whl'
NUMBA_LEFT_OUT = ('numba/tests/', 'numba/cuda/tests/', 'numba/pycc/')
NUMBA_LEFT_OUT_ENDS = ('.c', '.h', '.cpp', '.hpp', '.cu', '.ptx', '.pyi')


def numba_left_out(wheel):
    """Stop if Numba's package holds a file that the statement in components.json says is left out."""
    with zipfile.ZipFile(wheel) as z:
        found = [n for n in z.namelist() if n.startswith(NUMBA_LEFT_OUT) or n.startswith('numba/') and n.endswith(NUMBA_LEFT_OUT_ENDS)]
    require(not found, f'{NUMBA_WHEEL} holds files that it should leave out: {", ".join(found[:5])}')


def e(text):
    return html.escape(str(text), quote=True)


def frame(template, s, v, built, policy_sources, archive_name):
    """Fill frame.html. built: source name -> (size, SHA-256)."""
    require(set(built) == set(policy_sources), 'Source files differ from components.json')
    rows = []
    for name in policy_sources:
        size, pin = built[name]
        rows.append(f'<li><a href="{e(common.download(s, v, name))}" target="_blank" rel="noopener">{e(name)}</a>: '
                    f'{size:,} bytes, SHA-256 <code>{e(pin)}</code>.</li>')
    values = dict(runtime=e(s['runtime']), version=e(v), sources='\n'.join(rows),
                  archive=e(common.download(s, v, archive_name)), release=e(common.release_page(s, v)),
                  report=e(s['report']))
    out = template
    for key in PLACEHOLDERS:
        require(out.count('{{' + key + '}}') >= 1, 'frame.html lacks {{' + key + '}}')
        out = out.replace('{{' + key + '}}', values[key])
    require('{{' not in out and '}}' not in out, 'Unknown placeholder in frame.html')
    return out


def directions(s, v):
    """The comment that starts each module in DIRECTED: the notices page and the release page."""
    return (f"// {s['runtime']} {v}\n"
            f"// Notices and source: {common.base(s, v)}index.html\n"
            f"// Release page: https://github.com/{s['repository']}/releases/tag/{common.tag(s, v)}\n")


def add(folder, s, v, runtime, built, policy_sources, archive_name, root=common.ROOT):
    """Write every file but the notices page, SHA256SUMS and the manifest. runtime: what runtime/build.sh made."""
    folder, runtime = Path(folder), Path(runtime)
    folder.mkdir(parents=True)
    names = sorted(common.tree_files(runtime))
    require(names == sorted(BUILT), f'Unexpected files in the build: {names}')
    numba_left_out(runtime/NUMBA_WHEEL)
    head = directions(s, v).encode()
    for source, items in ((JS, SCRIPTS), (PY, PYTHON), (runtime, BUILT)):
        for name in items:
            data = (source/name).read_bytes()
            (folder/name).parent.mkdir(exist_ok=True)
            (folder/name).write_bytes(head + data if name in DIRECTED else data)
    (folder/FRAME).write_text(frame((JS/FRAME).read_text(), s, v, built, policy_sources, archive_name))
    shutil.copytree(root/'licences', folder/'licences')
    shutil.copyfile(root/'LICENSE', folder/'licences'/'MIT.txt')


def rows(folder, kinds):
    folder = Path(folder)
    names = [n for n in common.tree_files(folder) if n != MANIFEST]
    require(all(n in kinds for n in names), 'A file has no inventory kind')
    return [dict(path=n, size=(folder/n).stat().st_size, sha256=common.sha256_file(folder/n), kind=kinds[n])
            for n in names]


def manifest(folder, s, v, kinds):
    """Write offline-manifest.json over the final folder. Return its SHA-256.

    kinds: name -> inventory kind, as inventory.components() gives it."""
    folder = Path(folder)
    require(not (folder/MANIFEST).exists(), MANIFEST + ' exists')
    data = common.dumps(dict(runtime=s['runtime'], version=v, files=rows(folder, kinds), sets=SETS))
    (folder/MANIFEST).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def check(folder, inventory, s):
    """Rule 8 and the manifest's rows: every Pages row but its own, every notice and licence row among them."""
    folder = Path(folder)
    v = inventory['version']
    prefix = common.pages_prefix(s, v)
    data = json.loads((folder/MANIFEST).read_bytes())
    require(set(data) == {'runtime', 'version', 'files', 'sets'} and data['runtime'] == s['runtime']
            and data['version'] == v, 'Unexpected ' + MANIFEST)
    require(data['sets'] == SETS, 'Unexpected sets in ' + MANIFEST)
    listed = {r['path']: (r['size'], r['sha256'], r['kind']) for r in data['files']}
    require(len(listed) == len(data['files']), 'Repeated row in ' + MANIFEST)
    pages = {r['path'][len(prefix):]: r for r in inventory['files'] if 'path' in r}
    require(MANIFEST in pages, 'The inventory has no row for ' + MANIFEST)
    want = {n: (r['size'], r['sha256'], r['kind']) for n, r in pages.items() if n != MANIFEST}
    require(listed == want, MANIFEST + ' differs from the inventory\'s Pages rows')
    missing = [n for n, r in pages.items() if r['kind'] in ('notice', 'licence') and n not in listed]
    require(not missing, 'Rule 8: ' + MANIFEST + ' lacks notice or licence files: ' + ', '.join(missing[:5]))
    require(all(n in pages for n in (*SCRIPTS, *PYTHON, *BUILT, FRAME)), 'The version folder lacks a file')
    lacking = [n for n in DIRECTED if not (folder/n).read_bytes().startswith(directions(s, v).encode())]
    require(not lacking, 'Section 2, "Directions for third parties": no directions comment first in '
            + ', '.join(lacking))
    return len(listed)

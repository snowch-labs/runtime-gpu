# SPDX-License-Identifier: MIT
"""The sorting tool of LC-28's exception, pinned, and a check of the counts in the NVIDIA text record.

LC-28 lets a number or letter list, or an unbroken string, in a copy from a project outside
snowch-labs go without a covering file or a decision. shared's conformance/nvidia_text_shape.py
sorts each run. The release's record, release/nvidia-text/<version>.json, gives the counts per
served file (LC-29). Its listed runs are in <version>.runs.json, which the record names by SHA-256. The file <version>.counted.json beside it says where each counted run is:
the served file, the member inside it, which string or text, the first word and the length. It
holds no words.

This module pins the tool by shared commit and SHA-256, as shared's README asks, and sorts those
runs again from a made version folder:

  python3 -B tools/release/lc28_counts.py count FOLDER [TOOL]

FOLDER is the version folder that make.py writes. TOOL is a copy of the tool; without it, the
tool is fetched from raw.githubusercontent.com at the pinned commit. Either way its SHA-256 is
checked before it is loaded. The command fails when a served file differs from the record, when a
run's words are not the measured ones, or when a count differs. It prints counts only.

The record gives the SHA-256 of each served file it measured, or null for a file that names the
release commit or the source archive. This checks every SHA-256 that is not null:

  python3 -B tools/release/lc28_counts.py served FOLDER SOURCES [--built]

SOURCES is the folder of source files that make.py read. The offline archive's OFFLINE.md,
preview.py and start.html are made here as archive.py makes them. The built files, and the source
files that the build writes, are checked only with --built: their bytes are the released ones only
when release/manifest.json names a release.
"""
import collections
import hashlib
import importlib.util
import io
import json
import marshal
from pathlib import Path
import platform
import re
import sys
import tempfile
import types
import unicodedata
import zipfile

import archive
import common
import fetch
import offline_files

ROOT = Path(__file__).resolve().parents[2]
PIN = dict(repository='snowch-labs/course-and-lab-shared', commit='84583401bf6b4d07e5831bc17030843264e19784',
           path='conformance/nvidia_text_shape.py', version='1.0.0', size=6673,
           sha256='fcc67d3b1a168c3a3984ba0a420705c254f76802120bed9e01eddaa4797f33c6')
URL = f"https://raw.githubusercontent.com/{PIN['repository']}/{PIN['commit']}/{PIN['path']}"
WORD = re.compile(r'[a-z0-9]+')
STRING = re.compile(rb'[\x20-\x7e\t\n]{4,}')
NOTICES = {'N1': 'licences/numba.txt', 'N2': 'licences/numba-docstrings.txt'}
HOSTS = frozenset({'raw.githubusercontent.com'})
OFFLINE = 'offline archive: '
# Source files the build writes: collect-source.sh makes them from the built tree.
FROM_BUILD = ('linked-objects.txt', 'gpgpu-sim-files-removed.txt', 'numba-files-removed.txt', 'BUILD.md')


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def version():
    return json.loads((ROOT/'release'/'site.json').read_text())['version']


def record(v=None, root=ROOT):
    """The record with its runs. The runs are in a file of their own, which the record names by size and SHA-256."""
    folder = Path(root)/'release'/'nvidia-text'
    rec = json.loads((folder/f'{v or version()}.json').read_text())
    pin = rec['runs_file']
    data = (folder/pin['file']).read_bytes()
    require((len(data), hashlib.sha256(data).hexdigest()) == (pin['size'], pin['sha256']),
            f"{pin['file']} is not the runs file that the record names")
    runs = json.loads(data)
    require(runs['record'] == f'{v or version()}.json', f"{pin['file']} names another record")
    rec['runs'] = runs['runs']
    return rec


def counted(v=None, root=ROOT):
    return json.loads((Path(root)/'release'/'nvidia-text'/f'{v or version()}.counted.json').read_text())


def spans(items):
    """The run numbers of a start_marks list: single numbers and [first, last]."""
    return {n for x in items for n in (range(x[0], x[1] + 1) if isinstance(x, list) else [x])}


def runs(rec):
    """The record's runs as dicts: n, words, file, line, word, place, answer, covered_by, notice, the extras,
    and the start marks same_place, alike and by_numbers. A served file's id becomes its name."""
    marks = rec.get('start_marks', {})
    same, numbers = spans(marks.get('same_place', [])), spans(marks.get('by_numbers', []))
    alike = {n: int(k) for k, v in marks.get('alike', {}).items() for n in spans(v)}
    out = []
    for row in rec['runs']:
        r = dict(zip(('n', 'words', 'file', 'line', 'place', 'answer', 'covered_by', 'notice'), row + [None] * (8 - len(row))))
        r['notice'] = NOTICES.get(r.get('notice'))
        r['file'] = rec.get('served_ids', {}).get(r['file'], r['file'])
        r['line'], r['word'] = r['line'] if isinstance(r['line'], list) else (r['line'], None)
        if len(row) > 8:
            r.update(row[8])
        r['same_place'], r['alike'], r['by_numbers'] = r['n'] in same, alike.get(r['n'], 1), r['n'] in numbers
        out.append(r)
    return out


def load(path, pin=PIN):
    """Load the tool from path, after checking its SHA-256 against the pin."""
    data = Path(path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == pin['sha256'], f"{path} is not the pinned {pin['path']}")
    spec = importlib.util.spec_from_file_location('nvidia_text_shape', path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    require(tool.VERSION == pin['version'], f"The tool says VERSION {tool.VERSION}, not {pin['version']}")
    return tool


def fetched(folder):
    """The tool at the pinned commit, downloaded into folder and checked. fetch.fetch refuses any host but raw.githubusercontent.com."""
    path = Path(folder)/'nvidia_text_shape.py'
    fetch.fetch(URL, PIN['size'], PIN['sha256'], path, hosts=HOSTS)
    return load(path)


def strings_of_pyc(data):
    """The str constants of a .pyc, in the order the measurement walked them."""
    out = []

    def walk(x):
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, types.CodeType):
            for c in x.co_consts:
                walk(c)
        elif isinstance(x, (tuple, frozenset)):
            for c in x:
                walk(c)
    walk(marshal.loads(data[16:]))
    return out


def units(data, name):
    """The strings or texts of a file, as the measurement read them."""
    if name.endswith('.pyc'):
        return strings_of_pyc(data)
    try:
        text = data.decode()
        if '\x00' not in text:
            return [text]
    except UnicodeDecodeError:
        pass
    return [m.group(0).decode() for m in STRING.finditer(data)]


def count(folder, rec, where, tool):
    """Sort again the counted runs that where (the record's counted.json) lists, and only those.
    Return {(copy, served file): Counter of classes}. It finds no run itself: the measurement did that."""
    folder = Path(folder)
    shas = {e['served_file']: e['sha256'] for e in rec['per_file']['files']}
    seen, out = set(), collections.defaultdict(collections.Counter)
    for group in where['groups']:
        served = group['served_file']
        require(served in shas, f'{served} is not in per_file')
        if served not in seen:
            require(hashlib.sha256((folder/served).read_bytes()).hexdigest() == shas[served],
                    f'{served} differs from the record')
            seen.add(served)
        data, name = (folder/served).read_bytes(), served
        for part in (group['member'] or '').split('!') if group['member'] else []:
            data, name = zipfile.ZipFile(io.BytesIO(data)).read(part), part
        texts = units(data, name)
        for n, unit, first, length, sha in group['runs']:
            text = texts[unit]
            words = WORD.findall(text.lower())[first:first + length]
            require(len(words) == length and hashlib.sha256(' '.join(words).encode()).hexdigest()[:16] == sha,
                    f'Run {n}: the words at its place are not the measured ones')
            out[(group['copy'], served)][tool.classify(tool.span_of(text, first, length))] += 1
    return out


def compare(rec, found):
    """The differences between the record's per_file counts and the ones found."""
    problems = []
    listed = {(e['copy'], e['served_file']): e for e in rec['per_file']['files']}
    for key in sorted(set(listed) | set(found)):
        e, got = listed.get(key, {}), found.get(key, collections.Counter())
        for kind in ('list', 'unbroken'):
            if e.get(kind, 0) != got[kind]:
                problems.append(f'{key[0]}, {key[1]}: the record gives {e.get(kind, 0)} {kind}, the tool {got[kind]}')
        if got['other']:
            problems.append(f'{key[0]}, {key[1]}: the tool finds {got["other"]} runs it does not count')
    return problems


def served(folder, sources, rec, built=False, s=None):
    """The served files whose bytes differ from the record's SHA-256 that is not null: a list of problems."""
    folder, sources = Path(folder), Path(sources)
    payload = archive.payload(s or common.site(), {'version': rec['version'], 'files': []})
    problems, checked = [], 0
    for e in rec['served_files']:
        name = e['file']
        if e['sha256'] is None:
            continue
        inner = name[len(OFFLINE):] if name.startswith(OFFLINE) else None
        if inner == 'OFFLINE.md':
            problems.append("offline archive: OFFLINE.md lists the source archive's SHA-256, so the record cannot give its own")
            continue
        if not built and (name in offline_files.BUILT or inner in FROM_BUILD):
            continue
        data = payload[inner] if inner in payload else (sources/inner).read_bytes() if inner else (folder/name).read_bytes()
        checked += 1
        if (hashlib.sha256(data).hexdigest(), len(data)) != (e['sha256'], e['size']):
            problems.append(f"{name}: {len(data):,} bytes, SHA-256 {hashlib.sha256(data).hexdigest()}; "
                            f"the record gives {e['size']:,} bytes, {e['sha256']}")
    return checked, problems


def main(argv):
    if argv[:1] == ['served']:
        require(len(argv) in (3, 4) and argv[3:] in ([], ['--built']), __doc__.split('\n\n')[-2])
        checked, problems = served(argv[1], argv[2], record(), built=argv[3:] == ['--built'])
        require(not problems, '\n'.join(problems))
        print(f'{checked} served files have the SHA-256 that the record gives.')
        return
    require(len(argv) in (2, 3) and argv[0] == 'count', __doc__.split('\n\n')[-5])
    rec, where = record(), counted()
    require(rec['sorting']['commit'] == PIN['commit'] and rec['sorting']['sha256'] == PIN['sha256'],
            'The record names another tool than the pinned one')
    with tempfile.TemporaryDirectory() as tmp:
        tool = load(argv[2]) if len(argv) == 3 else fetched(tmp)
        found = count(argv[1], rec, where, tool)
    print(f"{PIN['path']} {tool.VERSION} at {PIN['commit']}, Python {platform.python_version()}, "
          f"unicodedata {unicodedata.unidata_version}; the record was sorted with Python {rec['sorting']['python']}, "
          f"unicodedata {rec['sorting']['unicodedata']}")
    for (copy, name), c in sorted(found.items()):
        print(f"{copy}, {name}: {c['list']} list, {c['unbroken']} unbroken")
    problems = compare(rec, found)
    require(not problems, '\n'.join(problems))
    print('The counts are the ones in the record.')


if __name__ == '__main__':
    main(sys.argv[1:])

# SPDX-License-Identifier: MIT
"""The sorting tool of LC-28's exception, pinned, and a check of the counts in the NVIDIA text record.

LC-28 lets a number or letter list, or an unbroken string, in a copy from a project outside
snowch-labs go without a covering file or a decision. shared's conformance/nvidia_text_shape.py
sorts each run. The release's record, release/nvidia-text/<version>.json, gives the counts per
served file (LC-29). The file <version>.counted.json beside it says where each counted run is:
the served file, the member inside it, which string or text, the first word and the length. It
holds no words.

This module pins the tool by shared commit and SHA-256, as shared's README asks, and sorts those
runs again from a made version folder:

  python3 -B tools/release/lc28_counts.py count FOLDER [TOOL]

FOLDER is the version folder that make.py writes. TOOL is a copy of the tool; without it, the
tool is fetched from raw.githubusercontent.com at the pinned commit. Either way its SHA-256 is
checked before it is loaded. The command fails when a served file differs from the record, when a
run's words are not the measured ones, or when a count differs. It prints counts only.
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

import fetch

ROOT = Path(__file__).resolve().parents[2]
PIN = dict(repository='snowch-labs/course-and-lab-shared', commit='84583401bf6b4d07e5831bc17030843264e19784',
           path='conformance/nvidia_text_shape.py', version='1.0.0', size=6673,
           sha256='fcc67d3b1a168c3a3984ba0a420705c254f76802120bed9e01eddaa4797f33c6')
URL = f"https://raw.githubusercontent.com/{PIN['repository']}/{PIN['commit']}/{PIN['path']}"
WORD = re.compile(r'[a-z0-9]+')
STRING = re.compile(rb'[\x20-\x7e\t\n]{4,}')
NOTICES = {'N1': 'licences/numba.txt', 'N2': 'licences/numba-docstrings.txt'}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def version():
    return json.loads((ROOT/'release'/'site.json').read_text())['version']


def record(v=None, root=ROOT):
    return json.loads((Path(root)/'release'/'nvidia-text'/f'{v or version()}.json').read_text())


def counted(v=None, root=ROOT):
    return json.loads((Path(root)/'release'/'nvidia-text'/f'{v or version()}.counted.json').read_text())


def runs(rec):
    """The record's runs as dicts: n, words, file, line, place, answer, covered_by, notice and the extras."""
    out = []
    for row in rec['runs']:
        r = dict(zip(('n', 'words', 'file', 'line', 'place', 'answer', 'covered_by', 'notice'), row + [None] * (8 - len(row))))
        r['notice'] = NOTICES.get(r.get('notice'))
        if len(row) > 8:
            r.update(row[8])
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
    """The tool at the pinned commit, downloaded into folder and checked."""
    part = Path(folder)/'nvidia_text_shape.py.part'
    fetch.download(fetch.opener(), URL, PIN['size'], PIN['sha256'], part)
    return load(part.rename(Path(folder)/'nvidia_text_shape.py'))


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
    """Sort every counted run again. Return {(copy, served file): Counter of classes}."""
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


def main(argv):
    require(len(argv) in (2, 3) and argv[0] == 'count', __doc__.split('\n\n')[-2])
    rec, where = record(), counted()
    require(rec['sorting']['commit'] == PIN['commit'] and rec['sorting']['sha256'] == PIN['sha256'],
            'The record names another tool than the pinned one')
    with tempfile.TemporaryDirectory() as tmp:
        tool = load(argv[2]) if len(argv) == 3 else fetched(tmp)
        found = count(argv[1], rec, where, tool)
    print(f"{PIN['path']} {tool.VERSION} at {PIN['commit']}, Python {platform.python_version()}, "
          f"unicodedata {unicodedata.unidata_version}; the record was sorted with Python {rec['sorting']['python']}, "
          f"unicodedata {rec['sorting']['unicodedata']}")
    for (copy, served), c in sorted(found.items()):
        print(f"{copy}, {served}: {c['list']} list, {c['unbroken']} unbroken")
    problems = compare(rec, found)
    require(not problems, '\n'.join(problems))
    print('The counts are the ones in the record.')


if __name__ == '__main__':
    main(sys.argv[1:])

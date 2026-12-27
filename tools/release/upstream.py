# SPDX-License-Identifier: MIT
"""Watch Pyodide for a release whose Python has the fixes we wait for.

The runtime takes Python, bzip2 and zlib from Pyodide's own built files
(runtime/sources.json). Org task tracker issue 95 records the owner's choice of
2026-12-27: accept these Python CVEs until a Pyodide release ships a fixed
Python. This check runs weekly (upstream.yml). It reads each Pyodide release
newer than ours from the npm registry, and the Python version in its
pyodide-lock.json. When one has a fixed Python, it opens one issue, or updates
it with the newest such release. It never changes the runtime.

Commands:
  check          print what it finds, and change nothing
  report         as check, then open or update the issue (needs GH_TOKEN and GITHUB_REPOSITORY)
"""
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = 'https://registry.npmjs.org/pyodide'
LOCK = 'https://cdn.jsdelivr.net/npm/pyodide@{}/pyodide-lock.json'
TITLE = 'Pyodide release with a fixed Python'
# The first fixed Python of each line. 3.12.11 and 3.13.4 have the tarfile fixes
# (CVE-2025-4517, CVE-2025-4138, CVE-2025-4330, CVE-2024-12718), which came last.
FIXED = {(3, 12): (3, 12, 11), (3, 13): (3, 13, 4)}
CVES = ('CVE-2024-12254, CVE-2024-12718, CVE-2024-9287, CVE-2025-0938, '
        'CVE-2025-4138, CVE-2025-4330, CVE-2025-4516, CVE-2025-4517')
WAITS = 5, 15, 45


def numbers(version):
    """(0, 29, 5) for '0.29.5'. None for a pre-release such as '0.28.0-alpha.1'."""
    if not re.fullmatch(r'\d+(\.\d+)*', version):
        return None
    return tuple(int(n) for n in version.split('.'))


def fixed(python):
    """Whether this Python version has every fix. A line newer than the table counts as fixed."""
    v = numbers(python)
    if v is None or len(v) < 3:
        return False
    line = v[:2]
    if line in FIXED:
        return v >= FIXED[line]
    return line > max(FIXED)


def ours():
    sources = json.loads((ROOT / 'runtime/sources.json').read_text())['sources']
    return next(s['version'] for s in sources if s['name'] == 'pyodide')


def get(url, opener=urllib.request.urlopen):
    for wait in (*WAITS, None):
        try:
            with opener(urllib.request.Request(url, headers={'User-Agent': 'runtime-gpu-upstream-check'}), timeout=60) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError):
            if wait is None:
                raise
            time.sleep(wait)


def newer(pinned, versions):
    """The release versions newer than ours, oldest first."""
    p = numbers(pinned)
    found = [v for v in versions if numbers(v) and numbers(v) > p]
    return sorted(found, key=numbers)


def scan(pinned, fetch=get):
    """[(pyodide, python, fixed)] for each release newer than ours."""
    out = []
    for v in newer(pinned, fetch(REGISTRY)['versions']):
        python = fetch(LOCK.format(v))['info']['python']
        out.append((v, python, fixed(python)))
    return out


def body(pinned, rows):
    good = [r for r in rows if r[2]]
    lines = [
        f'Pyodide {good[-1][0]} ships Python {good[-1][1]}, which has the fixes that org task tracker issue 95 waits for.',
        f'The runtime has Pyodide {pinned}, with Python 3.12.7. Its CVEs: {CVES}.',
        '',
        'Next: decide whether to move to this Pyodide. A new Python line also means rebuilding numba and llvmlite',
        'for it, and checking NumPy. Check its bzip2 and zlib too: they come from Emscripten\'s ports.',
        '',
        '| Pyodide | Python | Fixed |',
        '|---|---|---|',
    ]
    lines += [f'| {p} | {py} | {"yes" if ok else "no"} |' for p, py, ok in rows]
    lines += ['', 'Written by tools/release/upstream.py. Close this issue when the move is done or decided against.']
    return '\n'.join(lines)


def github(method, path, data=None):
    req = urllib.request.Request(
        'https://api.github.com' + path, method=method,
        data=None if data is None else json.dumps(data).encode(),
        headers={'Authorization': 'Bearer ' + os.environ['GH_TOKEN'],
                 'Accept': 'application/vnd.github+json', 'User-Agent': 'runtime-gpu-upstream-check'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def report(pinned, rows):
    if not any(r[2] for r in rows):
        print('No Pyodide release with a fixed Python yet. Nothing to report.')
        return
    repo = os.environ['GITHUB_REPOSITORY']
    text = body(pinned, rows)
    issues = github('GET', f'/repos/{repo}/issues?state=open&per_page=100')
    mine = next((i for i in issues if i['title'] == TITLE and 'pull_request' not in i), None)
    if mine is None:
        made = github('POST', f'/repos/{repo}/issues', {'title': TITLE, 'body': text})
        print('Opened', made['html_url'])
    elif mine['body'] != text:
        github('PATCH', f'/repos/{repo}/issues/{mine["number"]}', {'body': text})
        print('Updated', mine['html_url'])
    else:
        print('Unchanged', mine['html_url'])


def main(argv):
    if len(argv) != 2 or argv[1] not in ('check', 'report'):
        sys.exit(__doc__)
    pinned = ours()
    rows = scan(pinned)
    print(f'Ours: Pyodide {pinned}')
    for p, py, ok in rows:
        print(f'Pyodide {p}: Python {py}, {"fixed" if ok else "not fixed"}')
    if argv[1] == 'report':
        report(pinned, rows)


if __name__ == '__main__':
    main(sys.argv)

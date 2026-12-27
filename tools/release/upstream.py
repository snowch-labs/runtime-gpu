# SPDX-License-Identifier: MIT
"""Watch Pyodide for a release whose Python has the fixes we wait for.

The runtime takes Python, bzip2 and zlib from Pyodide's own built files
(runtime/sources.json). Org task tracker issue 95 records the owner's choice of
2026-12-27: accept these Python CVEs until a Pyodide release ships a fixed
Python. This check runs weekly (upstream.yml). It reads each Pyodide release
newer than ours from the npm registry, and the Python version in its
pyodide-lock.json. When one has a fixed Python, it opens one issue, or updates
it with the newest such release. Only the workflow's own issues count. Once the
owner closes the issue, it opens a new one only for a newer Python line. When
the runtime's own Python is fixed, it reports nothing. It never changes the runtime.

Commands:
  check          print what it finds, and change nothing
  report         as check, then open or update the issue (needs GH_TOKEN and GITHUB_REPOSITORY)
"""
import http.client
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
BOT_QUERY = 'github-actions%5Bbot%5D'  # pipeline.BOT, the author of the workflow's issues
MARK = re.compile(r'<!-- python lines: ([\d.,]+) -->')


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


def pinned_version(name):
    sources = json.loads((ROOT / 'runtime/sources.json').read_text())['sources']
    return next(s['version'] for s in sources if s['name'] == name)


def ours():
    return pinned_version('pyodide')


def our_python():
    return pinned_version('cpython')


def get(url, opener=urllib.request.urlopen):
    for wait in (*WAITS, None):
        try:
            with opener(urllib.request.Request(url, headers={'User-Agent': 'runtime-gpu-upstream-check'}), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if (e.code < 500 and e.code != 429) or wait is None:
                raise
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead):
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


def line(python):
    """'3.14' for '3.14.2'."""
    return '.'.join(python.split('.')[:2])


def fixed_lines(rows):
    """{'3.13': (pyodide, python)}: for each fixed Python line, its newest Pyodide release."""
    out = {}
    for p, py, ok in rows:  # rows are oldest first, so the newest of each line comes last
        if ok:
            out[line(py)] = (p, py)
    return dict(sorted(out.items(), key=lambda kv: numbers(kv[0])))


def body(pinned, python, rows):
    lines_ = fixed_lines(rows)
    lines = ['A Pyodide release with a fixed Python is out, which org task tracker issue 95 waits for.',
             'The newest release of each fixed Python line (the lowest line is usually the smallest move):', '']
    lines += [f'- Python {ln}: Pyodide {p}, with Python {py}' for ln, (p, py) in lines_.items()]
    lines += [
        '',
        f'The runtime has Pyodide {pinned}, with Python {python}. Its CVEs: {CVES}.',
        '',
        'Next: decide whether to move to one of these. A new Python line also means rebuilding numba and llvmlite',
        'for it, and checking NumPy. Check its bzip2 and zlib too: they come from Emscripten\'s ports.',
        '',
        '| Pyodide | Python | Fixed |',
        '|---|---|---|',
    ]
    lines += [f'| {p} | {py} | {"yes" if ok else "no"} |' for p, py, ok in rows]
    lines += ['', 'Written by tools/release/upstream.py. Close this issue when the move is done or decided against.',
              'A closed issue stays closed until a Python line that no closed issue named is fixed.',
              f'<!-- python lines: {",".join(lines_)} -->']
    return '\n'.join(lines)


def named_lines(text):
    """The Python lines that an issue of this check named, from its hidden last line."""
    m = MARK.search(text or '')
    return set(m.group(1).split(',')) if m else set()


def github(method, path, data=None):
    req = urllib.request.Request(
        'https://api.github.com' + path, method=method,
        data=None if data is None else json.dumps(data).encode(),
        headers={'Authorization': 'Bearer ' + os.environ['GH_TOKEN'],
                 'Accept': 'application/vnd.github+json', 'User-Agent': 'runtime-gpu-upstream-check'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def issues(call, repo):
    """Every issue of this check, open or closed, that the workflow's bot opened, the newest first.

    Only the bot's own issues count, so an issue that somebody else gives the same title is left alone.
    """
    found, page = [], 1
    while True:
        rows = call('GET', f'/repos/{repo}/issues?state=all&creator={BOT_QUERY}&per_page=100&page={page}')
        found += [r for r in rows if r['title'] == TITLE and 'pull_request' not in r]
        if len(rows) < 100:
            return sorted(found, key=lambda r: r['number'], reverse=True)
        page += 1


def report(pinned, python, rows, call=github, repo=None):
    """What it did: 'fixed already', 'nothing', 'opened', 'updated', 'unchanged' or 'closed'."""
    if fixed(python):
        print(f'The runtime has Python {python} already, which is fixed. Nothing to report.')
        return 'fixed already'
    if not any(r[2] for r in rows):
        print('No Pyodide release with a fixed Python yet. Nothing to report.')
        return 'nothing'
    repo = repo or os.environ['GITHUB_REPOSITORY']
    text = body(pinned, python, rows)
    mine = issues(call, repo)
    still = [i for i in mine if i['state'] == 'open']
    if still:
        if still[0]['body'] == text:
            print('Unchanged', still[0]['html_url'])
            return 'unchanged'
        call('PATCH', f'/repos/{repo}/issues/{still[0]["number"]}', {'body': text})
        print('Updated', still[0]['html_url'])
        # An edit sends no notification. A newly fixed line is worth one, so say it in a comment.
        new = [ln for ln in fixed_lines(rows) if ln not in named_lines(still[0]['body'])]
        if new:
            p, py = fixed_lines(rows)[new[0]]
            call('POST', f'/repos/{repo}/issues/{still[0]["number"]}/comments',
                 {'body': f'Newly fixed: Python {", ".join(new)}. The smallest move: Pyodide {p}, with Python {py}.'})
        return 'updated'
    # The owner closed it: done, or decided against. Ask again only for a fixed line that no closed issue named.
    if mine:
        named = set().union(*(named_lines(i['body']) for i in mine))
        if set(fixed_lines(rows)) <= named:
            print(f'Closed issues named Python {", ".join(sorted(named, key=numbers))}. No other line is fixed.')
            return 'closed'
    made = call('POST', f'/repos/{repo}/issues', {'title': TITLE, 'body': text})
    print('Opened', made['html_url'])
    return 'opened'


def main(argv):
    if len(argv) != 2 or argv[1] not in ('check', 'report'):
        sys.exit(__doc__)
    pinned, python = ours(), our_python()
    rows = scan(pinned)
    print(f'Ours: Pyodide {pinned}, Python {python}')
    for p, py, ok in rows:
        print(f'Pyodide {p}: Python {py}, {"fixed" if ok else "not fixed"}')
    if argv[1] == 'report':
        report(pinned, python, rows)


if __name__ == '__main__':
    main(sys.argv)

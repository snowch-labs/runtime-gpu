# SPDX-License-Identifier: MIT
"""Make the NVIDIA text record again from where its runs are (LC-29), and check it.

release/nvidia-text/<version>.json is the record. Its listed runs are in <version>.runs.json, which
the record names by size and SHA-256 (runs_file). <version>.listed.json beside them says where each
listed run is in the served files: the served file, the member inside it, which string or text, the
first word, the length and 16 hex digits of the SHA-256 of the words. <version>.counted.json does the
same for the counted runs. None of these files holds a word of a run, and neither does this tool's
output: it prints run numbers, counts and places only.

From those places, the made version folder and the source archives, this tool works out:

- where each listed run starts in its copy's source: the line, and the word in that line when
  another listed run starts in the same line. Where the words stand more than once in the file, the
  place whose surrounding words match the served text is taken; for a .pyc string, a place inside the
  code object that holds the string. Runs with the same words in one served unit take the best
  places in the order the served file holds them. A run whose words are all numbers and match the
  source by their numbers alone, with no matching word around them, is given at its place in the
  served file (by_numbers). start_marks says which runs share one place of the source, and how many
  alike places the served order chose among;
- the SHA-256 and size of each served file that the record does not give as null;
- the runs and counts per served file, and the totals.

  python3 -B tools/release/lc29_record.py check FOLDER SOURCES
  python3 -B tools/release/lc29_record.py write FOLDER SOURCES [--copy NEW=ORIGINAL]... [--measured FILE]

FOLDER is the version folder that make.py writes. SOURCES holds the source archives (out/source, or
the release's sources). check fails when the record differs from what the tool gives. write writes
the record and listed.json again. Run either with the Python that reads the served .pyc files (3.12).

--copy NEW=ORIGINAL: the served file NEW has the bytes of ORIGINAL, which the record lists. NEW's runs
are ORIGINAL's, with new numbers, and its file in the runtime's own copy is NEW. A run of ORIGINAL
that an owner's decision answers becomes "P": pending, as no decision names the new run yet.

--measured FILE: a measurement of some served files, in the form below. Their runs replace the
record's runs in those files. A run with the same words as a run there before, in the same order,
keeps that run's number and answer. Other runs get new numbers, and the answer the measurement gives
(C with covered_by and notice, or L), else the answer of a run with the same words in that file,
else P. FILE is JSON: {"runs": [{"served_file", "member", "unit", "first", "words", "seq16", "page",
"section", and optionally "copy" and "file" (the source path), "answer", "covered_by", "notice"}]}.

How a release makes its record:
1. Measure every served and offline-archive file against the NVIDIA pages (shared's LC-28). This is not
   done here: it needs the pages, which are NVIDIA's documentation and must not be stored in this
   repository, and the measurement's working files hold the matched words. What it gives to this tool
   (FILE above) holds places and hashes only.
2. Find the source file of each run, and the open NVIDIA file that covers it, as the measurement does.
   That needs NVIDIA's repositories, not this one.
3. Give the owner the runs that are answered P. Their decisions go into the record's decisions and
   answers.
4. Run write with the made folder and the source archives, then check, lc28_counts.py count and
   lc28_counts.py served.
"""
import collections
import hashlib
import io
import json
import marshal
from pathlib import Path
import re
import sys
import tarfile
import types
import zipfile

import archive
import common
import lc28_counts

ROOT = lc28_counts.ROOT
OFFLINE = lc28_counts.OFFLINE
WORD = lc28_counts.WORD
WORDB = re.compile(rb'[a-z0-9]+')
STRING = lc28_counts.STRING
CONTEXT = 400            # words compared on each side of a place
NOTICE = {'C': 'covered', 'L': 'licence_text', 'P': 'pending'}
COUNT_KEYS = ('runs', 'covered', 'licence_text', 'counted_list', 'counted_unbroken', 'decided', 'pending')
PENDING = "Pending: no decision names this run yet. The owner decides it before the release."
require = lc28_counts.require


def path(v, kind, root=ROOT):
    return Path(root)/'release'/'nvidia-text'/(f'{v}.json' if kind == 'record' else f'{v}.{kind}.json')


def listed(v=None, root=ROOT):
    return json.loads(path(v or lc28_counts.version(), 'listed', root).read_text())


def seq16(words):
    return hashlib.sha256(' '.join(words).encode()).hexdigest()[:16]


def spans(ns):
    """Run numbers as single numbers and [first, last]."""
    out = []
    for n in sorted(ns):
        if out and out[-1][1] == n - 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return [a if a == b else [a, b] for a, b in out]


# ---- the served files and their units ------------------------------------------------------------

def pyc_units(data):
    """The str constants of a .pyc in the measurement's order, each with the code object that holds it."""
    out = []

    def walk(x, code):
        if isinstance(x, str):
            out.append((x, code))
        elif isinstance(x, types.CodeType):
            for c in x.co_consts:
                walk(c, x)
        elif isinstance(x, (tuple, frozenset)):
            for c in x:
                walk(c, code)
    top = marshal.loads(data[16:])
    walk(top, top)
    return out


def units(data, name):
    """(text, code object or None, kind) for each string or text, as lc28_counts.units() numbers them."""
    if name.endswith('.pyc'):
        return [(u, code, 'pyc') for u, code in pyc_units(data)]
    found = lc28_counts.units(data, name)
    kind = 'text' if len(found) == 1 and found[0] == data.decode(errors='replace') else 'binary'
    return [(u, None, kind) for u in found]


class Served:
    """The bytes of served files, their members and units: the made folder, the offline archive's own files
    as archive.py makes them, and the source files the release offers."""

    def __init__(self, folder, sources, version, s=None):
        self.folder, self.sources = Path(folder), Path(sources)
        self.payload = archive.payload(s or common.site(), {'version': version, 'files': []})
        self.cache = {}

    def file(self, name):
        if name.startswith(OFFLINE):
            inner = name[len(OFFLINE):]
            return self.payload[inner] if inner in self.payload else (self.sources/inner).read_bytes()
        return (self.folder/name).read_bytes()

    def unit(self, name, member, index):
        key = (name, member)
        if key not in self.cache:
            data, inner = self.file(name), name
            for part in member.split('!') if member else []:
                data, inner = zipfile.ZipFile(io.BytesIO(data)).read(part), part
            self.cache[key] = units(data, inner)
        return self.cache[key][index]


class Sources:
    """A copy's source files: the runtime's own from this repository, the others from their source archives."""

    def __init__(self, rec, sources, root=ROOT):
        self.root, self.sources, self.files = Path(root), Path(sources), {}
        self.copies = {c['project'] + ' ' + c['version']: c for c in rec['copies']}

    def read(self, copy, name):
        c = self.copies[copy]
        if c['project'] == 'runtime-gpu':
            return (self.root/name).read_bytes()
        if copy not in self.files:
            want = {row[1] for row in c['files']}
            top, got = c.get('top', ''), {}
            with tarfile.open(self.sources/c['source_archive']['file'], 'r|*') as t:
                for m in t:
                    if not m.isfile():
                        continue
                    key = m.name[len(top):] if top and m.name.startswith(top) else m.name.split('/', 1)[-1] if not top else None
                    if key in want:
                        got[key] = t.extractfile(m).read()
            require(set(got) == want, f'{copy}: the source archive lacks {sorted(want - set(got))[:3]}')
            self.files[copy] = got
        return self.files[copy][name]


# ---- where a run starts --------------------------------------------------------------------------

def tokens(data):
    low = data.lower()
    found = list(WORDB.finditer(low))
    return [m.group(0) for m in found], [m.start() for m in found], low


def line_and_word(low, pos):
    start = low.rfind(b'\n', 0, pos) + 1
    return low.count(b'\n', 0, pos) + 1, len(WORDB.findall(low[start:pos])) + 1


def context(ut, ui, st, si, length, k=CONTEXT):
    """How many words around the two places are the same, up to k on each side."""
    score = 0
    for d in range(1, k + 1):
        if ui - d < 0 or si - d < 0 or ut[ui - d] != st[si - d]:
            break
        score += 1
    for d in range(k):
        a, b = ui + length + d, si + length + d
        if a >= len(ut) or b >= len(st) or ut[a] != st[b]:
            break
        score += 1
    return score


def code_lines(co):
    """The lines of a code object, and those of the code objects directly in it."""
    def span(c):
        lines = [c.co_firstlineno] + [x for _, _, x in c.co_lines() if x is not None]
        return min(lines), max(lines)
    return span(co), [span(c) for c in co.co_consts if isinstance(c, types.CodeType)]


def best_places(unit, first, length, src, code=None):
    """The places in src where the run's words stand, and the best of them by their surrounding words."""
    ut = [w.encode() for w in WORD.findall(unit.lower())]
    words = ut[first:first + length]
    st, pos, low = tokens(src)
    found = [i for i in range(len(st) - length + 1) if st[i] == words[0] and st[i:i + length] == words]
    require(found, 'the words are not in the source file')
    how, places = 'context', found
    if code is not None:
        (lo, hi), nested = code_lines(code)
        line = lambda i: low.count(b'\n', 0, pos[i]) + 1
        inside = [i for i in found if lo <= line(i) <= hi and not any(a <= line(i) <= b for a, b in nested)]
        if inside:
            how, places = 'code object', inside
    if unit.encode('utf-8', 'surrogateescape') == src and first in found:
        how, places = 'same file', [first]
    scores = {i: context(ut, first, st, i, length) for i in places}
    top = max(scores.values())
    return dict(words=tuple(words), tied=[i for i in places if scores[i] == top], how=how, score=top, pos=pos, low=low)


def starts(rec, where, served, sources):
    """{n: place} for each listed run. A place has the file (an F id, or a served file's name), line, word,
    alike, same_place and by_numbers. A run in a binary with no source line keeps line None."""
    rows = {r[0]: r for r in rec['runs']}
    files = {row[0]: (c['project'] + ' ' + c['version'], row[1]) for c in rec['copies'] for row in c['files']}
    numbers = lc28_counts.spans(rec.get('start_marks', {}).get('by_numbers', []))
    out, groups = {}, collections.defaultdict(list)
    for g in where['groups']:
        for n, unit, first, length, sha in g['runs']:
            text, code, kind = served.unit(g['served_file'], g['member'], unit)
            words = WORD.findall(text.lower())[first:first + length]
            require(len(words) == length and seq16(words) == sha, f'Run {n}: the words at its place are not the measured ones')
            row = rows[n]
            if row[2] in files and n not in numbers:
                copy, name = files[row[2]]
                try:
                    p = best_places(text, first, length, sources.read(copy, name), code)
                except SystemExit as e:
                    raise SystemExit(f'Run {n}: {e}') from None
                if kind == 'text' and p['how'] == 'context' and p['score'] == 0 and all(w.isdigit() for w in words):
                    out[n] = served_place(g['served_file'], text, first, kind, by_numbers=True)
                    continue
                groups[(copy, name, p['words'], g['served_file'], g['member'])].append((unit, first, n, p))
                out[n] = dict(file=row[2], by_numbers=False)
            else:
                out[n] = served_place(g['served_file'], text, first, kind, by_numbers=n in numbers)
    for (copy, name, _, _, _), runs in groups.items():
        used, last = collections.Counter(), -1
        for unit, first, n, p in sorted(runs, key=lambda x: x[:3]):
            free = [i for i in p['tied'] if not used[i]]
            i = next((i for i in free if i > last), free[0] if free else p['tied'][-1])
            used[i] += 1
            last = i
            line, word = line_and_word(p['low'], p['pos'][i])
            out[n].update(line=line, word=word, at=(copy, name, i), alike=len(p['tied']), how=p['how'])
    at = collections.Counter(p.get('at') for p in out.values() if p.get('at'))
    for p in out.values():
        p['same_place'] = at[p['at']] > 1 if p.get('at') else False
    return out


def served_place(served_file, text, first, kind, by_numbers=False):
    """A run with no source line: its line and word in a served text file, or no line in a binary or .pyc."""
    place = dict(file=served_file, line=None, word=None, by_numbers=by_numbers, alike=1, same_place=False)
    if kind == 'text':
        low = text.lower()
        pos = list(WORD.finditer(low))[first].start()
        start = low.rfind('\n', 0, pos) + 1
        place.update(line=low.count('\n', 0, pos) + 1, word=len(WORD.findall(low[start:pos])) + 1)
    return place


# ---- the record -----------------------------------------------------------------------------------

def page_of(rec, row):
    return rec['places'][row[4]][0]


def served_id(rec, name):
    ids = rec.setdefault('served_ids', {})
    for k, v in ids.items():
        if v == name:
            return k
    k = f'S{len(ids) + 1}'
    ids[k] = name
    return k


def set_starts(rec, placed):
    """Put each run's start into its row, and write start_marks."""
    rows = rec['runs']
    names = rec.get('served_ids', {})
    key = {}
    for row in rows:
        p = placed[row[0]]
        row[2] = p['file'] if p['file'] in {r[0] for c in rec['copies'] for r in c['files']} else served_id(rec, p['file'])
        key[row[0]] = (row[2], p['line'], row[1], page_of(rec, row))
    count = collections.Counter(key.values())
    for row in rows:
        p = placed[row[0]]
        row[3] = [p['line'], p['word']] if p['line'] is not None and (count[key[row[0]]] > 1 or p['same_place']) else p['line']
    alike = collections.defaultdict(list)
    for n, p in placed.items():
        if p['alike'] > 1:
            alike[p['alike']].append(n)
    rec['start_marks'] = {'same_place': spans(n for n, p in placed.items() if p['same_place']),
                          'alike': {str(k): spans(v) for k, v in sorted(alike.items())},
                          'by_numbers': spans(n for n, p in placed.items() if p['by_numbers'])}
    used = {row[2] for row in rows}
    rec['served_ids'] = {k: v for k, v in names.items() if k in used} if names else rec.get('served_ids', {})


def own_copy(rec):
    return next(c for c in rec['copies'] if c['project'] == 'runtime-gpu')


def next_file_id(rec):
    return f"F{max(int(r[0][1:]) for c in rec['copies'] for r in c['files']) + 1}"


def add_own_file(rec, name, like, root=ROOT):
    """A row for a file of the runtime's own copy that ships at its own path, built as `like` is."""
    c = own_copy(rec)
    for row in c['files']:
        if row[1] == name:
            return row[0]
    proto = next(r for r in c['files'] if r[1] == like)
    row = [next_file_id(rec), name, hashlib.sha256((Path(root)/name).read_bytes()).hexdigest(), proto[3], proto[4]]
    c['files'].append(row)
    c['files'].sort(key=lambda r: r[1])
    c['shipped_in'] = sorted(set(c['shipped_in']) | {name})
    return row[0]


def copy_runs(rec, where, new, original, served, root=ROOT):
    """NEW has ORIGINAL's bytes: list ORIGINAL's runs again for NEW, with new numbers."""
    require(served.file(new) == served.file(original), f'{new} does not have the bytes of {original}')
    require(not any(g['served_file'] == new for g in where['groups']), f'{new} is listed already')
    rows = {r[0]: r for r in rec['runs']}
    own = {r[0]: r[1] for r in own_copy(rec)['files']}
    nxt = max([max(rows)] + [r[0] for g in where_counted(root, rec) for r in g['runs']]) + 1
    added = []
    for g in [g for g in where['groups'] if g['served_file'] == original]:
        runs = []
        for n, unit, first, length, sha in sorted(g['runs']):
            row = json.loads(json.dumps(rows[n]))
            row[0] = nxt
            if own.get(row[2]) == original:
                row[2] = add_own_file(rec, new, original, root)
            extra = row[8] if len(row) > 8 else {}
            if row[5] not in ('C', 'L'):
                row[5] = 'P'
            while len(row) < 8:
                row.append(None)
            row[8:] = [dict(extra, copy_of=n)]
            rec['runs'].append(row)
            runs.append([nxt, unit, first, length, sha])
            added.append(nxt)
            nxt += 1
        where['groups'].append(dict(served_file=new, member=g['member'], runs=runs))
    return added


def where_counted(root, rec):
    p = path(rec['version'], 'counted', root)
    return json.loads(p.read_text())['groups'] if p.exists() else []


def place_id(rec, page, section):
    for k, v in rec['places'].items():
        if v == [page, section]:
            return k
    require(page in rec['pages'], f'{page} is not in pages')
    k = f"X{max(int(x[1:]) for x in rec['places']) + 1}"
    rec['places'][k] = [page, section]
    return k


def merge(rec, where, measured, root=ROOT):
    """Replace the runs of the measured served files. Returns (kept, added, dropped) run numbers."""
    rows = {r[0]: r for r in rec['runs']}
    files = {(c['project'] + ' ' + c['version'], r[1]): r[0] for c in rec['copies'] for r in c['files']}
    own = {r[1]: r[0] for r in own_copy(rec)['files']}
    nxt = max([max(rows)] + [r[0] for g in where_counted(root, rec) for r in g['runs']]) + 1
    by_file = collections.defaultdict(list)
    for m in measured['runs']:
        by_file[m['served_file']].append(m)
    kept, added, dropped = [], [], []
    for name, ms in by_file.items():
        before = collections.defaultdict(list)
        for g in [g for g in where['groups'] if g['served_file'] == name]:
            for r in sorted(g['runs'], key=lambda r: (r[1], r[2])):
                before[r[4]].append(rows[r[0]])
        where['groups'] = [g for g in where['groups'] if g['served_file'] != name]
        old_numbers = {row[0] for rs in before.values() for row in rs}
        groups = collections.OrderedDict()
        for m in sorted(ms, key=lambda m: (m['member'] or '', m['unit'], m['first'])):
            same = before.get(m['seq16'], [])
            free = [row for row in same if row[0] in old_numbers]
            if free:
                row = free[0]
                old_numbers.discard(row[0])
                kept.append(row[0])
            else:
                if m.get('copy') and m.get('file'):
                    f = files[(m['copy'], m['file'])]
                elif name in own:
                    f = own[name]
                else:
                    f = name
                if m.get('answer') in ('C', 'L'):
                    answer, covered, notice = m['answer'], m.get('covered_by'), m.get('notice')
                elif same:
                    answer, covered, notice = same[0][5], same[0][6] if len(same[0]) > 6 else None, same[0][7] if len(same[0]) > 7 else None
                else:
                    answer, covered, notice = 'P', None, None
                row = [nxt, m['words'], f, None, place_id(rec, m['page'], m['section']), answer, covered, notice]
                while row[-1] is None:
                    row.pop()
                rec['runs'].append(row)
                added.append(nxt)
                nxt += 1
            groups.setdefault(m['member'], []).append([row[0], m['unit'], m['first'], m['words'], m['seq16']])
        for member, runs in groups.items():
            where['groups'].append(dict(served_file=name, member=member, runs=runs))
        dropped += sorted(old_numbers)
    rec['runs'] = [r for r in rec['runs'] if r[0] not in set(dropped)]
    return kept, added, dropped


def folder_names(folder):
    folder = Path(folder)
    return sorted(str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file())


def refresh(rec, where, served, folder, root=ROOT):
    """The SHA-256s of the runtime's own files and of the served files, the counts per served file, and the totals."""
    for row in own_copy(rec)['files']:
        row[2] = hashlib.sha256((Path(root)/row[1]).read_bytes()).hexdigest()
    entries = {e['file']: e for e in rec['served_files']}
    for name in folder_names(folder):
        if name not in entries:
            entries[name] = {'file': name, 'sha256': '', 'size': 0}
    table = sorted((e for e in entries.values() if not e['file'].startswith(OFFLINE)), key=lambda e: e['file'])
    table += [e for e in rec['served_files'] if e['file'].startswith(OFFLINE)]
    rows = {r[0]: r for r in rec['runs']}
    tab = collections.defaultdict(collections.Counter)
    for g in where['groups']:
        for r in g['runs']:
            answer = rows[r[0]][5]
            tab[g['served_file']]['runs'] += 1
            tab[g['served_file']][NOTICE.get(answer, 'covered' if answer == 'C' else 'decided')] += 1
    for e in rec['per_file']['files']:
        for kind in ('list', 'unbroken'):
            tab[e['served_file']]['runs'] += e[kind]
            tab[e['served_file']]['counted_' + kind] += e[kind]
    for e in table:
        if e['sha256'] is not None:
            data = served.file(e['file'])
            e['sha256'], e['size'] = hashlib.sha256(data).hexdigest(), len(data)
        e.pop('counts', None)
        t = tab.get(e['file'])
        if t:
            e['counts'] = {k: t[k] for k in COUNT_KEYS if t[k]}
    require(set(tab) <= {e['file'] for e in table}, 'a run is in a file the record does not list')
    rec['served_files'] = table
    shas = {e['file']: e['sha256'] for e in table}
    for e in rec['per_file']['files']:
        e['sha256'] = shas[e['served_file']]
    answers = collections.Counter(r[5] for r in rec['runs'])
    notices = collections.Counter(r[7] for r in rec['runs'] if len(r) > 7 and r[7])
    t = rec['totals']
    t['runs_listed'] = len(rec['runs'])
    t['covered'], t['licence_text'] = answers['C'], answers['L']
    t['owner_decision'] = len(rec['runs']) - answers['C'] - answers['L'] - answers['P']
    if answers['P'] or 'pending' in t:
        t['pending'] = answers['P']
    t['counted_list'] = sum(e['list'] for e in rec['per_file']['files'])
    t['counted_unbroken'] = sum(e['unbroken'] for e in rec['per_file']['files'])
    for code, name in rec_notices(rec).items():
        t['notice_in_' + name.split('/')[-1]] = notices[code]
    t['fallback_F1'] = sum(1 for r in rec['runs'] if len(r) > 8 and r[8].get('fallback') == 'F1')
    t['reworded_before_release'] = len(rec['reworded_before_release']['runs'])
    t['runs_in_all'] = t['runs_listed'] + t['counted_list'] + t['counted_unbroken']
    if answers['P']:
        rec['answers']['P'] = PENDING
    rec['runs'].sort(key=lambda r: r[0])
    where['groups'].sort(key=lambda g: (g['served_file'], g['member'] or ''))
    for g in where['groups']:
        g['runs'].sort()


def rec_notices(rec):
    return {k: v for k, v in rec['answers'].items() if k.startswith('N')}


# ---- writing --------------------------------------------------------------------------------------

def dump(rec):
    """The record and its runs file, as the release keeps them: short objects on one line, one run per line."""
    def flat(v):
        return (not isinstance(v, (dict, list)) or (isinstance(v, list) and all(not isinstance(z, (dict, list)) for z in v))
                or (isinstance(v, dict) and all(not isinstance(z, (dict, list)) for z in v.values())))

    def out(x, ind):
        pad = ' ' * ind
        if isinstance(x, dict) and x and ind >= 2 and all(flat(v) for v in x.values()) and len(json.dumps(x)) < 400:
            return json.dumps(x, ensure_ascii=False)
        if isinstance(x, dict) and x:
            return '{\n' + ',\n'.join(pad + ' ' + json.dumps(k) + ': ' + out(v, ind + 1) for k, v in x.items()) + '\n' + pad + '}'
        if (isinstance(x, list) and x and all(isinstance(y, (dict, list)) for y in x)
                and not all(isinstance(y, list) and y and all(not isinstance(z, (dict, list)) for z in y) for y in x)):
            return '[\n' + ',\n'.join(pad + ' ' + out(v, ind + 1) for v in x) + '\n' + pad + ']'
        if isinstance(x, list) and x and all(isinstance(y, list) for y in x):
            return '[\n' + ',\n'.join(json.dumps(v, ensure_ascii=False) for v in x) + '\n' + pad + ']'
        return json.dumps(x, ensure_ascii=False)
    lines = ',\n'.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) for r in rec['runs'])
    runs = ('{\n "about": ' + json.dumps(RUNS_ABOUT) + ',\n "record": ' + json.dumps(rec['version'] + '.json')
            + ',\n "runs": [\n' + lines + '\n ]\n}\n')
    data = runs.encode()
    body = {k: v for k, v in rec.items() if k not in ('runs', 'runs_file')}
    body['runs_file'] = {'file': rec['version'] + '.runs.json', 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    return out(body, 0) + '\n', runs


RUNS_ABOUT = ("The runs that the NVIDIA text record beside this file lists, one per line, in the form its runs_fields gives. "
              "The record names this file by size and SHA-256. No words.")


LISTED_ABOUT = ("Where each run that the record lists is, for tools/release/lc29_record.py to find its start again. No words. "
                "Each group is a served file and the member inside it (! between the members of nested zips). Each run is a row: "
                "n, which string or text of that file (0 for a text file; for a .pyc its str constants, in order; for a binary its "
                "runs of 4 or more printable ASCII characters), the first word and the number of words (words are runs of a-z and "
                "0-9 after lowercasing), and the first 16 hex digits of the SHA-256 of the words joined by one space.")


def dump_where(where, about=LISTED_ABOUT):
    groups = [' {"served_file": %s, "member": %s, "runs": [\n%s\n ]}' % (
        json.dumps(g['served_file']), json.dumps(g['member']), ',\n'.join(json.dumps(r, separators=(',', ':')) for r in g['runs']))
        for g in where['groups']]
    return '{\n "about": ' + json.dumps(about) + ',\n "groups": [\n' + ',\n'.join(groups) + '\n ]\n}\n'


def make(rec, where, folder, sources, copies=(), measured=None, root=ROOT, s=None):
    """The record and listed.json as this tool gives them. rec and where are changed in place."""
    served = Served(folder, sources, rec['version'], s)
    notes = []
    if measured:
        kept, added, dropped = merge(rec, where, measured, root)
        notes.append(f'measured: {len(kept)} runs kept, {len(added)} new, {len(dropped)} gone {spans(dropped)}')
    for new, original in copies:
        added = copy_runs(rec, where, new, original, served, root)
        notes.append(f'{new}: {len(added)} runs as in {original}, {spans(added)}')
    placed = starts(rec, where, served, Sources(rec, sources, root))
    require(set(placed) == {r[0] for r in rec['runs']}, 'listed.json and the record do not list the same runs')
    set_starts(rec, placed)
    refresh(rec, where, served, folder, root)
    return notes


def differences(a, b):
    """The keys, and run numbers, where two records differ."""
    out = [k for k in sorted(set(a) | set(b)) if k not in ('runs', 'runs_file') and a.get(k) != b.get(k)]
    ra, rb = {r[0]: r for r in a['runs']}, {r[0]: r for r in b['runs']}
    runs = sorted(n for n in set(ra) | set(rb) if ra.get(n) != rb.get(n))
    if runs:
        out.append(f'runs {spans(runs)[:20]}')
    return out


def usage():
    return next(p for p in __doc__.split('\n\n') if 'lc29_record.py check' in p)


def main(argv, root=ROOT):
    if argv[:1] in (['--help'], ['-h']):
        print(__doc__)
        return
    if len(argv) < 3 or argv[0] not in ('check', 'write'):
        raise SystemExit(usage())
    command, folder, sources, rest = argv[0], argv[1], argv[2], argv[3:]
    copies, measured = [], None
    while rest:
        flag = rest.pop(0)
        require(rest and flag in ('--copy', '--measured') and command == 'write', 'Unknown argument ' + flag)
        value = rest.pop(0)
        if flag == '--copy':
            require('=' in value, '--copy NEW=ORIGINAL')
            copies.append(tuple(value.split('=', 1)))
        else:
            measured = json.loads(Path(value).read_text())
    v = lc28_counts.version()
    before = (path(v, 'record', root).read_text(), path(v, 'runs', root).read_text())
    original = lc28_counts.record(v, root)
    rec, where = json.loads(json.dumps(original)), listed(v, root)
    for note in make(rec, where, folder, sources, copies, measured, root):
        print(note)
    text = dump(rec)
    if command == 'write':
        path(v, 'record', root).write_text(text[0])
        path(v, 'runs', root).write_text(text[1])
        path(v, 'listed', root).write_text(dump_where(where))
        print(f"{path(v, 'record', root).name}: {len(text[0].encode()):,} bytes; {path(v, 'runs', root).name}: "
              f"{len(text[1].encode()):,} bytes, {rec['totals']['runs_listed']} runs listed")
        return
    problems = differences(original, rec)
    if text != before and not problems:
        problems = ['the record is not in the form this tool writes']
    if dump_where(where) != path(v, 'listed', root).read_text():
        problems.append('listed.json is not in the form this tool writes')
    require(not problems, 'The record differs from what this tool gives: ' + '; '.join(problems))
    print(f"The record is what this tool gives: {rec['totals']['runs_listed']} runs listed, each at its own start.")


if __name__ == '__main__':
    main(sys.argv[1:])

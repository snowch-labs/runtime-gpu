# SPDX-License-Identifier: MIT
"""The NVIDIA text record of the current version (LC-29), and the pinned sorting tool of LC-28.

The tests here need no network and no built files. CI's build job runs
`lc28_counts.py count` on the version folder it makes, with the tool fetched at the pinned commit:
that is the check that the record's counts are what the pinned tool gives."""
import collections
import hashlib
import io
import json
import marshal
from pathlib import Path
import tempfile
import unittest
import zipfile

import archive
import lc28_counts as nt
import offline_files

REC = nt.record()
WHERE = nt.counted()
RUNS = nt.runs(REC)

STUB = '''VERSION = "9.9.9"
def span_of(text, first, count):
    import re
    w = list(re.finditer(r"[a-z0-9]+", text.lower()))[first:first + count]
    return text[w[0].start():w[-1].end()]
def classify(span):
    return "unbroken" if " " not in span else "list" if all(len(x) < 3 for x in span.split()) else "other"
'''


def stub(folder):
    path = Path(folder)/'tool.py'
    path.write_text(STUB)
    pin = dict(nt.PIN, version='9.9.9', sha256=hashlib.sha256(STUB.encode()).hexdigest())
    return nt.load(path, pin)


def seq(text, first, count):
    words = nt.WORD.findall(text.lower())[first:first + count]
    return hashlib.sha256(' '.join(words).encode()).hexdigest()[:16]


class Record(unittest.TestCase):
    def test_it_names_the_pinned_tool(self):
        for key in ('repository', 'commit', 'path', 'version', 'sha256'):
            self.assertEqual(REC['sorting'][key], nt.PIN[key], key)
            self.assertEqual(REC['per_file']['tool'][key], nt.PIN[key], key)
        self.assertEqual(REC['rule']['commit'], nt.PIN['commit'])
        self.assertEqual(REC['version'], nt.version())

    def test_it_covers_every_file_of_the_version_folder_and_the_offline_archive(self):
        licences = sorted(str(p.relative_to(nt.ROOT)) for p in (nt.ROOT/'licences').rglob('*') if p.is_file())
        folder = {*offline_files.SCRIPTS, *offline_files.PYTHON, *offline_files.BUILT, offline_files.FRAME,
                  offline_files.MANIFEST, 'index.html', 'SHA256SUMS', 'licences/MIT.txt', *licences}
        names = [e['file'] for e in REC['served_files']]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual({n for n in names if not n.startswith('offline archive: ')}, folder)
        offline = {n[len('offline archive: '):] for n in names if n.startswith('offline archive: ')}
        self.assertLessEqual(set(archive.PAYLOAD), offline)
        self.assertFalse({n for n in names if n.endswith(('.tar.gz', '.tar.xz', '.tar', '.zip')) and n.startswith('offline')})

    def test_served_files_that_git_holds_have_their_sha256_at_this_commit(self):
        paths = {'timeline.py': 'runtime/python/timeline.py', 'linux/gpu.h': 'runtime/recipes/gpgpu-sim-linux/programs/gpu.h',
                 'numba-runtime.py': 'runtime/python/numba-runtime.py', 'cpu-runner.py': 'runtime/python/cpu-runner.py'}
        paths.update({e['file']: e['file'] for e in REC['served_files'] if e['file'].startswith('licences/') and e['file'] != 'licences/MIT.txt'})
        for e in REC['served_files']:
            if e['file'] in paths:
                data = (nt.ROOT/paths[e['file']]).read_bytes()
                self.assertEqual((e['sha256'], e['size']), (hashlib.sha256(data).hexdigest(), len(data)), e['file'])
        built = {b['file']: b['sha256'] for b in json.loads((nt.ROOT/'release'/'assets.json').read_text())['built']}
        for e in REC['served_files']:
            if e['file'] in built and e['file'] not in offline_files.DIRECTED:
                self.assertEqual(e['sha256'], built[e['file']], e['file'])

    def test_the_offline_files_made_here_have_their_sha256(self):
        # archive.payload makes start.html and preview.py from this commit alone. OFFLINE.md lists the source
        # archive, which holds this record, so the record cannot give its SHA-256.
        served = {e['file']: e for e in REC['served_files']}
        made = archive.payload(archive.common.site(), {'version': REC['version'], 'files': []})
        for name, data in made.items():
            e = served[nt.OFFLINE + name]
            if name == 'OFFLINE.md':
                self.assertIsNone(e['sha256'])
                self.assertIn('source archive', e['sha256_note'])
            else:
                self.assertEqual((e['sha256'], e['size']), (hashlib.sha256(data).hexdigest(), len(data)), name)
        for name in ('index.html', 'frame.html', 'SHA256SUMS', offline_files.MANIFEST):
            self.assertIsNone(served[name]['sha256'], name)

    def test_two_listed_runs_share_a_start_only_when_they_start_at_one_place(self):
        # A run's place is its file, line, word in the line (or offset), length and page. Two listed runs
        # may have the same place only when the measurement found them at one place of the source,
        # which start_marks.same_place says. A run marked so shares its start with another run.
        at = collections.defaultdict(list)
        for r in RUNS:
            start = (r['file'], r['line'], r['word'], r.get('offset'))
            at[start].append(r)
            self.assertFalse(r['line'] is None and r.get('offset') is None, r['n'])
        for runs in at.values():
            places = collections.Counter((r['words'], REC['places'][r['place']][0]) for r in runs)
            for r in runs:
                if places[(r['words'], REC['places'][r['place']][0])] > 1:
                    self.assertTrue(r['same_place'], r['n'])
                if r['same_place']:
                    self.assertGreater(len(runs), 1, r['n'])
        self.assertTrue(all(isinstance(r['line'], int) for r in RUNS if r['line'] is not None))

    def test_served_finds_a_sha256_that_is_not_the_made_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, sources = Path(tmp)/'v', Path(tmp)/'s'
            folder.mkdir(), sources.mkdir()
            (folder/'a.mjs').write_bytes(b'a')
            (folder/'worker.mjs').write_bytes(b'built')
            (sources/'BUILD.md').write_bytes(b'b')
            made = archive.payload(archive.common.site(), {'version': REC['version'], 'files': []})
            entry = lambda name, data: dict(file=name, sha256=hashlib.sha256(data).hexdigest(), size=len(data))
            rec = dict(version=REC['version'], served_files=[
                entry('a.mjs', b'a'), entry('worker.mjs', b'other'), dict(file='index.html', sha256=None, size=None),
                entry(nt.OFFLINE + 'start.html', made['start.html']), entry(nt.OFFLINE + 'BUILD.md', b'b')])
            self.assertEqual(nt.served(folder, sources, rec), (2, []))
            checked, problems = nt.served(folder, sources, rec, built=True)
            self.assertEqual(checked, 4)
            self.assertEqual(len(problems), 1)
            self.assertTrue(problems[0].startswith('worker.mjs: 5 bytes'))
            rec['served_files'][3] = entry(nt.OFFLINE + 'start.html', b'rc.8')
            rec['served_files'].append(entry(nt.OFFLINE + 'OFFLINE.md', b'x'))
            checked, problems = nt.served(folder, sources, rec)
            self.assertEqual(len(problems), 2)
            self.assertTrue(problems[0].startswith('offline archive: start.html: 3,414 bytes'))
            self.assertTrue(problems[1].startswith('offline archive: OFFLINE.md lists the source archive'))

    def test_every_id_resolves(self):
        files = {row[0]: (c['project'] + ' ' + c['version'], row) for c in REC['copies'] for row in c['files']}
        served = {e['file'] for e in REC['served_files']}
        self.assertLessEqual(set(REC['served_ids'].values()), served)
        for r in RUNS:
            self.assertTrue(r['file'] in files or r['file'] in served, r['n'])
            page, _ = REC['places'][r['place']]
            self.assertIn(page, REC['pages'])
            self.assertIn(r['answer'], REC['answers'])
            if r['answer'] == 'C' or r.get('covered_by'):
                self.assertIn(r.get('covered_by'), REC['covering_files'], r['n'])
            if r['answer'] not in ('C', 'L'):
                # P: pending. No decision names the run yet, and the record says so in its totals.
                self.assertTrue(r['answer'][:2] in REC['decisions'] or r['answer'] == 'P', r['n'])
            self.assertEqual(r['notice'] is not None, r['answer'] == 'C', r['n'])
            if r.get('found_in'):
                self.assertIn(r['found_in'], REC['covering_files'])
            if r.get('fallback'):
                self.assertIn(r['n'], REC['fallbacks'][r['fallback']]['runs'] + REC['fallbacks'][r['fallback']]['also_only_in_C14']['runs'])
        for _, row in files.values():
            self.assertIn(row[4], REC['build_changes'])
        for c in REC['covering_files'].values():
            self.assertRegex(c['commit'], '^[0-9a-f]{40}$')
            self.assertRegex(c['sha256'], '^[0-9a-f]{64}$')
            self.assertTrue(c['licence'].startswith('own header') or c['licence'] in REC['covering_licences'])

    def test_the_totals_add_up(self):
        t, answers = REC['totals'], collections.Counter(r['answer'] for r in RUNS)
        notices = collections.Counter(r['notice'] for r in RUNS if r['notice'])
        self.assertEqual(t['runs_listed'], len(RUNS))
        self.assertEqual(len({r['n'] for r in RUNS}), len(RUNS))
        self.assertEqual(t['covered'], answers['C'])
        self.assertEqual(t['licence_text'], answers['L'])
        self.assertEqual(t['owner_decision'], len(RUNS) - answers['C'] - answers['L'] - answers['P'])
        self.assertEqual(t.get('pending', 0), answers['P'])
        self.assertEqual('P' in REC['answers'], answers['P'] > 0)
        self.assertEqual(t['notice_in_numba.txt'], notices['licences/numba.txt'])
        self.assertEqual(t['notice_in_numba-docstrings.txt'], notices['licences/numba-docstrings.txt'])
        self.assertEqual(t['counted_list'], sum(e['list'] for e in REC['per_file']['files']))
        self.assertEqual(t['counted_unbroken'], sum(e['unbroken'] for e in REC['per_file']['files']))
        self.assertEqual(t['runs_in_all'], t['runs_listed'] + t['counted_list'] + t['counted_unbroken'])
        self.assertEqual(t['reworded_before_release'], len(REC['reworded_before_release']['runs']))
        self.assertEqual(t['fallback_F1'], sum(1 for r in RUNS if r.get('fallback') == 'F1'))
        per = collections.Counter()
        for e in REC['served_files']:
            for k, v in e.get('counts', {}).items():
                per[k] += v
        self.assertEqual(per['runs'], t['runs_in_all'])
        self.assertEqual((per['covered'], per['licence_text'], per['decided'], per['pending']),
                         (t['covered'], t['licence_text'], t['owner_decision'], t.get('pending', 0)))

    def test_the_counted_runs_are_where_the_counts_say(self):
        rows = collections.Counter()
        listed = {r['n'] for r in RUNS} | {r['n'] for r in REC['reworded_before_release']['runs']}
        seen = set()
        for g in WHERE['groups']:
            rows[(g['copy'], g['served_file'])] += len(g['runs'])
            for n, unit, first, length, sha in g['runs']:
                self.assertTrue(all(isinstance(x, int) for x in (n, unit, first, length)))
                self.assertRegex(sha, '^[0-9a-f]{16}$')
                self.assertGreaterEqual(length, 6)
                self.assertNotIn(n, listed | seen)
                seen.add(n)
        self.assertEqual(rows, {(e['copy'], e['served_file']): e['list'] + e['unbroken'] for e in REC['per_file']['files']})
        served = {e['file']: e['sha256'] for e in REC['served_files']}
        for e in REC['per_file']['files']:
            self.assertEqual(e['sha256'], served[e['served_file']])
            self.assertFalse(e['copy'].startswith('runtime-gpu'), "LC-28 counts no run in the runtime's own files")
        self.assertEqual(len(seen) + len(listed), max(seen | listed) - min(seen | listed) + 1)


class Pinned(unittest.TestCase):
    def test_load_refuses_other_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'nvidia_text_shape.py'
            path.write_text(STUB)
            with self.assertRaisesRegex(SystemExit, 'is not the pinned'):
                nt.load(path)

    def test_the_url_is_the_pinned_commit_on_raw_githubusercontent(self):
        self.assertEqual(nt.URL, 'https://raw.githubusercontent.com/snowch-labs/course-and-lab-shared/'
                                 '84583401bf6b4d07e5831bc17030843264e19784/conformance/nvidia_text_shape.py')
        # fetched() goes through fetch.fetch, which allows this host only when asked.
        self.assertTrue(nt.fetch.trusted(nt.URL, nt.HOSTS))
        self.assertFalse(nt.fetch.trusted(nt.URL))
        self.assertFalse(nt.fetch.trusted(nt.URL.replace('https:', 'http:'), nt.HOSTS))

    def folder(self, tmp):
        """A text file, a zip holding a .pyc and a binary, with one run in each."""
        folder = Path(tmp)/'v'
        folder.mkdir()
        text = 'a b c d e f g\nfoo-bar_baz.qux.quux.corge.grault.garply\n'
        (folder/'t.js').write_text(text)
        code = compile('"""x"""\nS = "aa bb cc dd ee ff gg"\n', 'm.py', 'exec')
        pyc = b'\0' * 16 + marshal.dumps(code)
        binary = b'\0\0\1' + b'one.two.three.four.five.six.seven' + b'\0\xff' + b'zz yy xx ww vv uu' + b'\0'
        inner = io.BytesIO()
        with zipfile.ZipFile(inner, 'w') as z:
            z.writestr('p/m.pyc', pyc)
            z.writestr('p/b.so', binary)
        (folder/'w.whl').write_bytes(inner.getvalue())
        sha = lambda p: hashlib.sha256((folder/p).read_bytes()).hexdigest()
        rec = dict(per_file=dict(files=[dict(copy='X 1', served_file='t.js', sha256=sha('t.js'), list=1, unbroken=1),
                                        dict(copy='Y 2', served_file='w.whl', sha256=sha('w.whl'), list=2, unbroken=1)]))
        where = dict(groups=[
            dict(copy='X 1', served_file='t.js', member=None, runs=[[1, 0, 0, 7, seq(text, 0, 7)], [2, 0, 7, 8, seq(text, 7, 8)]]),
            dict(copy='Y 2', served_file='w.whl', member='p/m.pyc', runs=[[3, 1, 0, 7, seq('aa bb cc dd ee ff gg', 0, 7)]]),
            dict(copy='Y 2', served_file='w.whl', member='p/b.so',
                 runs=[[4, 0, 0, 7, seq('one.two.three.four.five.six.seven', 0, 7)], [5, 1, 0, 6, seq('zz yy xx ww vv uu', 0, 6)]])])
        return folder, rec, where

    def test_count_sorts_each_run_from_the_served_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, rec, where = self.folder(tmp)
            found = nt.count(folder, rec, where, stub(tmp))
            self.assertEqual(found, {('X 1', 't.js'): collections.Counter(list=1, unbroken=1),
                                     ('Y 2', 'w.whl'): collections.Counter(list=2, unbroken=1)})
            self.assertEqual(nt.compare(rec, found), [])
            rec['per_file']['files'][1]['list'] = 3
            self.assertEqual(nt.compare(rec, found), ['Y 2, w.whl: the record gives 3 list, the tool 2'])

    def test_count_fails_on_other_bytes_or_other_words(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, rec, where = self.folder(tmp)
            where['groups'][0]['runs'][0][4] = '0' * 16
            with self.assertRaisesRegex(SystemExit, 'Run 1: the words at its place are not the measured ones'):
                nt.count(folder, rec, where, stub(tmp))
            (folder/'t.js').write_text('other')
            with self.assertRaisesRegex(SystemExit, 't.js differs from the record'):
                nt.count(folder, rec, where, stub(tmp))


if __name__ == '__main__':
    unittest.main()

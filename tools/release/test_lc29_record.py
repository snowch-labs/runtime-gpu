# SPDX-License-Identifier: MIT
"""lc29_record.py: where each listed run starts, and the record as the tool writes it.

All text here is made up. No test holds or prints words of NVIDIA's documentation. The real record's
starts need the built files and the source archives; `lc29_record.py check` is that check."""
import collections
import contextlib
import hashlib
import io
import json
import marshal
from pathlib import Path
import tarfile
import tempfile
import unittest

import lc28_counts
import lc29_record as lr

PHRASE = 'alpha beta gamma delta epsilon zeta'


def words(text):
    return lr.WORD.findall(text.lower())


def first_of(text, phrase=PHRASE, nth=0):
    """The word number where the nth copy of phrase starts in text."""
    w, p = words(text), phrase.split()
    hits = [i for i in range(len(w)) if w[i:i + len(p)] == p]
    return hits[nth]


class Places(unittest.TestCase):
    def test_the_place_with_the_same_words_around_it_is_taken(self):
        src = f'one two {PHRASE} three\nfour five\nsix seven {PHRASE} eight nine\n'.encode()
        served = f'x seven {PHRASE} eight y'
        p = lr.best_places(served, first_of(served), 6, src)
        self.assertEqual(len(p['tied']), 1)
        self.assertEqual(lr.line_and_word(p['low'], p['pos'][p['tied'][0]]), (3, 3))
        self.assertEqual(p['how'], 'context')

    def test_a_pyc_string_is_placed_inside_its_code_object(self):
        src = f'def a():\n    """{PHRASE}"""\n    return 1\n\n\ndef b():\n    """{PHRASE}"""\n    return 2\n'
        code = compile(src, 'm.py', 'exec')
        pyc = b'\0' * 16 + marshal.dumps(code)
        units = lr.units(pyc, 'm.pyc')
        texts = [u for u, _, _ in units]
        # the measurement measures each string once: the first one, in function a
        index = texts.index(PHRASE)
        text, co, kind = units[index]
        self.assertEqual((kind, co.co_name), ('pyc', 'a'))
        p = lr.best_places(text, 0, 6, src.encode(), co)
        self.assertEqual(p['how'], 'code object')
        self.assertEqual(lr.line_and_word(p['low'], p['pos'][p['tied'][0]]), (2, 1))

    def test_a_file_served_as_it_is_gives_its_own_place(self):
        src = f'{PHRASE}\n{PHRASE}\n'
        p = lr.best_places(src, 6, 6, src.encode())
        self.assertEqual((p['how'], p['tied']), ('same file', [6]))

    def test_words_not_in_the_source_stop_it(self):
        with self.assertRaisesRegex(SystemExit, 'not in the source'):
            lr.best_places(PHRASE, 0, 6, b'other words only here and there')

    def test_the_context_counts_both_sides_up_to_the_limit(self):
        a, b = 'p q r s t u v'.split(), 'x q r s t u w'.split()
        self.assertEqual(lr.context(a, 2, b, 2, 2, k=1), 2)
        self.assertEqual(lr.context(a, 2, b, 2, 2), 1 + 2)

    def test_spans(self):
        self.assertEqual(lr.spans([5, 1, 2, 3, 7, 8]), [[1, 3], 5, [7, 8]])
        self.assertEqual(lc28_counts.spans(lr.spans([5, 1, 2, 3])), {1, 2, 3, 5})


def tiny(tmp, served_text, source_text, runs, answers=None):
    """A made-up record, listed.json, version folder, source archive and repository root."""
    tmp = Path(tmp)
    folder, sources, root = tmp/'v', tmp/'s', tmp/'root'
    for p in (folder, sources, root):
        p.mkdir(parents=True)
    (folder/'page.js').write_text(served_text)
    (root/'own.txt').write_text(served_text)
    (folder/'own.txt').write_text(served_text)
    data = source_text.encode()
    with tarfile.open(sources/'x-1.tar.gz', 'w:gz') as t:
        info = tarfile.TarInfo('x-1/src/page.js')
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    rows, groups = [], collections.defaultdict(list)
    for n, first, *answer in runs:
        answer = answer[0] if answer else 'C'
        rows.append([n, 6, 'F2', 1, 'X1', answer] + (['C1', 'N1'] if answer == 'C' else []))
        groups['page.js'].append([n, 0, first, 6, lr.seq16(words(served_text)[first:first + 6])])
    rec = {
        'version': lc28_counts.version(), 'places': {'X1': ['P1', '1']}, 'pages': {'P1': {}},
        'answers': dict({'C': 'covered', 'L': 'licence', 'D2.1': 'decided', 'N1': 'licences/n.txt'}, **(answers or {})),
        'totals': {}, 'per_file': {'files': []}, 'reworded_before_release': {'runs': []},
        'served_files': [{'file': 'page.js', 'sha256': '', 'size': 0}, {'file': 'own.txt', 'sha256': '', 'size': 0}],
        'copies': [{'project': 'runtime-gpu', 'version': 'v9', 'shipped_in': ['own.txt'],
                    'files': [['F1', 'own.txt', '', None, 'B1']]},
                   {'project': 'X', 'version': '1', 'top': 'x-1/', 'source_archive': {'file': 'x-1.tar.gz'},
                    'files': [['F2', 'src/page.js', '', 'page.js', 'B1']]}],
        'served_ids': {}, 'start_marks': {}, 'runs': rows}
    where = {'groups': [dict(served_file=k, member=None, runs=v) for k, v in groups.items()]}
    return rec, where, folder, sources, root


class Starts(unittest.TestCase):
    def make(self, served, source, runs, **kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        rec, where, folder, sources, root = tiny(tmp.name, served, source, runs)
        notes = lr.make(rec, where, folder, sources, root=root, **kw)
        return rec, where, {r[0]: r for r in rec['runs']}, notes

    def test_each_run_gets_its_own_line(self):
        served = f'a {PHRASE} b\nc {PHRASE} d\n'
        source = f'head\na {PHRASE} b\nmiddle\nc {PHRASE} d\n'
        rec, _, rows, _ = self.make(served, source, [(1, first_of(served)), (2, first_of(served, nth=1))])
        self.assertEqual((rows[1][3], rows[2][3]), (2, 4))
        self.assertEqual(rec['start_marks'], {'same_place': [], 'alike': {}, 'by_numbers': []})

    def test_alike_places_are_taken_in_served_order(self):
        served = f'a {PHRASE} b\nc {PHRASE} d\ne {PHRASE} f\n'
        source = f'x {PHRASE} y\n\nx {PHRASE} y\n\nx {PHRASE} y\n'
        rec, _, rows, _ = self.make(served, source, [(n + 1, first_of(served, nth=n)) for n in range(3)])
        self.assertEqual([rows[n][3] for n in (1, 2, 3)], [1, 3, 5])
        self.assertEqual(rec['start_marks']['alike'], {'3': [[1, 3]]})

    def test_runs_from_one_place_are_marked_and_give_the_word(self):
        served = f'x {PHRASE} y\nx {PHRASE} y\n'
        source = f'top\nx {PHRASE} y\n'
        rec, _, rows, _ = self.make(served, source, [(1, first_of(served)), (2, first_of(served, nth=1))])
        self.assertEqual((rows[1][3], rows[2][3]), ([2, 2], [2, 2]))
        self.assertEqual(rec['start_marks']['same_place'], [[1, 2]])

    def test_number_lists_matched_by_numbers_alone_are_given_in_the_served_file(self):
        served = 'first line\nvalues 11 22 33 44 55 66 end\n'
        source = 'q 11 22 33 44 55 66 r\n'
        rec, _, rows, _ = self.make(served, source, [(1, first_of(served, '11 22 33 44 55 66'))])
        self.assertEqual(rows[1][2:4], ['S1', 2])
        self.assertEqual(rec['served_ids'], {'S1': 'page.js'})
        self.assertEqual(rec['start_marks']['by_numbers'], [1])

    def test_write_then_check_and_a_changed_line_fails(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        served = f'a {PHRASE} b\nc {PHRASE} d\n'
        rec, where, folder, sources, root = tiny(tmp.name, served, f'top\nc {PHRASE} d\na {PHRASE} b\n', [(1, 1), (2, first_of(served, nth=1))])
        v = rec['version']
        lr.path(v, 'record', root).parent.mkdir(parents=True)
        main, runs = lr.dump(rec)
        lr.path(v, 'record', root).write_text(main)
        lr.path(v, 'runs', root).write_text(runs)
        lr.path(v, 'listed', root).write_text(lr.dump_where(where))
        args = [str(folder), str(sources)]
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(SystemExit, 'differs'):
                lr.main(['check'] + args, root)
            lr.main(['write'] + args, root)
            lr.main(['check'] + args, root)
        self.assertEqual([r[3] for r in lc28_counts.record(v, root)['runs']], [3, 2])
        rec = lc28_counts.record(v, root)
        rec['runs'][0][3] = 1
        main, runs = lr.dump(rec)
        lr.path(v, 'record', root).write_text(main)
        lr.path(v, 'runs', root).write_text(runs)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, r'runs \[1\]'):
            lr.main(['check'] + args, root)

    def test_other_words_at_a_place_stop_it(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        served = f'a {PHRASE} b\n'
        rec, where, folder, sources, root = tiny(tmp.name, served, served, [(1, 1)])
        where['groups'][0]['runs'][0][4] = '0' * 16
        with self.assertRaisesRegex(SystemExit, 'Run 1: the words at its place are not the measured ones'):
            lr.make(rec, where, folder, sources, root=root)

    def test_counts_and_totals_follow_the_runs(self):
        served = f'a {PHRASE} b\nc {PHRASE} d\n'
        rec, _, _, _ = self.make(served, served, [(1, 1), (2, first_of(served, nth=1))])
        page = next(e for e in rec['served_files'] if e['file'] == 'page.js')
        self.assertEqual(page['counts'], {'runs': 2, 'covered': 2})
        self.assertEqual(page['sha256'], hashlib.sha256(served.encode()).hexdigest())
        self.assertEqual(rec['totals']['runs_listed'], 2)
        self.assertEqual(rec['totals']['notice_in_n.txt'], 2)
        self.assertEqual(rec['copies'][0]['files'][0][2], hashlib.sha256(served.encode()).hexdigest())

    def test_a_copy_of_a_served_file_lists_its_runs_again(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        served = f'a {PHRASE} b\nc {PHRASE} d\n'
        rec, where, folder, sources, root = tiny(tmp.name, served, served, [])
        rec['runs'] = [[1, 6, 'F1', 1, 'X1', 'C', 'C1', 'N1'], [2, 6, 'F1', 2, 'X1', 'D2.1']]
        where['groups'] = [dict(served_file='own.txt', member=None, runs=[[1, 0, 1, 6, lr.seq16(PHRASE.split())],
                                                                       [2, 0, first_of(served, nth=1), 6, lr.seq16(PHRASE.split())]])]
        (folder/'copy').mkdir()
        (folder/'copy'/'own.txt').write_text(served)
        (root/'copy').mkdir()
        (root/'copy'/'own.txt').write_text(served)
        notes = lr.make(rec, where, folder, sources, copies=[('copy/own.txt', 'own.txt')], root=root)
        self.assertEqual(notes, ['copy/own.txt: 2 runs as in own.txt, [[3, 4]]'])
        rows = {r[0]: r for r in rec['runs']}
        self.assertEqual(rows[3][5:], ['C', 'C1', 'N1', {'copy_of': 1}])
        self.assertEqual(rows[4][5:], ['P', None, None, {'copy_of': 2}])
        self.assertEqual(rows[3][2], 'F3')
        self.assertIn(['F3', 'copy/own.txt', hashlib.sha256(served.encode()).hexdigest(), None, 'B1'], rec['copies'][0]['files'])
        self.assertEqual(rec['answers']['P'], lr.PENDING)
        self.assertEqual((rec['totals']['pending'], rec['totals']['owner_decision']), (1, 1))
        with self.assertRaisesRegex(SystemExit, 'does not have the bytes'):
            (folder/'copy'/'own.txt').write_text('other')
            lr.copy_runs(rec, where, 'copy/own.txt', 'own.txt', lr.Served(folder, sources, lc28_counts.version()), root)

    def test_a_new_measurement_keeps_numbers_and_answers_where_the_words_are_the_same(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        served = f'a {PHRASE} b\nc {PHRASE} d\n'
        rec, where, folder, sources, root = tiny(tmp.name, served, served, [])
        rec['runs'] = [[1, 6, 'F1', 1, 'X1', 'C', 'C1', 'N1']]
        where['groups'] = [dict(served_file='own.txt', member=None, runs=[[1, 0, 1, 6, lr.seq16(PHRASE.split())]])]
        now = f'a {PHRASE} b\nc {PHRASE} d\ne one two three four five six f\n'
        (folder/'own.txt').write_text(now)
        (root/'own.txt').write_text(now)
        six = 'one two three four five six'.split()
        run = lambda first, seq, **kw: dict(served_file='own.txt', member=None, unit=0, first=first, words=6, seq16=seq,
                                            page='P1', section='1', **kw)
        measured = {'runs': [run(1, lr.seq16(PHRASE.split())), run(first_of(now, nth=1), lr.seq16(PHRASE.split())),
                             run(first_of(now, 'one two three four five six'), lr.seq16(six))]}
        rec['served_files'] = [{'file': 'own.txt', 'sha256': '', 'size': 0}]
        (folder/'page.js').unlink()
        notes = lr.make(rec, where, folder, sources, measured=measured, root=root)
        self.assertEqual(notes, ['measured: 1 runs kept, 2 new, 0 gone []'])
        rows = {r[0]: r for r in rec['runs']}
        self.assertEqual([rows[n][3] for n in (1, 2, 3)], [1, 2, 3])
        self.assertEqual(rows[2][5:8], ['C', 'C1', 'N1'])     # the same words as run 1, in that file
        self.assertEqual(rows[3][5], 'P')                      # no answer, and no run with its words
        self.assertEqual(rows[3][2], 'F1')


class TheRecord(unittest.TestCase):
    def test_the_record_and_listed_json_are_in_the_form_the_tool_writes(self):
        v = lc28_counts.version()
        texts = (lr.path(v, 'record', lr.ROOT).read_text(), lr.path(v, 'runs', lr.ROOT).read_text())
        self.assertEqual(lr.dump(lc28_counts.record()), texts)
        for text in texts:
            self.assertLess(len(text.encode()), 200000)
        text = lr.path(v, 'listed', lr.ROOT).read_text()
        self.assertEqual(lr.dump_where(json.loads(text)), text)

    def test_listed_json_gives_each_listed_run_once_with_no_words(self):
        rec, where = lc28_counts.record(), lr.listed()
        seen = [r[0] for g in where['groups'] for r in g['runs']]
        self.assertEqual(sorted(seen), sorted(r[0] for r in rec['runs']))
        names = {e['file'] for e in rec['served_files']}
        for g in where['groups']:
            self.assertIn(g['served_file'], names)
            for n, unit, first, length, sha in g['runs']:
                self.assertTrue(all(isinstance(x, int) for x in (n, unit, first, length)))
                self.assertGreaterEqual(length, 6)
                self.assertRegex(sha, '^[0-9a-f]{16}$')
        self.assertLess(len(lr.path(rec['version'], 'listed', lr.ROOT).read_bytes()), 200000)

    def test_the_counts_per_served_file_are_those_of_listed_json(self):
        rec, where = lc28_counts.record(), lr.listed()
        answer = {r[0]: r[5] for r in rec['runs']}
        tab = collections.defaultdict(collections.Counter)
        for g in where['groups']:
            for r in g['runs']:
                tab[g['served_file']]['runs'] += 1
                tab[g['served_file']][lr.NOTICE.get(answer[r[0]], 'decided')] += 1
        for e in rec['per_file']['files']:
            tab[e['served_file']]['runs'] += e['list'] + e['unbroken']
            tab[e['served_file']]['counted_list'] += e['list']
            tab[e['served_file']]['counted_unbroken'] += e['unbroken']
        for e in rec['served_files']:
            self.assertEqual(e.get('counts', {}), {k: tab[e['file']][k] for k in lr.COUNT_KEYS if tab[e['file']][k]}, e['file'])

    def test_a_run_of_a_copy_is_the_run_it_copies(self):
        rec = lc28_counts.record()
        runs = {r['n']: r for r in lc28_counts.runs(rec)}
        copies = [r for r in runs.values() if r.get('copy_of')]
        self.assertTrue(copies)
        for r in copies:
            o = runs[r['copy_of']]
            self.assertEqual((r['words'], r['line'], r['word'], r['place']), (o['words'], o['line'], o['word'], o['place']), r['n'])
            self.assertEqual(r['answer'], o['answer'] if o['answer'] in ('C', 'L') else 'P', r['n'])

    def test_the_record_names_its_runs_file_by_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = lc28_counts.version()
            folder = Path(tmp)/'release'/'nvidia-text'
            folder.mkdir(parents=True)
            main, runs = lr.dump(lc28_counts.record())
            (folder/f'{v}.json').write_text(main)
            (folder/f'{v}.runs.json').write_text(runs)
            self.assertEqual(len(lc28_counts.record(v, tmp)['runs']), len(json.loads(runs)['runs']))
            (folder/f'{v}.runs.json').write_text(runs.replace('"C"', '"L"', 1))
            with self.assertRaisesRegex(SystemExit, 'is not the runs file that the record names'):
                lc28_counts.record(v, tmp)

    def test_the_usage_is_in_the_help(self):
        self.assertIn('lc29_record.py check FOLDER SOURCES', lr.usage())


if __name__ == '__main__':
    unittest.main()

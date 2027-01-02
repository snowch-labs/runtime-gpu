# SPDX-License-Identifier: MIT
"""Tests for tools/licences.py with small fixtures. The real archives are checked by licences.py check in a release."""
import importlib.util
import json
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('licences', Path(__file__).resolve().parents[1]/'licences.py')
licences = importlib.util.module_from_spec(spec)
spec.loader.exec_module(licences)

MIT = '# Permission is hereby granted, free of charge, to any person obtaining a copy\n'
TAG = '# SPDX-License-Identifier: BSD-2-Clause\n'


class Headers(unittest.TestCase):
    def test_copyright_lines_without_a_licence_are_kept(self):
        text = '#!/usr/bin/env python\n# -*- coding: utf-8 -*-\n# Copyright (c) 2005  One Firm\n# Copyright (c) 2013 Somebody Else\n\n"""Doc."""\n'
        self.assertEqual(licences.header(text), ['Copyright (c) 2005 One Firm', 'Copyright (c) 2013 Somebody Else'])

    def test_a_notice_is_not_taken_twice(self):
        self.assertEqual(licences.header('# Copyright (c) 2010 A\n' + MIT), [])
        self.assertEqual(licences.header('# Copyright (c) 2024 B\n' + TAG, tags=True), [])

    def test_only_the_top_of_a_file_counts(self):
        self.assertEqual(licences.header('import os\n# Copyright (c) 2010 A\n'), [])
        self.assertEqual(licences.header('"""Doc."""\n# Copyright (c) 2010 A\n'), [])
        self.assertEqual(licences.header('# Some words\n# more words\n\nx = 1\n'), [])

    def test_a_section_lists_them_only_when_asked(self):
        files = {'pkg/a.py': '# Copyright (c) 2010 A\n' + MIT, 'pkg/b.py': '# Copyright (c) 2013 B\n\nx = 1\n',
                 'other/c.py': '# Copyright (c) 2014 C\n'}
        pin, licences.pin = licences.pin, lambda prefix: prefix + '.tar.gz'
        try:
            with_lines = licences.section(licences.blocks('Notices', 'pkg', 'pkg/*', headers=True), files)
            without = licences.section(licences.blocks('Notices', 'pkg', 'pkg/*'), files)
        finally:
            licences.pin = pin
        self.assertIn('From pkg/b.py, the copyright lines at its top, in a comment that names no licence:\n\nCopyright (c) 2013 B\n', with_lines)
        self.assertNotIn('2014 C', with_lines)
        self.assertNotIn('2013 B', without)
        self.assertEqual(with_lines.count('Permission is hereby granted'), 1)

    def test_numba_is_compiled_so_its_headers_are_collected(self):
        numba = [p for p in licences.TEXTS['numba.txt'][1] if p['kind'] == 'blocks']
        self.assertTrue(numba and all(p['headers'] for p in numba))
        text = (licences.ROOT/'licences'/'numba.txt').read_text()
        self.assertIn('From numba/misc/appdirs.py, the copyright lines at its top', text)



class PinnedNotices(unittest.TestCase):
    ROW = dict(repository='Some/project', commit='a' * 40, path='LICENSE', url='https://raw.githubusercontent.com/Some/project/' + 'a' * 40 + '/LICENSE',
               size=12, sha256='b' * 64, licence='MIT', take='whole', notice='some.txt', why='Words in a part are also in a file of it.')

    def texts(self, *rows):
        return {'some.txt': ('Some notices', [licences.pinned(r) for r in rows])}

    def test_a_carried_pin_passes(self):
        licences.check_pins([self.ROW], self.texts(self.ROW))

    def test_a_pin_that_no_notice_carries_fails(self):
        with self.assertRaisesRegex(SystemExit, 'does not carry it'):
            licences.check_pins([self.ROW], self.texts())
        with self.assertRaisesRegex(SystemExit, 'does not carry it'):
            licences.check_pins([{**self.ROW, 'notice': 'other.txt'}], self.texts(self.ROW))

    def test_a_notice_of_a_file_that_is_not_pinned_fails(self):
        with self.assertRaisesRegex(SystemExit, 'does not pin'):
            licences.check_pins([], self.texts(self.ROW))

    def test_a_pin_must_name_a_full_commit_and_its_own_address(self):
        with self.assertRaisesRegex(SystemExit, 'full commit'):
            licences.check_pins([{**self.ROW, 'commit': 'main'}], {})
        with self.assertRaisesRegex(SystemExit, 'address'):
            licences.check_pins([{**self.ROW, 'url': self.ROW['url'].replace('LICENSE', 'COPYING')}], {})
        with self.assertRaisesRegex(SystemExit, 'fields'):
            licences.check_pins([{**self.ROW, 'take': 'some'}], {})

    def test_a_section_names_the_pin_and_takes_only_the_top_lines(self):
        row = {**self.ROW, 'take': 'copyright and SPDX lines'}
        text = '# SPDX-FileCopyrightText: Copyright (c) 2025 Someone\n# SPDX-License-Identifier: MIT\n\n"""Doc words."""\n'
        out = licences.section(licences.pinned(row), text)
        self.assertIn(f"From Some/project at commit {'a' * 40}, LICENSE: 12 bytes, SHA-256 {'b' * 64}\nWhy it is here: ", out)
        self.assertIn('SPDX-FileCopyrightText: Copyright (c) 2025 Someone\nSPDX-License-Identifier: MIT\n', out)
        self.assertNotIn('Doc words', out)
        with self.assertRaisesRegex(SystemExit, 'No copyright line'):
            licences.section(licences.pinned(row), '"""Doc."""\n')

    def test_the_real_pins_are_each_in_their_notice_file(self):
        licences.check_pins()
        for row in licences.NOTICE_PINS:
            text = (licences.ROOT/'licences'/row['notice']).read_text()
            self.assertIn(f"From {row['repository']} at commit {row['commit']}, {row['path']}: {row['size']:,} bytes, SHA-256 {row['sha256']}\n",
                          text)


    def test_every_run_whose_notice_is_pinned_has_its_pin(self):
        """The release's NVIDIA text record (LC-29) names, for each covered run, the notice file that carries its
        covering file's notice. Each run that points to a pinned notice file needs a pin of that repository and
        commit for that file. When the covering file's own header is its licence, that header needs its own pin,
        or the record names the pins whose sections carry the same copyright statement and the whole licence text.
        So a pin taken out with its section fails here, though the notice file then still matches the pins."""
        import lc28_counts
        record = lc28_counts.record()
        pinned_notices = {'licences/' + row['notice'] for row in licences.NOTICE_PINS} | {'licences/' + n for n, (_, parts) in licences.TEXTS.items()
                                                                                            if any(p['kind'] == 'pinned' for p in parts)}
        checked = 0
        for run in lc28_counts.runs(record):
            if run['notice'] not in pinned_notices:
                continue
            cov = record['covering_files'][run['covered_by']]
            pins = [r for r in licences.NOTICE_PINS if 'licences/' + r['notice'] == run['notice']
                    and (r['repository'], r['commit']) == (cov['repository'], cov['commit'])]
            self.assertTrue(pins, f"run {run['n']}: no pin of {cov['repository']} at {cov['commit']} in {run['notice']}")
            if cov['licence'].startswith('own header') and cov['path'] not in [r['path'] for r in pins]:
                self.assertIn('carried_by', cov, f"run {run['n']}: {cov['path']} is not pinned")
                text = (licences.ROOT/run['notice']).read_text()
                statement = cov['header'][0].replace('SPDX-FileCopyrightText: ', '')
                self.assertIn(statement, text)
                carriers = [r for r in licences.NOTICE_PINS if 'licences/' + r['notice'] == run['notice']
                            and f"{r['repository']} {r['path']}" in cov['carried_by']]
                self.assertEqual(len(carriers), len(cov['carried_by']), f"run {run['n']}: a pin it names is gone")
                self.assertTrue(any(r['take'] == 'whole' and r['repository'] == cov['repository'] for r in carriers))
            checked += 1
        self.assertEqual(checked, record['totals']['notice_in_numba-docstrings.txt'])

if __name__ == '__main__':
    unittest.main()

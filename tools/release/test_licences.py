# SPDX-License-Identifier: MIT
"""Tests for tools/licences.py with small fixtures. The real archives are checked by licences.py check in a release."""
import importlib.util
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


if __name__ == '__main__':
    unittest.main()

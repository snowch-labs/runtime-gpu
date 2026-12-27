# SPDX-License-Identifier: MIT
import unittest

import upstream


class Fixed(unittest.TestCase):
    def test_lines(self):
        self.assertFalse(upstream.fixed('3.12.7'))
        self.assertFalse(upstream.fixed('3.12.10'))
        self.assertTrue(upstream.fixed('3.12.11'))
        self.assertFalse(upstream.fixed('3.13.2'))
        self.assertTrue(upstream.fixed('3.13.4'))
        self.assertTrue(upstream.fixed('3.14.0'))

    def test_odd_versions(self):
        self.assertFalse(upstream.fixed('3.13'))
        self.assertFalse(upstream.fixed('3.14.0rc1'))
        self.assertFalse(upstream.fixed(''))


class Scan(unittest.TestCase):
    def fetch(self, url):
        if url == upstream.REGISTRY:
            return {'versions': {v: {} for v in ('0.27.6', '0.27.7', '0.27.8', '0.28.0-alpha.1', '0.29.5', '0.30.0')}}
        python = {'0.27.8': '3.12.7', '0.29.5': '3.13.2', '0.30.0': '3.13.5'}
        return {'info': {'python': python[url.split('@')[1].split('/')[0]]}}

    def test_only_newer_releases(self):
        rows = upstream.scan('0.27.7', self.fetch)
        self.assertEqual(rows, [('0.27.8', '3.12.7', False), ('0.29.5', '3.13.2', False), ('0.30.0', '3.13.5', True)])

    def test_body_names_the_newest_fixed_release(self):
        text = upstream.body('0.27.7', upstream.scan('0.27.7', self.fetch))
        self.assertIn('Pyodide 0.30.0 ships Python 3.13.5', text)
        self.assertIn('| 0.29.5 | 3.13.2 | no |', text)


if __name__ == '__main__':
    unittest.main()

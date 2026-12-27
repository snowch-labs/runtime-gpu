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
        text = upstream.body('0.27.7', '3.12.7', upstream.scan('0.27.7', self.fetch))
        self.assertIn('- Python 3.13: Pyodide 0.30.0, with Python 3.13.5', text)
        self.assertIn('| 0.29.5 | 3.13.2 | no |', text)
        self.assertEqual(upstream.named_lines(text), {'3.13'})


ROWS = [('0.29.5', '3.13.2', False), ('314.0.8', '3.14.2', True)]


class GitHub:
    """A stand-in for the REST API: the issues it holds, and the calls it got."""
    def __init__(self, *issues):
        self.issues, self.calls = list(issues), []

    def __call__(self, method, path, data=None):
        self.calls.append((method, path))
        if method == 'GET':
            assert 'state=all' in path and 'creator=github-actions%5Bbot%5D' in path, path
            return [i for i in self.issues if i.get('by', 'bot') == 'bot']
        if method == 'POST':
            return {'html_url': 'new', 'number': 99}
        return {}


def issue(number, state, body, by='bot'):
    return {'number': number, 'state': state, 'body': body, 'title': upstream.TITLE, 'html_url': f'u{number}', 'by': by}


class Get(unittest.TestCase):
    def setUp(self):
        self.waits, upstream.WAITS = upstream.WAITS, (0, 0, 0)

    def tearDown(self):
        upstream.WAITS = self.waits

    def opener(self, *answers):
        calls = []
        def open_(request, timeout):
            calls.append(request.full_url)
            answer = answers[len(calls) - 1]
            if isinstance(answer, Exception):
                raise answer
            import io
            return io.BytesIO(answer)
        return open_, calls

    def error(self, code):
        import urllib.error
        return urllib.error.HTTPError('u', code, 'x', {}, None)

    def test_retries_a_server_error_and_a_reset(self):
        open_, calls = self.opener(self.error(503), ConnectionResetError(), b'{"a": 1}')
        self.assertEqual(upstream.get('https://example.org/x', open_), {'a': 1})
        self.assertEqual(len(calls), 3)

    def test_retries_429(self):
        open_, calls = self.opener(self.error(429), b'{}')
        self.assertEqual(upstream.get('https://example.org/x', open_), {})

    def test_a_404_fails_at_once(self):
        open_, calls = self.opener(self.error(404))
        with self.assertRaises(Exception):
            upstream.get('https://example.org/x', open_)
        self.assertEqual(len(calls), 1)


class Report(unittest.TestCase):
    def run_report(self, gh, python='3.12.7', rows=ROWS):
        return upstream.report('0.27.7', python, rows, call=gh, repo='o/r')

    def test_opens_one_issue(self):
        gh = GitHub()
        self.assertEqual(self.run_report(gh), 'opened')
        self.assertEqual([c[0] for c in gh.calls], ['GET', 'POST'])

    def test_updates_its_open_issue(self):
        gh = GitHub(issue(5, 'open', 'old'))
        self.assertEqual(self.run_report(gh), 'updated')
        self.assertIn(('PATCH', '/repos/o/r/issues/5'), gh.calls)

    def test_a_new_line_on_an_open_issue_gets_a_comment(self):
        gh = GitHub(issue(5, 'open', upstream.body('0.27.7', '3.12.7', [('314.0.8', '3.14.2', True)])))
        rows = [('0.29.6', '3.13.9', True), ('314.0.8', '3.14.2', True)]
        self.assertEqual(self.run_report(gh, rows=rows), 'updated')
        self.assertIn(('POST', '/repos/o/r/issues/5/comments'), gh.calls)

    def test_a_newer_release_of_a_named_line_gets_no_comment(self):
        gh = GitHub(issue(5, 'open', upstream.body('0.27.7', '3.12.7', [('314.0.8', '3.14.2', True)])))
        self.assertEqual(self.run_report(gh, rows=[('314.0.9', '3.14.3', True)]), 'updated')
        self.assertNotIn('POST', [c[0] for c in gh.calls])

    def test_leaves_an_unchanged_issue(self):
        text = upstream.body('0.27.7', '3.12.7', ROWS)
        gh = GitHub(issue(5, 'open', text))
        self.assertEqual(self.run_report(gh), 'unchanged')

    def test_a_closed_issue_stays_closed_for_the_same_line(self):
        gh = GitHub(issue(5, 'closed', upstream.body('0.27.7', '3.12.7', [('314.0.0', '3.14.0', True)])))
        self.assertEqual(self.run_report(gh), 'closed')
        self.assertNotIn('POST', [c[0] for c in gh.calls])

    def test_a_newer_line_opens_a_new_issue_after_a_closed_one(self):
        gh = GitHub(issue(5, 'closed', upstream.body('0.27.7', '3.12.7', [('0.30.0', '3.13.5', True)])))
        self.assertEqual(self.run_report(gh), 'opened')

    def test_a_fixed_lower_line_after_a_closed_higher_line_opens_an_issue(self):
        # Closed because 314.x was too big a move; then a cheaper 3.13 fix arrives.
        gh = GitHub(issue(5, 'closed', upstream.body('0.27.7', '3.12.7', [('314.0.8', '3.14.2', True)])))
        rows = [('0.29.6', '3.13.9', True), ('314.0.8', '3.14.2', True)]
        self.assertEqual(self.run_report(gh, rows=rows), 'opened')

    def test_every_closed_issue_counts(self):
        gh = GitHub(issue(6, 'closed', upstream.body('0.27.7', '3.12.7', [('0.29.6', '3.13.9', True)])),
                    issue(5, 'closed', upstream.body('0.27.7', '3.12.7', [('314.0.8', '3.14.2', True)])))
        rows = [('0.29.7', '3.13.10', True), ('314.0.9', '3.14.3', True)]
        self.assertEqual(self.run_report(gh, rows=rows), 'closed')

    def test_the_body_names_every_fixed_line(self):
        text = upstream.body('0.27.7', '3.12.7', [('0.29.6', '3.13.9', True), ('0.29.7', '3.13.10', True), ('314.0.8', '3.14.2', True)])
        self.assertEqual(upstream.named_lines(text), {'3.13', '3.14'})
        self.assertIn('- Python 3.13: Pyodide 0.29.7, with Python 3.13.10', text)
        self.assertLess(text.index('Python 3.13:'), text.index('Python 3.14:'))

    def test_someone_elses_issue_is_not_taken(self):
        gh = GitHub(issue(7, 'open', 'not ours', by='someone'))
        self.assertEqual(self.run_report(gh), 'opened')
        self.assertNotIn('PATCH', [c[0] for c in gh.calls])

    def test_nothing_when_our_python_is_fixed_already(self):
        gh = GitHub()
        self.assertEqual(self.run_report(gh, python='3.14.2'), 'fixed already')
        self.assertEqual(gh.calls, [])

    def test_nothing_when_no_release_is_fixed(self):
        gh = GitHub()
        self.assertEqual(self.run_report(gh, rows=[('0.29.5', '3.13.2', False)]), 'nothing')
        self.assertEqual(gh.calls, [])


if __name__ == '__main__':
    unittest.main()

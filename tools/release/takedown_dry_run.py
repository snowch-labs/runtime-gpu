# SPDX-License-Identifier: MIT
"""Try "Take everything down" (README.md, steps 1 and 2) on this computer.

  python3 -B tools/release/takedown_dry_run.py SITE

SITE is the folder "site" that make.py wrote. The code that plans and builds the Pages site is the
code of the workflow. GitHub's answers are made up here, and nothing on GitHub changes. Not tried:
the workflow itself, how long Pages goes on serving old files, and step 3, the release files.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import common
from common import require
import hosting
import pipeline

JUDGE = '''
import {judge} from %s;
console.log(JSON.stringify(judge(JSON.parse(process.argv[1]))));
'''


def served(site):
    return sorted(str(p.relative_to(site)) for p in Path(site).rglob('*') if p.is_file())


def saved_copy(row):
    """What frame.mjs does with a copy that a browser saved, when it reads this row of status.json."""
    module = json.dumps((pipeline.ROOT/'runtime/js/frame.mjs').as_uri())
    out = subprocess.run(['node', '--input-type=module', '-e', JUDGE % module, json.dumps(row)],
                         check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def main(site, say=print):
    s = hosting.SITE
    folder = Path(site)/s['folder']
    versions = sorted(p.name for p in folder.iterdir() if p.is_dir())
    require(versions, 'No version folder in ' + str(folder))
    releases = [dict(tag_name=common.tag(s, v), draft=False, assets=[
        dict(name='inventory.json', digest='sha256:' + common.sha256_file(folder/v/'offline-manifest.json'))]) for v in versions]

    def read(path):
        require(path.startswith('releases?'), 'The dry run has no answer for ' + path)
        return releases

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)/'repository'
        shutil.copytree(pipeline.ROOT/'release', root/'release')

        def record(name, value):
            (root/'release'/name).write_text(json.dumps(value) + '\n')

        def deploy(name, **options):
            p = hosting.plan(read, root=root, **options)
            # A version that this deploy still served would be read from GitHub, and read() refuses that.
            hosting.build(read, Path(tmp)/name, p)
            return p['status'], served(Path(tmp)/name)

        record('hosted.json', {'hosted': versions})
        live = hosting.plan(read, root=root)['status']
        require(all(row['state'] == 'hosted' for row in live['versions'].values()), 'Not hosted at the beginning')
        say('Before: ' + ', '.join(versions) + f' hosted, {len(served(folder))} files.')

        only = [s['folder'] + name for name in ('index.html', 'status.json')]
        status, files = deploy('one', suspend=versions, live=live)
        require(files == only, 'Still served: ' + ', '.join(files))
        require(all(row['state'] == 'suspended' for row in status['versions'].values()), 'Not suspended')
        say('1. The site holds ' + ' and '.join(files) + '. Every version is suspended.')
        judged = saved_copy(status['versions'][versions[0]])
        require(judged['start'] and judged['warn'], 'A saved copy should start with a warning')
        say('   A copy that a browser saved still starts, with a warning.')

        # A deploy for another reason, before anything is recorded, brings nothing back.
        again, files = deploy('two', live=status)
        require(files == only and all(row['state'] == 'suspended' for row in again['versions'].values()), 'Brought back')
        say('   Another deploy brings nothing back.')

        notice = 'This version was withdrawn.'
        record('suspended.json', {'suspended': versions})
        record('rights.json', {'withdrawn': dict.fromkeys(versions, notice)})
        status, files = deploy('three', live=status)
        require(files == only and all(row['recorded'] for row in status['versions'].values()), 'Not recorded')
        for v in versions:
            judged = saved_copy(status['versions'][v])
            require(judged['start'] is False and judged['notice'] == notice, 'A saved copy still starts')
        say('2. Recorded, with a notice about rights: a saved copy does not start while its browser has a network.')
    say('The dry run passed. Steps 3 to 5 need GitHub.')


if __name__ == '__main__':
    require(len(sys.argv) == 2, __doc__)
    main(sys.argv[1])

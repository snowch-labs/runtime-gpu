#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Make a source archive with files taken out.

    python3 -I cut_down.py gpgpu-sim OUT.tar.gz
    python3 -I cut_down.py numba UPSTREAM.tar.gz OUT.tar.gz
    python3 -I cut_down.py check ARCHIVE.tar.gz
    python3 -I cut_down.py list ARCHIVE.tar.gz     prints its list

The archive is the original without some files, plus FILES-REMOVED.txt, which
names each file, the reason and the original. Every other file keeps its bytes.
The same input gives the same archive.

Files are taken out by their path. This script never opens or prints them. For
GPGPU-Sim, git does not even download them.
"""
import gzip
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

LIST = 'FILES-REMOVED.txt'
OTHER_TERMS = 'Made from files of NVIDIA, which have terms of their own. We do not hand it on.'
NVIDIA_OWN = "NVIDIA's own files, not made from them. They have terms of their own. We do not hand them on."
UNUSED = 'The build does not use it.'
CACTI = 'The power model. The build does not use it, and some of its files have terms of their own.'

GPGPUSIM = {
    'top': 'gpgpu-sim-c3eeb6d-files-removed',
    'repository': 'https://github.com/gpgpu-sim/gpgpu-sim_distribution',
    'commit': 'c3eeb6d19016960ab66789efdd8a3200cc30222a',
    # Taken out first, by path. Everything else that is not under KEEP goes too.
    'never': ('libcuda/cuda_api.h', 'libcuda/cuda_runtime_api.cc', 'src/cuda-sim/cuda-math.h'),
    'keep': ('CHANGES', 'COPYRIGHT', 'README.md', 'configs/tested-cfgs/SM80_A100/', 'src/', 'version', 'version.in'),
    # Of the power model only the build file stays: one of our patches changes it.
    'power': 'src/accelwattch/', 'power_kept': 'src/accelwattch/CMakeLists.txt',
}
NUMBA = {
    'top': 'numba-0.68.1',
    'sha256': '9de461812470173a14eeb7e0bbd27c897dffe835402a33861166842fc5f6ea57',
    'original': 'https://pypi.org/project/numba/0.68.1/ (numba-0.68.1.tar.gz)',
    'never': ('numba/cuda/cuda_fp16.h', 'numba/cuda/cuda_fp16.hpp'),
}


def listing(name, original, removed):
    lines = [f'{name}: files taken out of this archive', '',
             f'Original: {original}', '',
             'Every other file is as in the original.', '']
    for reason in dict.fromkeys(reason for _, reason in removed):
        lines += [reason, ''] + [f'    {path}' for path, why in removed if why == reason] + ['']
    return '\n'.join(lines).encode()


def pack(target, top, entries, mtime):
    """entries: (path, bytes or None, link target or None, executable)"""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w', format=tarfile.GNU_FORMAT) as tar:
        for path, data, link, executable in sorted(entries, key=lambda entry: entry[0].encode()):
            info = tarfile.TarInfo(f'{top}/{path}')
            info.mtime, info.mode = mtime, 0o755 if executable else 0o644
            if link is None:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                info.type, info.linkname = tarfile.SYMTYPE, link
                tar.addfile(info)
    with open(target, 'wb') as out, gzip.GzipFile(filename='', mode='wb', fileobj=out, compresslevel=9, mtime=0) as z:
        z.write(raw.getvalue())
    print(f'{target}: {len(entries)} files, {Path(target).stat().st_size} bytes, '
          f'SHA-256 {hashlib.sha256(Path(target).read_bytes()).hexdigest()}')


def gpgpu_sim(target):
    g = GPGPUSIM

    def kept(path):
        if path in g['never'] or path.startswith(g['power']) and path != g['power_kept']:
            return False
        return any(path == k or k.endswith('/') and path.startswith(k) for k in g['keep'])

    def reason(path):
        return OTHER_TERMS if path in g['never'] else CACTI if path.startswith(g['power']) else UNUSED

    with tempfile.TemporaryDirectory() as folder:
        git = lambda *args, **more: subprocess.run(['git', '-C', folder, *args], check=True, stdout=subprocess.PIPE, **more).stdout
        git('init', '-q')
        git('remote', 'add', 'origin', g['repository'])
        git('fetch', '-q', '--depth', '1', '--filter=blob:none', 'origin', g['commit'])
        if git('rev-parse', 'FETCH_HEAD').decode().strip() != g['commit']:
            sys.exit('not the pinned commit')
        rows = [row.split('\t', 1) for row in git('ls-tree', '-r', '-z', 'FETCH_HEAD').decode().split('\0') if row]
        modes = {path: head.split()[0] for head, path in rows}
        for path in g['never']:
            if path not in modes:
                sys.exit(f'{path} is not in the original. Look at the list again.')
        stay = sorted(path for path in modes if kept(path))
        removed = [(path, reason(path)) for path in sorted(modes) if not kept(path)]
        # Only the files that stay are downloaded.
        git('sparse-checkout', 'set', '--no-cone', '--stdin', input=''.join(f'/{path}\n' for path in stay).encode())
        git('-c', 'advice.detachedHead=false', 'checkout', '-q', 'FETCH_HEAD')
        for path, _ in removed:
            if (Path(folder) / path).exists():
                sys.exit(f'{path} is still there')
        entries = []
        for path in stay:
            file = Path(folder) / path
            if modes[path] == '120000':
                entries.append((path, None, str(file.readlink()), False))
            else:
                entries.append((path, file.read_bytes(), None, modes[path] == '100755'))
        mtime = int(git('log', '-1', '--format=%ct', 'FETCH_HEAD'))
    entries.append((LIST, listing('GPGPU-Sim', f"{g['repository']}, commit {g['commit']}", removed), None, False))
    pack(target, g['top'], entries, mtime)


def numba(source, target):
    n = NUMBA
    if hashlib.sha256(Path(source).read_bytes()).hexdigest() != n['sha256']:
        sys.exit(f'{source} is not the pinned file')
    entries, gone, mtime = [], [], 0
    with tarfile.open(source, 'r:gz') as tar:
        for member in tar:
            path = member.name.removeprefix(n['top'] + '/')
            if path in n['never']:
                gone.append(path)
                continue
            if member.isfile():
                entries.append((path, tar.extractfile(member).read(), None, bool(member.mode & 0o100)))
                mtime = max(mtime, int(member.mtime))
            elif not member.isdir():
                sys.exit(f'{member.name}: only files and folders are expected')
    if sorted(gone) != sorted(n['never']):
        sys.exit('The original does not hold the files of the list. Look at the list again.')
    original = f"{n['original']}, SHA-256 {n['sha256']}"
    entries.append((LIST, listing('Numba 0.68.1', original, [(path, NVIDIA_OWN) for path in sorted(gone)]), None, False))
    pack(target, n['top'], entries, mtime)


def read_list(archive):
    """The archive's own list, as text, and the paths in the archive without the top folder."""
    with tarfile.open(archive, 'r:gz') as tar:
        names = tar.getnames()
        tops = {name.split('/', 1)[0] for name in names}
        if len(tops) != 1 or len(names) != len(set(names)):
            raise ValueError(f'{archive}: one folder and no repeated names are expected')
        top = tops.pop()
        inside = {name.removeprefix(top + '/') for name in names}
        if LIST not in inside:
            raise ValueError(f'{archive}: {LIST} is missing')
        return top, inside, tar.extractfile(f'{top}/{LIST}').read()


def check(archive, beside=None):
    """The archive holds its list, and none of the files that the list names.

    beside: a copy of the list outside the archive, which must be the same."""
    top, inside, text = read_list(archive)
    if beside is not None and Path(beside).read_bytes() != text:
        raise ValueError(f'{beside} is not the list inside {archive}')
    removed = [line.strip() for line in text.decode().splitlines() if line.startswith('    ')]
    never = {GPGPUSIM['top']: GPGPUSIM['never'], NUMBA['top']: NUMBA['never']}.get(top)
    if never is None:
        raise ValueError(f'{archive}: unknown archive')
    if missing := [path for path in never if path not in removed]:
        raise ValueError(f'{archive}: the list does not name {missing}')
    if still := [path for path in removed if path in inside]:
        raise ValueError(f'{archive}: still holds {still}')
    return len(removed)


if __name__ == '__main__':
    match sys.argv[1:]:
        case ['gpgpu-sim', target]: gpgpu_sim(target)
        case ['numba', source, target]: numba(source, target)
        case ['check', archive]: print(f'{archive}: {check(archive)} files taken out, none of them is inside')
        case ['list', archive]: sys.stdout.buffer.write(read_list(archive)[2])
        case _: sys.exit(__doc__)

// SPDX-License-Identifier: MIT
// node build-md.mjs sources.json SOURCEDIR: writes BUILD.md there, a release file:
// where each source file comes from, and how to build and relink everything.
import fs from 'node:fs';
const [, , pins, dir] = process.argv;
const {sources} = JSON.parse(fs.readFileSync(pins));
const total = sources.reduce((sum, row) => sum + row.size, 0);
const short = sources.filter(row => row.removed);
fs.writeFileSync(dir + '/BUILD.md', `# Build and relink the GPU runtime

The files that a page loads are made from the source files of the same release. Three things are not built here:
Pyodide's program files, NumPy's package and the build tools. "Pyodide and NumPy" below says how to make the first two.

You need Ubuntu 24.04 on x86-64, about 15 GB of disk, 8 GB of memory and a network. The tools are:

\`\`\`sh
sudo apt-get install bison flex clang-18 llvm-18 cmake ninja-build gzip git curl
\`\`\`

and Node.js 22 and \`uv\`. \`runtime/tools/versions.txt\` has the exact versions. The build downloads the pinned
Emscripten, Python and Python build tools by itself and checks each one.

## Build

Download every source file of the release into one empty folder. Then:

\`\`\`sh
tar xf runtime-gpu-source.tar.gz
mkdir runtime-gpu/downloads
mv ${sources.map(row => row.file).join(' ')} runtime-gpu/downloads/
cd runtime-gpu
runtime/build.sh
\`\`\`

The files are then in \`out/runtime\`. The same tools give the same bytes. The build takes one to three hours on four
cores. Most of that time goes into LLVM. When Ubuntu offers other versions of the tools, the build stops.
\`ALLOW_OTHER_TOOLS=1 runtime/build.sh\` goes on with them, and can give other bytes.

On the site, each \`.mjs\` file of this project and \`sw.js\` starts with three more lines, which name the version and its
source. The page files and two Python files come from \`runtime/js\` and \`runtime/python\` as they are.

## Change and relink

Change what you like and run \`runtime/build.sh PART\` and then \`runtime/build.sh pages\`. The parts are:

| Part | What it makes | Minutes on four cores |
|---|---|---|
| \`gpgpu-sim\` | the simulator, \`simulated-gpu.so\` | about 5 |
| \`libm\` | the maths functions, \`libm-nvptx.json\` | about 1 |
| \`nvptx\` | the compiler, \`nvptx.wasm\` | 60 to 150 |
| \`python-packages\` | Numba and llvmlite | about 10 |
| \`pages\` | the files together, with Pyodide and NumPy | about 1 |

To change an archive's code, unpack the archive, change it, pack it again under the same name in \`downloads\`, and put
its new size and SHA-256 in \`runtime/sources.json\`.

The new files work in place of the old ones, in your own copy of the page. Take \`offline-manifest.json\` out of that
copy: it holds the old sizes and SHA-256, and the page would refuse the new files. Two things more to know:

- \`preview.py\` in the offline archive refuses changed files. Serve the folder with another web server on 127.0.0.1.
- If the browser kept or saved an earlier copy at the same address, remove that first: clear the data of that site.

## Archives with files taken out

${short.map(row => `- \`${row.file}\` is ${row.name === 'numba' ? 'Numba' : 'GPGPU-Sim'} without the files that \`${row.removed}\` lists, with the reasons. The original: ${row.original}`).join('\n')}

The same list is inside the archive as \`FILES-REMOVED.txt\`. Every other file is as in the original.
\`runtime/tools/cut_down.py\` in this project's source made both archives and makes them again with the same bytes. The
released files are built from these archives, not from the originals. The licences of GPGPU-Sim and Numba do not ask for
source. Every licence that does gets the full source below.

## Pyodide and NumPy

\`pyodide.asm.js\`, \`pyodide.asm.wasm\`, \`pyodide-lock.json\`, the standard library and the NumPy package are Pyodide 0.27.7's
own files, checked by SHA-256. We compiled the Python files inside the standard library and NumPy ahead of time:
\`runtime/tools/precompile.mjs\`. To build Pyodide from source, unpack \`pyodide-0.27.7-source.tar.gz\` and follow
\`docs/development/building-from-sources.md\` in it. Its build files name the other archives and put its changes on them.
Put these files where the build looks for them, or let the build download them:

| Archive here | Name in Pyodide's build |
|---|---|
| \`cpython-3.12.7.tar.gz\` | \`cpython/downloads/Python-3.12.7.tgz\`. That file comes from python.org, ours from CPython's own tag. The column "How it was checked" has the difference |
| \`libffi-f08493d.tar.gz\`, \`hiwire-6a1e672.tar.gz\` | the commits in \`cpython/Makefile\` and \`Makefile\` |
| \`bzip2-1.0.6.zip\`, \`zlib-1.2.13-tag.tar.gz\` | the ports of Emscripten 3.1.58 |
| \`emscripten-3.1.58.tar.gz\` | the compiler. The changes are in \`emsdk/patches\` |
| \`numpy-2.0.2.tar.gz\` | \`packages/numpy\` |

We did not build Pyodide from source ourselves.

## The source files

| Name | Version | Licence | File | Bytes | SHA-256 | From | How it was checked |
|---|---|---|---|---|---|---|---|
${sources.map(r => `| ${r.name} | ${r.version} | ${r.licence} | \`${r.file}\` | ${r.size.toLocaleString('en')} | \`${r.sha256}\` | ${r.original ?? r.url} | ${r.confirmed} |`).join('\n')}

Beside them: \`runtime-gpu-source.tar.gz\`, this project's own source at the release's commit, with the parsers that Bison
and Flex wrote in \`runtime/generated\`; \`linked-objects.txt\`; and the two lists of files taken out. \`SHA256SUMS\` on the
release lists every file.

\`linked-objects.txt\` lists the objects inside the simulator and the compiler, from the linker's own maps, and the source
files of the maths library. The libraries of Emscripten come ready-made in the pinned Emscripten. Their source is in the
two \`emscripten\` archives, in \`system/lib\`. \`embuilder build --force NAME\` makes a library again.
`);
console.log(`BUILD.md names ${sources.length} archives, ${total.toLocaleString('en')} bytes`);

// SPDX-License-Identifier: MIT
// Builds and runs tests/linux/programs in a released runtime-linux, in Chromium: gpucc, gpu.h and the
// library as they would be in its C set. Nothing of runtime-gpu's page is used.
//
//   npm ci --prefix tests/browser --ignore-scripts
//   CHROMIUM=/usr/bin/google-chrome node tests/linux/browser.mjs SITE VERSION [WORKDIR] [LETTERS]
//
// SITE holds runtime-linux/VERSION/, from the offline archive of a release of runtime-linux.
// WORKDIR is where runtime/recipes/gpgpu-sim-linux/build.sh built. LETTERS: only tests with it in their build line.
import {createRequire} from 'node:module';
import {createServer} from 'node:http';
import {readFileSync, existsSync, statSync} from 'node:fs';
import {extname, join, normalize, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {files, tests, wrong} from './programs.mjs';

const [site, version, work = fileURLToPath(new URL('../../build/gpgpu-sim-linux', import.meta.url)), only = ''] = process.argv.slice(2);
if (!version) throw Error('usage: browser.mjs SITE VERSION [WORKDIR] [LETTERS]');
let chromium;
try { ({chromium} = createRequire(new URL('../browser/package.json', import.meta.url))('playwright')); } catch { ({chromium} = createRequire(import.meta.url)('playwright')); }
const types = {'.mjs': 'text/javascript', '.js': 'text/javascript', '.html': 'text/html', '.json': 'application/json', '.wasm': 'application/wasm'};
const root = resolve(site);
const server = createServer((request, response) => {
  const name = decodeURIComponent(new URL(request.url, 'http://x').pathname), file = join(root, normalize(name));
  if (name === '/') return response.writeHead(200, {'content-type': 'text/html'}).end('<!doctype html><title>test</title>');
  if (!file.startsWith(root) || !existsSync(file) || !statSync(file).isFile()) return response.writeHead(404).end();
  response.writeHead(200, {'content-type': types[extname(file)] ?? 'application/octet-stream'}).end(readFileSync(file));
});
await new Promise(done => server.listen(0, '127.0.0.1', done));
const browser = await chromium.launch({executablePath: process.env.CHROMIUM || undefined});
let failures = 0;
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(0);
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  const began = Date.now();
  await page.evaluate(async version => {
    const {launch} = await import(`/runtime-linux/${version}/runtime.mjs`);
    Object.assign(window, await launch(new AbortController().signal, error => console.error('linux', error)));
  }, version);
  console.log(`Linux started in ${((Date.now() - began) / 1000).toFixed(1)} s`);
  const run = async script => { const t = Date.now(), r = await page.evaluate(s => guest.run(s), script); return {...r, seconds: (Date.now() - t) / 1000}; };
  const put = (name, bytes) => page.evaluate(([name, text]) => vm.create_file(name, Uint8Array.from(atob(text), c => c.charCodeAt(0))), [name, Buffer.from(bytes).toString('base64')]);
  const tools = ['libsimulated-gpu.so', 'gpgpusim.config', 'gpu.h', 'gpu-direct.o', 'gpucc'];
  for (const name of tools) await put(name, readFileSync(join(work, 'out', name)));
  for (const [name, text] of Object.entries(files)) await put(name, Buffer.from(text));
  // A folder that programs cannot write to, as on the C set's disk. The agent's limit on files is too small for the library.
  const ready = await run(`set -e; ulimit -f unlimited; mkdir -p /opt/gpu /tmp/w; cd /mnt/host; cp ${tools.join(' ')} /opt/gpu/; cp ${Object.keys(files).join(' ')} /tmp/w/
cd /opt/gpu; chmod 644 *; chmod 755 gpucc; cd /tmp/w; ls >/tmp/before; clang --version | head -1`);
  console.log(ready.out.trim(), ready.err);
  if (ready.status) throw Error('the files did not get into Linux');
  for (const test of tests.filter(t => t.build.includes(only))) {
    const built = await run(`cd /tmp/w && /opt/gpu/gpucc ${test.build}`);
    let result = built, step = 'build';
    if (test.run && !built.status && !built.out && !built.err) { result = await run(`cd /tmp/w && ${test.run}`); step = 'run'; }
    const problem = test.run && step === 'build' ? 'the build' : wrong(test, result);
    if (problem) failures++;
    console.log(`${problem ? 'WRONG ' : 'right '} gpucc ${test.build} (${built.seconds.toFixed(1)} s)${step === 'run' ? `; ${test.run} (${result.seconds.toFixed(1)} s)` : ''}`);
    if (problem) console.log(`  ${problem} is not as expected, status ${result.status}\n--- out\n${result.out}\n--- err\n${result.err}`);
  }
  const left = await run('cd /tmp/w; ls | grep -vxFf /tmp/before; ls /tmp/gpgpusim-module* 2>/dev/null; ls -l add rows 2>/dev/null | awk \'{print $5, $9}\'');
  console.log('files made: ' + left.out.trim().split('\n').join(', '));
} finally { await browser.close(); server.close(); }
if (failures) { console.log(`${failures} wrong`); process.exit(1); }
console.log('all right');

// SPDX-License-Identifier: MIT
// The served runtime in headless Chromium, through its frame, as a course uses it: starts,
// saved copies, bad networks, Stop and the time limit. programs.mjs tests the programs.
//
//   npm ci --prefix tests/browser --ignore-scripts
//   CHROMIUM=/usr/bin/google-chrome node tests/browser/check.mjs SITE
//
// SITE holds runtime-gpu/<version>/, as tools/release/make.py writes it:
//
//   runtime/build.sh && runtime/tools/collect-source.sh own
//   python3 -B tools/release/make.py folder out/runtime out/source VERSION COMMIT MADE    # SITE is MADE/site
import assert from 'node:assert/strict';
import {COMPILER_FILES, FEATURES, START_FILES} from '../../runtime/js/frame.mjs';
import {site} from '../../runtime/tools/site.mjs';
import {open, run} from './site.mjs';

if (!process.argv[2]) throw Error('usage: check.mjs SITE');
const at = await open(process.argv[2]), {state, manifest, base} = at;
const {fresh, visit, raw, ask, events} = at;
const papers = manifest.files.filter(file => file.kind !== 'runtime').map(file => file.path);
const RUNTIME = [...START_FILES, ...COMPILER_FILES];
// The simulator for Linux. No page here loads it, and the button does not save it.
const LINUX = manifest.sets.linux.files, own = manifest.files.length - LINUX.length;

const program = add => `import numpy as np
from numba import cuda

@cuda.jit
def add(values):
    i = cuda.grid(1)
    if i < values.size:
        values[i] += ${add}

numbers = cuda.to_device(np.array([1, 2, 3], dtype=np.int32))
add[1, 4](numbers)
print(numbers.copy_to_host())
`;
const FOREVER = 'while True:\n    pass\n';
async function works(add = 5) {
  const reply = await ask('run', {source: program(add), mode: 'cuda'});
  assert.equal(reply.error, undefined, reply.error);
  assert.equal(reply.stdout, `[${1 + add} ${2 + add} ${3 + add}]\n`);
  return reply;
}
// Wait until the service worker has kept what the start used.
async function settled(want) {
  for (let i = 0; i < 300; i++) {
    const {kept} = await ask('usage');
    if (kept.files >= want) return kept;
    await at.page.waitForTimeout(200);
  }
  throw Error("The start's files were not kept");
}
const saved = () => at.page.waitForFunction(() => /every file checked/.test(document.getElementById('state').textContent), null, {timeout: 120000});

await run(at, {
  async 'a first visit starts, runs, and then keeps the notices before the files'() {
    await visit();
    const hello = await ask('hello');
    assert.deepEqual([hello.runtime, hello.version, hello.saved, hello.features], [site.runtime, site.version, 'none', [...FEATURES]]);
    assert.equal((await raw('run', {source: ''})).code, 'not-started');
    const began = Date.now();
    const start = await ask('start');
    const ready = Date.now() - began, reply = await works();
    console.log(`    ready after ${ready} ms, first result after ${Date.now() - began} ms; ${JSON.stringify(start.times)}; ` +
      `memory ${(reply.memory / 2 ** 20).toFixed(0)} MB`);
    // Nothing but the runtime's own files was asked for up to here.
    assert.deepEqual([...new Set(state.log)].filter(name => ![...RUNTIME, 'frame.html', 'frame.mjs', 'download.mjs', 'sw.js', 'offline-manifest.json'].includes(name)), []);
    await settled(own - 4);           // all but the reports that a course loads itself, and sw.js
    const kept = await at.page.evaluate(async () => (await (await caches.open((await caches.keys())[0])).keys()).map(r => r.url));
    const names = kept.map(url => url.slice(base.length)), sealed = names.indexOf('offline-manifest.json');
    assert.deepEqual(names.slice(0, sealed).sort(), [...papers].sort());
    for (const name of RUNTIME) assert.ok(names.indexOf(name) > sealed, name);
    assert.deepEqual((await events()).filter(e => e.event !== 'compiler'), []);
  },
  async 'a second visit asks the server for no file of the runtime'() {
    state.log.length = 0;
    await visit();
    const start = await ask('start');
    assert.deepEqual([start.saved, start.status.state, start.checked.files], ['none', 'hosted', START_FILES.length]);
    await works();
    assert.deepEqual(state.log.filter(name => manifest.files.some(file => file.path === name) && name !== 'sw.js'), []);
  },
  async 'kept files start with no network'() {
    state.online = false;
    await visit(); await ask('start'); await works(4);
    assert.deepEqual((await events()).filter(e => e.event !== 'compiler'), []);
    state.online = true;
  },
  async 'Stop and the time limit end a program'() {
    await visit(); await ask('start');
    await works();
    await at.page.evaluate(source => { window.running = ask('run', {source, mode: 'cuda'}); }, FOREVER);
    await at.page.waitForTimeout(500);
    assert.deepEqual(await ask('stop'), {stopped: true});
    assert.equal((await at.page.evaluate(() => running)).error, 'Stopped');
    assert.equal((await raw('run', {source: 'print(1)'})).code, 'not-started');
    await ask('start');
    const late = await ask('run', {source: FOREVER, mode: 'cuda', limit: 2000});
    assert.deepEqual([late.ended, late.timeout, late.stdout], [true, true, '']);
    assert.match(late.error, /^The program ran for more than 2 seconds/);
    await ask('start'); await works();
    assert.equal((await raw('run', {mode: 'cuda'})).code, 'bad-request');
    assert.deepEqual((await events()).filter(e => e.event === 'crash'), []);
  },
  async 'the compiler loads late when the page asks for it'() {
    await visit();
    assert.equal((await ask('start', {compiler: 'late'})).compiler, 'late');
    assert.deepEqual((await events()).filter(e => e.event === 'compiler'), []);
    await works(9);
    assert.deepEqual((await events()).filter(e => e.event === 'compiler').map(e => e.state), ['starts', 'ready']);
  },
  async 'the button in the frame saves every file for Python programs'() {
    await visit();
    await at.page.click('#save');
    await saved();
    const hello = await ask('hello');
    assert.deepEqual([hello.saved, hello.kept.files, hello.sets], ['complete', own, {core: true, linux: false}]);
    assert.equal((await ask('verify')).complete, true);
  },
  async 'a damaged copy does not start'() {
    await at.page.evaluate(async () => {
      const cache = await caches.open((await caches.keys()).find(name => name.startsWith('runtime http'))), url = new URL('simulated-gpu.so', location).href;
      const bytes = new Uint8Array(await (await cache.match(url)).arrayBuffer());
      bytes[1000] ^= 1;
      await cache.put(url, new Response(bytes));
    });
    await visit();
    const reply = await raw('start');
    assert.deepEqual([reply.code, reply.detail.damaged], ['damaged', ['simulated-gpu.so']]);
    await at.page.click('#save');
    await saved();
    await ask('start'); await works();
  },
  async 'a withdrawn version does not start from kept files'() {
    state.status = 'withdrawn';
    await visit();
    const reply = await raw('start');
    assert.deepEqual([reply.code, reply.error], ['withdrawn', 'Withdrawn in a test.']);
    state.status = 'hosted';
  },
  async 'a file that is not there, and a new try'() {
    for (const name of ['worker.mjs', 'pyodide.asm.wasm', 'python_stdlib.zip', 'simulated-gpu.so', 'numba-runtime.py']) {
      await fresh(); await visit();
      state.bad[name] = [404];
      const reply = await raw('start');
      assert.deepEqual([name, reply.code, reply.detail?.missing], [name, 'network', [name]], JSON.stringify(reply));
      assert.match(reply.error, /The network did not deliver one of its files/);
      assert.deepEqual((await events()).filter(e => e.event === 'crash').map(e => e.code), ['network']);
      await ask('start'); await works();
    }
  },
  async 'a compiler that does not come, and a new try'() {
    await fresh(); await visit();
    state.bad['nvptx.wasm'] = [404, 404, 404, 404, 404, 404];
    await ask('start');
    const reply = await raw('run', {source: program(5), mode: 'cuda'});
    assert.deepEqual([reply.code, reply.detail?.missing], ['network', ['nvptx.wasm']], JSON.stringify(reply));
    state.bad = {};
    await works();
  },
  async 'a file that goes silent is fetched again, and the page hears of it'() {
    await fresh(); await visit();
    state.bad['simulated-gpu.so'] = ['silent', 503];
    await ask('start'); await works();
    assert.deepEqual((await events()).filter(e => e.event === 'network').map(e => [e.state, e.path]), [['waiting', 'simulated-gpu.so'], ['ok', 'simulated-gpu.so']]);
  },
  async 'something else in place of a file'() {
    for (const [name, bad] of [['worker.mjs', 'page'], ['pyodide.asm.js', 'half'], ['pyodide-lock.json', 'page'], ['numba-runtime.py', 'half'], ['simulated-gpu.so', 'page']]) {
      // Once: it is fetched again, and nothing else shows. Twice: the network is to blame, and nothing wrong is kept.
      await fresh(); await visit();
      state.bad[name] = [bad];
      await ask('start'); await works();
      assert.deepEqual((await events()).filter(e => e.event === 'crash'), [], name);
      await fresh(); await visit();
      state.bad[name] = [bad, bad];
      const reply = await raw('start');
      assert.deepEqual([name, reply.code, reply.detail?.missing], [name, 'network', [name]], JSON.stringify(reply));
      assert.match(reply.error, /sign-in page/);
      await ask('start'); await works();
    }
  },
  async 'a browser that refuses storage, or has no service worker'() {
    for (const [storage, worker] of [[true, false], [false, true], [true, true]]) {
      await fresh();
      await at.context.addInitScript(([storage, worker]) => {
        const refuse = () => { throw new DOMException('Access is denied', 'SecurityError'); };
        if (storage) for (const name of ['keys', 'open', 'match', 'has', 'delete']) CacheStorage.prototype[name] = async () => refuse();
        if (worker) delete Navigator.prototype.serviceWorker;
      }, [storage, worker]);
      await visit();
      const hello = await ask('hello');
      assert.deepEqual([hello.saved, hello.storage], ['none', !storage]);
      await ask('start'); await works();
      assert.deepEqual((await events()).filter(e => e.event !== 'compiler'), []);
      if (storage) {
        assert.match(await at.page.textContent('#state'), /^This browser does not let this page save files/);
        await at.page.click('#save');
        await at.page.waitForFunction(() => /does not let this page save/.test(document.getElementById('state').textContent));
      }
    }
  },
  async 'Stop during a start, and a new start'() {
    for (const name of ['worker.mjs', 'simulated-gpu.so']) {
      await fresh(); await visit();
      state.bad[name] = ['silent'];
      await at.page.evaluate(() => { window.early = ask('start'); });
      while (state.bad[name].length) await at.page.waitForTimeout(50);
      const began = Date.now();
      assert.deepEqual(await ask('stop'), {stopped: true});
      const reply = await at.page.evaluate(() => early);
      assert.deepEqual([reply.ok, reply.error], [false, 'Stopped']);
      assert.ok(Date.now() - began < 2000);
      assert.deepEqual(await ask('stop'), {stopped: false});
      assert.equal((await raw('run', {source: 'print(1)'})).code, 'not-started');
      await ask('start'); await works();
      assert.deepEqual((await events()).filter(e => e.event === 'crash'), []);
    }
  },
  async 'no network at the start'() {
    await fresh(); await visit();
    await at.page.waitForFunction(() => navigator.serviceWorker.controller);
    state.online = false;
    await at.context.setOffline(true);
    const reply = await raw('start');
    assert.equal(reply.code, 'offline-missing', JSON.stringify(reply));
    await at.context.setOffline(false);
    state.online = true;
    await ask('start'); await works();
  },
});

// SPDX-License-Identifier: MIT
// Ported from runtime/js/frame.mjs of snowch-labs/runtime-riscv (MIT), which came from
// snowch-labs/runtime-linux. The saving, checking and status parts are the same. New: the
// requests are those of a GPU program, a time limit ends the worker, and the compiler is
// loaded late when memory is short.
//
// The runtime's frame (runtime release contract, section 3, "Offline
// copies"). A course loads frame.html from the runtime's version folder in a
// same-origin frame, so the runtime's own worker, sw.js, sees every request
// the runtime makes. The course talks to the frame over a MessageChannel.
//
// The exported functions take what they need as arguments, so the tests can
// run them in Node with a fake cache and fetch. The page code at the end runs
// only in a browser.

import {download, isOffline, isScript, network, wait, STALL_MS, QUIET_MS} from './download.mjs';

export const MANIFEST = 'offline-manifest.json';
export const STATUS = '../status.json';
// Whether the worker keeps what the runtime fetches: one mark for every
// version of this runtime, in a cache of its own, so that removing a
// version's files does not turn keeping back on.
export const SETTINGS = 'runtime settings';
export const keepKey = (base) => new URL('../keep', base).href;
// Written by a save the learner asked for. A resume needs it.
export const consentKey = (base) => new URL(MANIFEST + '?consent', base).href;
const VERSION_FORM = /^v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:-rc\.(?:0|[1-9][0-9]*))?$/;

// Save requests carry this header, so the worker sends them to the network.
export const SAVE_HEADER = 'x-runtime-save';
const SAFE = /^(?!\/)(?!.*(?:^|\/)\.\.?(?:\/|$))[A-Za-z0-9._+\/-]+$/;
const DIGEST = /^[0-9a-f]{64}$/;
export const KINDS = ['runtime', 'notice', 'licence'];
const NOTICE_KINDS = ['notice', 'licence'];

// The same name as CACHE in sw.js: one cache per version folder.
export const cacheName = (base) => 'runtime ' + base;

const hex = (buffer) => Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, '0')).join('');
export const sha256 = async (buffer) => hex(await crypto.subtle.digest('SHA-256', buffer));

// Check the decoded bytes, never Content-Length: Pages compresses some files.
export async function matches(entry, buffer) {
  return buffer.byteLength === entry.size && await sha256(buffer) === entry.sha256;
}

// The manifest's bytes: {runtime, version, files: [{path, size, sha256,
// kind}], sets: {core: {title}, name: {title, files: [path]}}}. kind is the
// inventory's: runtime, notice or licence. The worker keeps every notice and
// licence row before any other file. sets are the parts a learner can save
// (save rule 10): core is every file in no add-on; each add-on lists its
// files.
export function readManifest(bytes, version) {
  const m = JSON.parse(new TextDecoder().decode(bytes));
  if (!m || m.version !== version || !Array.isArray(m.files) || !m.files.length) throw Error('Unexpected offline manifest');
  const seen = new Set();
  for (const f of m.files) {
    if (!f || typeof f.path !== 'string' || !SAFE.test(f.path) || f.path === MANIFEST || seen.has(f.path) ||
        !Number.isSafeInteger(f.size) || f.size < 0 || !DIGEST.test(f.sha256) || !KINDS.includes(f.kind))
      throw Error('Unexpected offline manifest row');
    seen.add(f.path);
  }
  if (m.sets !== undefined) {
    const names = m.sets && typeof m.sets === 'object' ? Object.keys(m.sets) : [];
    if (!names.includes('core') || m.sets.core.files !== undefined || !names.every((n) => /^[a-z][a-z0-9-]{0,31}$/.test(n) &&
        typeof m.sets[n]?.title === 'string' && (n === 'core' || (Array.isArray(m.sets[n].files) &&
        m.sets[n].files.every((p) => seen.has(p))))))
      throw Error('Unexpected offline manifest sets');
  }
  return m;
}

// What the site's status.json says about this version, for a saved copy:
// start: whether the page may start the saved copy;
// notice: why it may not (a rights withdrawal), or why it warns;
// update: whether the learner should move to the version the course pins.
// An unreadable status.json (offline) never stops a saved copy.
export function judge(entry) {
  if (!entry) return {start: true, state: 'unknown'};
  if (entry.withdrawn) return {start: false, state: entry.state, withdrawn: true, notice: entry.notice, update: true};
  if (entry.state === 'hosted') return {start: true, state: 'hosted'};
  if (entry.state === 'retired' && entry.superseded) return {start: true, state: 'retired', update: true};
  const warning = {start: true, state: entry.state, warn: true, notice: entry.reason ?? null, update: true};
  for (const key of ['correction', 'source']) if (entry[key]) warning[key] = entry[key];
  return warning;
}

// Fetch one file for the saved copy, from the network and not through the
// worker's cache.
export const fetchFile = (url, options = {}) =>
  download(url, {...options, init: {cache: 'no-store', redirect: 'error', headers: {[SAVE_HEADER]: '1'}}});

// Read status.json from the network, never a cache. It counts as
// unreachable when it cannot be read, or has not answered in full after
// limitMs: it must not hold up a start for ever.
export async function readStatus(base, version, fetcher = fetch, limitMs = STALL_MS) {
  const controller = new AbortController();
  let timer;
  const late = new Promise((resolve) => {
    timer = setTimeout(() => { resolve({reachable: false, late: true, entry: null}); controller.abort(); }, limitMs);
  });
  const read = async () => {
    try {
      const response = await fetcher(new URL(STATUS, base).href, {cache: 'no-store', headers: {[SAVE_HEADER]: '1'},
        signal: controller.signal});
      if (!response.ok) return {reachable: true, http: response.status, entry: null};
      const all = await response.json();
      return {reachable: true, entry: all?.versions?.[version] ?? null};
    } catch {
      return {reachable: false, entry: null};
    }
  };
  try {
    return await Promise.race([read(), late]);
  } finally {
    clearTimeout(timer);
  }
}

// Save every file the manifest lists into the version's cache, and the
// manifest with them. A file already saved is kept if it still verifies,
// so a repair fetches only what is missing or damaged. As the worker
// keeps (save rule 9): every notice and licence row first, then the
// manifest, then the rest, and nothing more if a notice could not be
// saved. So an interrupted save never holds a binary without its notices,
// and a cache that holds the manifest holds every notice. gone(): whether the
// copy was removed meanwhile, so that there is nothing left to save into.
export async function save({base, manifestBytes, manifest, cache, fetcher = fetch, sleep = wait,
  concurrency = 6, progress, gone = () => false} = {}) {
  const files = manifest.files;
  const stats = {files: files.length, reused: 0, fetched: 0, replaced: 0, retries: 0, errors: []};
  let done = 0, quota = false;
  async function one(entry) {
    const url = new URL(entry.path, base).href;
    const old = await cache.match(url);
    if (old) {
      if (await matches(entry, await old.arrayBuffer())) return void stats.reused++;
      stats.replaced++;
    }
    const {response, buffer} = await fetchFile(url, {fetcher, sleep, onRetry: () => stats.retries++});
    if (!await matches(entry, buffer)) throw Error('Checksum mismatch ' + entry.path);
    await cache.put(url, new Response(buffer, {headers: {
      'content-type': response.headers.get('content-type') || 'application/octet-stream',
      'x-sha256': entry.sha256}}));
    stats.fetched++;
  }
  const failed = (error) => {
    // The device is full: stop at the first quota error, not after every file.
    if (error?.name === 'QuotaExceededError') quota = true;
    stats.errors.push(String(error?.message || error));
  };
  async function each(list) {
    let next = 0;
    async function lane() {
      while (next < list.length && !quota && !gone()) {
        const entry = list[next++];
        await one(entry).catch(failed);
        progress?.(++done, files.length);
      }
    }
    await Promise.all(Array.from({length: Math.min(concurrency, list.length)}, lane));
  }
  await each(files.filter((f) => NOTICE_KINDS.includes(f.kind)));
  if (!stats.errors.length) {
    await cache.put(new URL(MANIFEST, base).href,
      new Response(manifestBytes, {headers: {'content-type': 'application/json'}})).catch(failed);
  }
  if (!stats.errors.length) await each(files.filter((f) => !NOTICE_KINDS.includes(f.kind)));
  const result = {...stats, complete: stats.errors.length === 0 && !quota && !gone(), errors: stats.errors.slice(0, 10),
    errorCount: stats.errors.length};
  if (quota) result.code = 'quota';
  if (gone()) result.code = 'removed';
  return result;
}

// The saved manifest, or null when this version was never saved here.
export async function savedManifest(base, version, cache) {
  const hit = await cache.match(new URL(MANIFEST, base).href);
  return hit ? readManifest(await hit.arrayBuffer(), version) : null;
}

// Read every saved file back and check its size and SHA-256.
export async function verify(base, manifest, cache) {
  const result = {files: manifest.files.length, ok: 0, missing: [], damaged: []};
  for (const entry of manifest.files) {
    const hit = await cache.match(new URL(entry.path, base).href);
    if (!hit) result.missing.push(entry.path);
    else if (await matches(entry, await hit.arrayBuffer())) result.ok++;
    else result.damaged.push(entry.path);
  }
  return {...result, complete: result.ok === result.files};
}

// Every file of a start. A start with kept or saved files checks each one against the
// saved manifest first. The worker checks the compiler's files when it loads them.
export const START_MODULES = ['worker.mjs'];
export const START_FILES = [...START_MODULES, 'pyodide.asm.js', 'pyodide.asm.wasm', 'pyodide-lock.json', 'python_stdlib.zip',
  'numpy-2.0.2-cp312-cp312-pyodide_2024_0_wasm32.whl', 'numba-0.68.1-cp312-cp312-pyodide_2024_0_wasm32.whl', 'llvmlite.zip',
  'numba-runtime.py', 'cpu-runner.py', 'timeline.py', 'simulated-gpu.so', 'gpgpusim.config'];
// Loaded after the start.
export const COMPILER_FILES = ['nvptx.wasm', 'libm-nvptx.json'];

// Return the start files whose saved bytes differ from the saved manifest. A file
// the copy does not hold comes from the network.
export async function damagedFiles(base, manifest, cache) {
  const bad = [];
  for (const name of START_FILES) {
    const entry = manifest.files.find((f) => f.path === name);
    const hit = entry && await cache.match(new URL(name, base).href);
    if (!entry || (hit && !await matches(entry, await hit.arrayBuffer()))) bad.push(name);
  }
  return bad;
}

// The add-on sets of a manifest: [name, {title, files}], core left out.
const addons = (manifest) => Object.entries(manifest.sets ?? {}).filter(([name]) => name !== 'core');

// The rows a save of these sets holds: core, which is every file in no
// add-on, and the named add-ons. names: 'all', or a list of add-on names.
export function chosen(manifest, names) {
  if (names === 'all' || !manifest.sets) return manifest.files;
  const listed = new Set(addons(manifest).flatMap(([, set]) => set.files));
  const want = new Set(addons(manifest).filter(([name]) => names.includes(name)).flatMap(([, set]) => set.files));
  return manifest.files.filter((f) => !listed.has(f.path) || want.has(f.path));
}

// Each set's size, and what the cache holds of it: {name: {title, files,
// bytes, kept: {files, bytes}, saved}}. saved: every file of the set is there.
export async function setsHeld(base, manifest, cache) {
  const have = new Set(cache ? (await cache.keys()).map((r) => r.url) : []);
  const rows = new Map(manifest.files.map((f) => [f.path, f]));
  const sets = manifest.sets ?? {core: {title: 'Everything'}};
  const out = {};
  for (const [name, set] of Object.entries(sets)) {
    const files = name === 'core' ? chosen(manifest, []) : set.files.map((p) => rows.get(p));
    const kept = files.filter((f) => have.has(new URL(f.path, base).href));
    const sum = (list) => list.reduce((n, f) => n + f.size, 0);
    out[name] = {title: set.title, files: files.length, bytes: sum(files),
      kept: {files: kept.length, bytes: sum(kept)}, saved: kept.length === files.length};
  }
  return out;
}

// How much of the manifest a cache holds, by the manifest's sizes.
export async function held(base, manifest, cache) {
  const have = new Set((await cache.keys()).map((r) => r.url));
  let files = 0, bytes = 0;
  for (const f of manifest.files) {
    if (have.has(new URL(f.path, base).href)) {
      files++;
      bytes += f.size;
    }
  }
  return {files, bytes};
}

export const totals = (manifest) => ({files: manifest.files.length,
  bytes: manifest.files.reduce((sum, f) => sum + f.size, 0)});

// What this frame can do. A page uses a command only when its name is here:
// - numba: run and prepare, for Python programs that use Numba's CUDA support (INTERFACE.md);
// - two-gpus: mode 'multi-cuda' in run;
// - ready: ready-made PTX in start and run, and entries in run;
// - trace: the event {event: 'trace', ...} with traceId in run;
// - network: the event {event: 'network', state, path} while files do not come;
// - memory: the event {event: 'compiler', state}, and compiler: 'late' in start.
export const FEATURES = Object.freeze(['numba', 'two-gpus', 'ready', 'trace', 'network', 'memory', 'counts', 'cycles', 'copies', 'timeline', 'disk']);
// The commands that go to the worker. INTERFACE.md describes them.
const MACHINE = ['run', 'prepare'];
// How long a program may run, if the page does not say.
export const RUN_MS = 60000;

// Plain words for a runtime that could not start or that stopped by itself.
export function crashed(error, offline = false) {
  const cause = String(error?.message || error);
  if (error instanceof Refused) return {code: error.code, error: error.message, detail: error.detail};
  if (error?.code === 'network') {
    const file = error.path ? ' (' + error.path + ')' : '', detail = {missing: error.path ? [error.path] : [], cause};
    if (error.wrong && !offline) return {code: 'network', detail, error: 'The runtime did not start. The network sent something ' +
      'else in place of one of its files' + file + '. If this network has a sign-in page, sign in. Then start the runtime again.'};
    return offline ? {code: 'offline-missing', detail, error: 'The runtime did not start. It needs a file that is not on this ' +
      'device' + file + ', and there is no network. Connect to the internet, then start the runtime again.'} :
    {code: 'network', detail, error: 'The runtime did not start. The network did not deliver one of its files' + file +
      '. Check your connection, then start the runtime again.'};
  }
  if (error?.code === 'memory') return {code: 'memory', detail: {cause}, error: 'This page ran out of memory. ' +
    'Close other tabs or apps, then start the runtime again.'};
  return {code: 'crash', detail: {cause}, error: 'The simulator stopped unexpectedly (' + cause + '). Start the runtime again.'};
}

// How long nothing must run before the worker keeps what it holds.
export const CALM_MS = 3000;

// How long a start with kept or saved files waits for status.json.
export const STATUS_MS = 4000;
// How long a file that came waits for the manifest, to be checked against it.
export const MANIFEST_MS = 4000;

class Refused extends Error {
  constructor(code, message, detail) {
    super(message);
    this.code = code;
    this.detail = detail;
  }
}

// The frame's commands. env: {base, version, runtime, caches, fetcher,
// activated, launch, storage, emit, offline, calm, memory}.
// activated() says whether the learner just acted. emit(event) sends an
// event to every connected port. launch({onCrash, onNetwork, progress}) starts the
// machine and resolves to {ask(name, data), close(), times}. memory: see memoryMarks().
export function commands(env) {
  const {base, version} = env;
  const name = cacheName(base);
  const open = () => env.caches.open(name);
  let removals = 0;
  let running = null, starting = null, giveUp = null, busy = 0, still;
  // Tell the worker when nothing starts or runs, so that the notices of a
  // first visit do not compete with the first run. ms: a page often runs
  // a program just after a start.
  function calm(ms = CALM_MS) {
    clearTimeout(still);
    if (busy) return;
    still = setTimeout(() => env.calm?.(), ms);
    still.unref?.();
  }
  async function under(work) {
    busy++;
    clearTimeout(still);
    try {
      return await work();
    } finally {
      busy--;
      calm();
    }
  }
  // A browser can refuse storage: its settings, or a private window. Then every use of
  // caches throws, or there is no caches at all. Nothing is kept then, and the runtime starts.
  const names = async () => { try { return await env.caches.keys(); } catch { return []; } };
  const storage = async () => { try { await env.caches.keys(); return true; } catch { return false; } };
  const exists = async (cache = name) => (await names()).includes(cache);
  async function writable(cache) {
    try { return await env.caches.open(cache); } catch (error) {
      if (error?.name === 'QuotaExceededError') throw error;
      throw new Refused('no-storage', 'This browser does not let this page save files, so nothing was saved. ' +
        'Its settings or a private window can cause that. The runtime works without it, with a connection.');
    }
  }
  const settings = async () => (await exists(SETTINGS)) ? env.caches.open(SETTINGS) : null;
  async function keeping() {
    const hit = await (await settings())?.match(keepKey(base));
    return !hit || (await hit.json().catch(() => ({}))).on !== false;
  }
  // saved: none until the learner asks for a save; then partial until every
  // file is present, then complete. kept: what this version's cache holds,
  // from visits and saves alike. A copy kept from visits is never "saved".
  async function state() {
    if (!await exists()) return {saved: 'none', kept: {files: 0, bytes: 0}, chosen: null};
    const cache = await open();
    const manifest = await savedManifest(base, version, cache);
    const consent = await cache.match(consentKey(base));
    const sets = consent ? (await consent.json().catch(() => ({}))).sets ?? 'all' : null;
    // A save that was cut off before every notice was here has no manifest
    // yet. The learner did ask for it, so it can be resumed.
    if (!manifest) return {saved: consent ? 'partial' : 'none', kept: {files: 0, bytes: 0}, cache, chosen: sets};
    const kept = await held(base, manifest, cache);
    if (!consent) return {saved: 'none', kept, manifest, cache, chosen: null};
    const want = chosen(manifest, sets);
    const done = (await held(base, {files: want}, cache)).files === want.length;
    return {saved: done ? 'complete' : 'partial', kept, manifest, cache, chosen: sets};
  }
  // The sets a save asks for: every file when none are named, else core
  // and the named add-ons, joined with those asked for before.
  function merge(before, names, manifest) {
    if (names === undefined) return 'all';
    const known = addons(manifest).map(([name]) => name);
    if (!Array.isArray(names) || !names.every((n) => known.includes(n)))
      throw new Refused('bad-request', 'sets must name add-ons of this version: ' + known.join(', ') + '.');
    if (before === 'all') return 'all';
    return [...new Set([...(before ?? []), ...names])];
  }
  // Another version of this runtime on this site: its folder and cache name.
  function other(v) {
    if (typeof v !== 'string' || !VERSION_FORM.test(v)) throw new Refused('bad-version', 'Unexpected version.');
    const folder = new URL('../' + v + '/', base).href;
    return {version: v, base: folder, cache: cacheName(folder)};
  }
  // Stop the runtime after a failure it did not ask for, and tell the course.
  function crash(error) {
    if (!running) return;
    const {machine, reject} = running;
    running = null;
    env.memory?.unmark();
    machine.close();
    const report = crashed(error, env.offline?.());
    reject(new Refused(report.code, report.error, report.detail));
    env.emit?.({event: 'crash', ...report});
  }
  // This version's manifest from the network, or null.
  async function liveManifest() {
    const read = await fetchFile(new URL(MANIFEST, base).href, {fetcher: env.fetcher, tries: 2, check: isManifest}).catch(() => null);
    return read ? readManifest(read.buffer, version) : null;
  }
  // Whether these bytes are this version's manifest, and not a page that came in its place.
  function isManifest(bytes) {
    try { return Boolean(readManifest(bytes, version)); } catch { return false; }
  }
  // status.json was too slow for the start. Go on asking, and stop the runtime if
  // the answer is that this version was withdrawn for a rights reason.
  async function lateStatus(current) {
    const {entry} = await readStatus(base, version, env.fetcher, QUIET_MS);
    const judged = judge(entry);
    if (running === current && !judged.start) crash(new Refused('withdrawn',
      judged.notice || 'This version was withdrawn.', judged));
  }
  // Send a request to the worker. It ends with the reason when the worker stops.
  async function ask(name, data) {
    if (!running) throw new Refused('not-started', 'Start the runtime first.');
    const current = running, limit = data?.limit > 0 && Number.isFinite(data.limit) ? data.limit : RUN_MS;
    return under(async () => {
      // Python cannot be interrupted, so the limit ends the worker. The time that the compiler
      // needs to load is not the program's, and it does not count.
      let left = limit, since, timer, over;
      const late = new Promise((done) => { over = done; });
      const clock = {
        go() { if (timer) return; since = Date.now(); timer = setTimeout(over, left, OVER); timer.unref?.(); },
        hold() { if (!timer) return; clearTimeout(timer); timer = undefined; left = Math.max(0, left - (Date.now() - since)); },
      };
      const before = current.clock;
      if (name === 'run') { current.clock = clock; if (!current.loading) clock.go(); }
      try {
        const reply = await Promise.race([current.machine.ask(name, data), current.ended, late]);
        if (reply !== OVER) return reply;
        end(current);
        return {stdout: '', ended: true, timeout: true, programError: true, ms: limit,
          error: 'The program ran for more than ' + Math.round(limit / 100) / 10 + ' seconds, so it was stopped. Start the runtime again.'};
      } catch (error) {
        // The worker broke during this request: give the reason in plain words.
        if (running !== current) await current.ended;
        // Without the compiler the worker still runs, and the next request tries again.
        if (error?.code === 'network') throw new Refused('network', 'The compiler is not here yet. The network ' +
          (error.wrong ? 'sent something else in place of' : 'did not deliver') + ' one of its files (' + error.path +
          '). Check your connection, then run the program again.', {missing: [error.path]});
        if (error?.code === 'compiler') {
          if (error.memory) env.memory?.short();
          throw new Refused('compiler', error.memory ? 'There is not enough memory for the compiler. ' +
            'Close other tabs or apps, then run the program again.' :
            'The compiler stopped (' + error.message + '). Run the program again.');
        }
        throw error;
      } finally {
        clock.hold();
        if (current.clock === clock) current.clock = before;
      }
    });
  }
  // End the worker without a crash report.
  function end(current) {
    if (running === current) running = null;
    env.memory?.unmark();
    current.machine.close();
    current.reject(Error('Stopped'));
  }
  // The worker loads the compiler, or has loaded it.
  function onCompiler(event) {
    if (event.state === 'starts') { env.memory?.mark(); if (running) { running.loading = true; running.clock?.hold(); } }
    else { env.memory?.unmark(); if (running) { running.loading = false; running.clock?.go(); } }
    env.emit?.({event: 'compiler', ...event});
  }
  // What start does. When signal says so, nothing may be left behind.
  async function begin(args, progress, signal) {
    if (running) return {version, restored: true, already: true, compiler: running.compiler};
    if (args.compiler !== undefined && !['early', 'late'].includes(args.compiler))
      throw new Refused('bad-request', "compiler must be 'early' or 'late'.");
    // Late: only a changed program loads the compiler, and it ends after the run.
    const {compiler, why} = env.memory?.choose(args.compiler) ?? {compiler: args.compiler ?? 'early'};
    const {saved, kept, manifest: own, cache} = await state();
    let judged = null, checked = null, late = false, listed = own;
    if (cache && (await cache.keys()).length) {
      const read = await readStatus(base, version, env.fetcher, STATUS_MS);
      judged = judge(read.entry);
      if (!judged.start) throw new Refused('withdrawn', judged.notice || 'This version was withdrawn.', judged);
      late = read.late === true;
      const started = Date.now();
      // A cache without its manifest is checked against the site's.
      const manifest = listed = own ?? await liveManifest();
      if (!manifest) throw new Refused('damaged', 'The kept files of this version have no offline manifest, so ' +
        'they cannot be checked. Connect to the internet, or remove them.', {damaged: [MANIFEST]});
      const bad = await damagedFiles(base, manifest, cache);
      if (bad.length) throw new Refused('damaged',
        'The saved copy is damaged: ' + bad.join(', ') + '. Save again to repair it.', {damaged: bad});
      checked = {files: START_FILES.length, ms: Date.now() - started};
    }
    let machine, early = null;
    if (signal.aborted) throw Error('Stopped');
    try {
      machine = await env.launch({onCrash: (error) => running ? crash(error) : void (early = error),
        onNetwork: (event) => env.emit?.({event: 'network', ...event}), onCompiler,
        onTrace: (event) => env.emit?.({event: 'trace', ...event}), progress, signal,
        data: {ready: args.ready, config: args.config, compiler},
        // On a first visit it comes beside the other files.
        manifest: listed ?? liveManifest()});
      if (signal.aborted) machine.close();
      if (early) { machine.close(); throw early; }
    } catch (error) {
      if (signal.aborted) throw error;
      const report = crashed(error, env.offline?.());
      env.emit?.({event: 'crash', ...report});
      throw new Refused(report.code, report.error, report.detail);
    }
    if (signal.aborted) throw Error('Stopped');
    let reject;
    const ended = new Promise((_, no) => { reject = no; });
    ended.catch(() => {});
    running = {machine, ended, reject, compiler};
    if (late) lateStatus(running);
    // Names in config.docs that the runtime could not set: each with the reason.
    const docsNotSet = machine.times?.docsNotSet;
    if (docsNotSet) delete machine.times.docsNotSet;
    return {version, restored: true, saved, kept, storage: await storage(), status: judged, checked, times: machine.times,
      compiler, ...(why ? {why} : {}), ...(docsNotSet ? {docsNotSet} : {})};
  }
  return {
    async hello() {
      const {saved, kept, manifest, cache} = await state();
      const sets = manifest ? Object.fromEntries(Object.entries(await setsHeld(base, manifest, cache))
        .map(([name, set]) => [name, set.saved])) : {};
      return {runtime: env.runtime, version, base, saved, kept, storage: await storage(), keep: await keeping(), sets,
        features: [...FEATURES]};
    },
    async status() {
      const read = await readStatus(base, version, env.fetcher);
      // memory: other runtimes say here how much the machine uses. This one does not know.
      return {...read, memory: null};
    },
    // What is kept for this version, the manifest's totals, and the other
    // versions of this runtime on this site with what each holds.
    async usage() {
      const {saved, kept, manifest: own, cache, chosen: asked} = await state();
      const manifest = own ?? await liveManifest();
      const total = manifest ? totals(manifest) : null;
      const sets = manifest ? await setsHeld(base, manifest, cache) : null;
      const others = [];
      for (const cache of await names()) {
        if (!cache.startsWith('runtime ' + new URL('../', base).href) || cache === name) continue;
        const folder = cache.slice('runtime '.length);
        const v = new URL(folder).pathname.split('/').at(-2);
        const opened = await env.caches.open(cache);
        const theirs = await savedManifest(folder, v, opened).catch(() => null);
        const row = theirs ? await held(folder, theirs, opened) : {files: (await opened.keys()).length, bytes: null};
        others.push({version: v, base: folder, ...row});
      }
      return {version, saved, kept, total, keep: await keeping(), sets, chosen: asked, others};
    },
    // Save, update to this version, or repair. Only on the learner's
    // request, and never for a version the site does not host. sets: the
    // add-ons to save with core; every file when left out. resume: true
    // carries on a save the learner asked for earlier, without a new request.
    async save({sets: names, resume = false} = {}, progress, user = false) {
      const asked = user || env.activated();
      const before = await state();
      if (!asked && !(resume && names === undefined && before.saved !== 'none')) throw new Refused('needs-user-action',
        'Saving needs the learner to ask for it: call save from a click, or use the button in the frame.');
      const status = await readStatus(base, version, env.fetcher);
      if (!status.reachable) throw new Refused('network', 'Nothing was saved: the network did not answer. ' +
        'Check your connection, then try again.', status);
      if (status.entry?.state !== 'hosted' || status.entry.withdrawn)
        throw new Refused('not-hosted', 'This version is not hosted, so it cannot be saved or repaired.', status);
      const persisted = await env.storage?.persist?.().catch(() => false) ?? false;
      const {buffer: manifestBytes} = await fetchFile(new URL(MANIFEST, base).href, {fetcher: env.fetcher});
      const manifest = readManifest(manifestBytes, version);
      const sets = asked ? merge(before.chosen, names, manifest) : before.chosen;
      const cache = await writable(name), seen = removals;
      await cache.put(consentKey(base), new Response(JSON.stringify({sets}), {headers: {'content-type': 'application/json'}}));
      const result = await save({base, manifestBytes, manifest: {...manifest, files: chosen(manifest, sets)}, cache,
        fetcher: env.fetcher, progress, gone: () => removals !== seen});
      // Another page can have removed the copy too.
      if (result.complete && (await state()).saved !== 'complete') Object.assign(result, {complete: false, code: 'removed'});
      return {...result, persisted, resumed: !asked, sets};
    },
    // Check every file of the saved sets, or, with no save, every kept file.
    async verify() {
      const {saved, manifest, cache, chosen: sets} = await state();
      if (!manifest) return {saved};
      const have = new Set((await cache.keys()).map((r) => r.url));
      const files = sets ? chosen(manifest, sets) : manifest.files.filter((f) => have.has(new URL(f.path, base).href));
      return {saved, ...await verify(base, {files}, cache)};
    },
    // Remove this version's files, or another version's ({version}), on the
    // learner's request. The keep setting stays as it is.
    async remove({version: v} = {}) {
      if (!env.activated()) throw new Refused('needs-user-action', 'Removing saved files needs the learner to ask for it.');
      const target = v === undefined || v === version ? name : other(v).cache;
      if (target === name) removals++;
      return {removed: await exists(target) && await env.caches.delete(target)};
    },
    // Turn keeping as you go on or off for every version of this runtime,
    // on the learner's request: the setting is the learner's answer.
    async keep({on} = {}) {
      if (typeof on !== 'boolean') throw new Refused('bad-request', 'keep needs on: true or false.');
      if (!env.activated()) throw new Refused('needs-user-action',
        'Changing the keep setting needs the learner to ask for it: call keep from a click.');
      const cache = await writable(SETTINGS);
      await cache.put(keepKey(base), new Response(JSON.stringify({on}), {headers: {'content-type': 'application/json'}}));
      return {keep: on};
    },
    // Start the runtime in this frame. Files this version's cache holds,
    // kept or saved, start only if the site, when it can be read, has not
    // withdrawn this version for a rights reason, and only if the start
    // files it holds match the manifest. Any file in the cache counts,
    // with or without a manifest beside it.
    start(args, progress) {
      if (starting) return starting;
      const over = new AbortController();
      const stopped = new Promise((_, no) => over.signal.addEventListener('abort', () => no(Error('Stopped'))));
      const mine = under(() => Promise.race([begin(args ?? {}, progress, over.signal), stopped]))
        .finally(() => { if (starting === mine) starting = giveUp = null; });
      giveUp = () => over.abort();
      return starting = mine;
    },
    // The worker's own requests, as INTERFACE.md says.
    ...Object.fromEntries(MACHINE.map((name) => [name, (args) => {
      if (name === 'run' && typeof args?.source !== 'string') throw new Refused('bad-request', 'run needs source, the text of a program.');
      return ask(name, args);
    }])),
    // End the runtime, and the program that runs. Python cannot be interrupted, so a new start is needed.
    async stop() {
      if (!running && !starting) return {stopped: false};
      if (!running) {
        // It is still starting. A new start does not wait for this one.
        const end = giveUp;
        starting = giveUp = null;
        end();
        return {stopped: true};
      }
      end(running);
      return {stopped: true};
    },
    async estimate() {
      const {usage, quota} = await env.storage.estimate();
      return {usage, quota, persisted: await env.storage.persisted?.().catch(() => null) ?? null};
    },
  };
}

// Serve the commands on a MessagePort: {id, cmd, args} in, {id, ok, result}
// or {id, ok: false, code, error} out, and {id, progress: [done, total]}.
// Events have no id: {event: 'crash', code, error, detail}.
export function serve(port, handlers) {
  port.onmessage = async ({data}) => {
    const {id, cmd, args} = data || {};
    if (!Object.hasOwn(handlers, cmd)) return port.postMessage({id, ok: false, code: 'unknown', error: 'Unknown command'});
    try {
      const result = await handlers[cmd](args || {}, (done, total) => port.postMessage({id, progress: [done, total]}));
      port.postMessage({id, ok: true, result});
    } catch (error) {
      // The code of a browser's own error is a number, or none.
      port.postMessage({id, ok: false, code: typeof error?.code === 'string' ? error.code : 'failed', error: String(error?.message || error),
        detail: error?.detail ?? null});
    }
  };
}

// Register the worker, but let a start go on without it: a worker file that
// fails or never arrives must not stop the runtime. The next visit keeps.
export async function workerReady(container, {sleep = wait, ms = 10000, tries = 3} = {}) {
  if (!container) return false;                        // some private windows have none
  const register = async () => {
    for (let n = 1; ; n++) {
      try {
        await container.register('sw.js', {scope: './'});
        await container.ready;
        return true;
      } catch {
        if (n >= tries) return false;
        await sleep(500 * n);
      }
    }
  };
  let timer;
  const late = new Promise((resolve) => { timer = setTimeout(resolve, ms, false); });
  return Promise.race([register(), late]).finally(() => clearTimeout(timer));
}

// Start the machine in a worker of its own. First fetch its modules with time limits and
// retries: a browser gives an import neither. The worker then takes the bytes from the
// service worker's cache or the browser's. loadMs is for that step alone.
// Each file is checked against the manifest (or a promise of it), so that a wrong one that the
// browser holds is not used again and again. Without a manifest, only a web page is noticed.
export async function launch(base, {onCrash, onNetwork, onCompiler, onTrace, data: start = {}, progress, signal, manifest}, {fetcher = fetch, loadMs = 30000, manifestMs = MANIFEST_MS,
  create = (url) => new Worker(url, {type: 'module'}), ...options} = {}) {
  const late = network(onNetwork), listed = Promise.resolve(manifest).catch(() => null);
  // The size and SHA-256 of every file by name, or null when the manifest does not come in time.
  const listing = async () => {
    let timer;
    const m = await Promise.race([listed, new Promise((done) => { timer = setTimeout(done, manifestMs, null); })]);
    clearTimeout(timer);
    return globalThis.crypto?.subtle && m ? Object.fromEntries(m.files.map(({path, size, sha256}) => [path, {size, sha256}])) : null;
  };
  const check = (name) => async (buffer) => {
    const entry = (await listing())?.[name];
    return entry ? matches(entry, buffer) : isScript(buffer);
  };
  try {
    await Promise.all(START_MODULES.map((name) => download(new URL(name, base).href,
      {fetcher, onState: late(name), check: check(name), stop: signal, ...options})));
  } catch (error) {
    throw Object.assign(Error(String(error?.message || error)), {code: 'network', path: String(error?.url).slice(base.length), wrong: error?.wrong});
  }
  if (signal?.aborted) throw Error('Stopped');
  const worker = create(new URL('worker.mjs', base).href), waiting = new Map();
  let id = 0, ready, isReady = false, timer, dead = null;
  const loaded = new Promise((yes, no) => {
    ready = yes;
    timer = setTimeout(no, loadMs, Object.assign(Error('worker.mjs did not load'), {code: 'network', path: 'worker.mjs'}));
    worker.onerror = (event) => {
      event.preventDefault?.();
      // Before it is ready, one of its files did not come. After that, the machine broke.
      if (!isReady) return no(Object.assign(Error(event.message || 'worker.mjs did not load'), {code: 'network', path: 'worker.mjs'}));
      fail(Error(event.message || 'The machine stopped'));
    };
  });
  function fail(error) {
    if (dead) return;
    dead = error;
    worker.terminate();
    for (const {no} of waiting.values()) no(error);
    waiting.clear();
    onCrash(error);
  }
  worker.onmessage = ({data}) => {
    if (data.event === 'ready') {
      isReady = true;
      return ready();
    }
    if (data.event === 'network') return onNetwork({state: data.state, path: data.path});
    if (data.event === 'compiler') {
      const {event, ...rest} = data;
      onCompiler?.(rest);
      // The worker waits until the mark is set.
      if (data.state === 'starts') worker.postMessage({name: 'marked'});
      return;
    }
    if (data.event === 'trace') { const {event, ...rest} = data; return onTrace?.(rest); }
    const mine = waiting.get(data.id);
    if (!mine) return;
    if (data.part !== undefined) return mine.progress?.(Math.round(data.part * 100), 100);
    waiting.delete(data.id);
    if (data.error === undefined) return mine.yes(data.reply);
    const error = Object.assign(Error(data.error), {code: data.code, path: data.path, wrong: data.wrong, memory: data.memory});
    mine.no(error);
    if (data.code === 'crash' || data.code === 'memory') fail(error);
  };
  const machine = {
    ask: (name, data, progress) => dead ? Promise.reject(dead) : new Promise((yes, no) => {
      waiting.set(++id, {yes, no, progress});
      worker.postMessage({id, name, data});
    }),
    close() { dead ??= Error('Stopped'); worker.terminate(); },
  };
  // Stopped while it starts: the page has its answer already.
  signal?.addEventListener('abort', () => { clearTimeout(timer); machine.close(); }, {once: true});
  try {
    await loaded;
    clearTimeout(timer);
    const rows = await listing();
    machine.times = await machine.ask('start', {...start, files: rows}, progress);
    return machine;
  } catch (error) {
    clearTimeout(timer);
    machine.close();
    throw error;
  }
}

// Wait until the worker controls this page, so that the start's own
// requests go through it and are kept. On a first visit the worker takes
// control when it activates. Give up after a few seconds: the start then
// works from the network, and the next visit keeps.
export function controlled(container, ms = 4000) {
  if (container.controller) return Promise.resolve(true);
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(false), ms);
    container.addEventListener('controllerchange', () => { clearTimeout(timer); resolve(true); }, {once: true});
  });
}

// Whether a message may open a port: only from the page that embeds this one, or from this
// page when it is not framed, and only from the same origin.
export const mayConnect = (event, origin, parent) => event.origin === origin && event.source === parent &&
  event.data?.type === 'connect' && Boolean(event.ports?.[0]);

// Whether the compiler, which needs most of the memory, may start by itself. It may not when
// the browser says that the device has 4 GB or less, or when the page was closed while the
// compiler started: that is how a browser ends a page that needs too much. Then the mark is
// still there at the next visit. The answer is kept until a page asks for 'early'.
export function memoryMarks({store, name, deviceMemory, visible = () => true}) {
  const get = (key) => { try { return store?.getItem(name + ' ' + key) ?? null; } catch { return null; } };
  const set = (key, value) => { try { if (value === null) store?.removeItem(name + ' ' + key); else store?.setItem(name + ' ' + key, value); } catch { /* nothing is kept */ } };
  const closed = get('compiler starts') !== null;
  set('compiler starts', null);
  if (closed) set('memory is short', '1');
  let starting = false;
  const show = () => set('compiler starts', starting && visible() ? '1' : null);
  return {
    choose(asked) {
      if (asked === 'early') { set('memory is short', null); return {compiler: 'early'}; }
      if (asked === 'late') return {compiler: 'late'};
      if (deviceMemory <= 4) return {compiler: 'late', why: 'small-device'};
      if (get('memory is short') !== null) return {compiler: 'late', why: closed ? 'closed' : 'closed-before'};
      return {compiler: 'early'};
    },
    mark() { starting = true; show(); },
    unmark() { starting = false; show(); },
    // Leaving the page, or putting it in the background, is no lack of memory.
    leave() { set('compiler starts', null); },
    show,
    // The compiler found no room.
    short() { set('memory is short', '1'); },
  };
}

const OVER = Symbol('the time is over');

function page() {
  const base = new URL('./', import.meta.url).href;
  const version = new URL(base).pathname.split('/').at(-2);
  const runtimeName = new URL(base).pathname.split('/').at(-3);
  // Neither has to be there. The runtime then starts, and nothing is kept.
  const {serviceWorker} = navigator;
  let caches;
  try { caches = globalThis.caches; } catch { /* refused by the browser's settings */ }
  const ready = workerReady(serviceWorker);
  const ports = new Set();
  const calm = () => serviceWorker?.controller?.postMessage({type: 'runtime-calm'});
  addEventListener('pagehide', calm);
  let store;
  try { store = globalThis.localStorage; } catch { /* refused by the browser's settings */ }
  const memory = memoryMarks({store, name: runtimeName, deviceMemory: navigator.deviceMemory,
    visible: () => document.visibilityState === 'visible'});
  addEventListener('pagehide', memory.leave);
  document.addEventListener('visibilitychange', memory.show);
  const handlers = commands({
    base, version, runtime: runtimeName, caches, storage: navigator.storage, fetcher: (...a) => fetch(...a),
    activated: () => navigator.userActivation ? navigator.userActivation.isActive : false,
    emit: (event) => { for (const port of ports) port.postMessage(event); },
    offline: isOffline,
    calm,
    memory,
    launch: async (events) => {
      if (await ready) await controlled(serviceWorker);
      return launch(base, events);
    },
  });
  // The button saves what a page here uses. The add-on set is for other pages.
  const button = document.getElementById('save');
  const state = document.getElementById('state');
  const show = (text) => { state.textContent = text; };
  handlers.hello().then(({saved, storage}) => show(!storage ? 'This browser does not let this page save files. The runtime works, with a connection.' :
    saved === 'complete' ? 'Saved for offline use.' :
    saved === 'partial' ? 'The saved copy is incomplete. Save again to finish it.' : 'Not saved for offline use.'));
  button.addEventListener('click', async () => {
    button.disabled = true;
    try {
      await ready;
      const result = await handlers.save({sets: []}, (done, total) => show(`Saving: ${done} of ${total} files.`), true);
      show(result.complete ? 'Saved for offline use, and every file checked.' :
        result.code === 'quota' ? 'Saving stopped: not enough storage on this device.' :
        result.code === 'removed' ? 'Saving stopped: the saved files were removed.' :
        `Saving stopped: ${result.errorCount} files failed. Save again to repair the copy.`);
    } catch (error) {
      show(String(error?.message || error));
    } finally {
      button.disabled = false;
    }
  });
  addEventListener('message', (event) => {
    if (!mayConnect(event, location.origin, parent)) return;
    ports.add(event.ports[0]);
    serve(event.ports[0], handlers);
    event.ports[0].postMessage({id: 0, ok: true, result: {connected: true, version}});
  });
  if (parent !== window) parent.postMessage({type: 'runtime-frame-ready', version}, location.origin);
}

if (globalThis.document) page();

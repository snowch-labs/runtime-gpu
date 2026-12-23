// SPDX-License-Identifier: MIT
// Serves a version folder on 127.0.0.1, gzipped where the browser accepts it, as Pages may do,
// and talks to its frame as a course does. check.mjs and programs.mjs use it.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import {gzipSync} from 'node:zlib';
import playwright from 'playwright';
import {site} from '../../runtime/tools/site.mjs';

const TYPES = {'.html': 'text/html; charset=utf-8', '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm'};

function serve(root) {
  const state = {online: true, log: [], status: 'hosted', bad: {}, held: []}, packed = new Map();
  const server = http.createServer((req, res) => {
    if (!state.online) return req.socket.destroy();
    const name = decodeURIComponent(new URL(req.url, 'http://local').pathname), file = path.basename(name);
    // The names in this version's folder. Chrome also asks for /favicon.ico, which is not ours.
    const inside = `/${site.folder}${site.version}/`;
    if (name !== '/favicon.ico') state.log.push(name.startsWith(inside) ? name.slice(inside.length) : name);
    let body;
    if (name === `/${site.folder}status.json`) {
      const entry = state.status === 'withdrawn' ? {state: 'suspended', withdrawn: true, notice: 'Withdrawn in a test.'} : {state: 'hosted'};
      body = Buffer.from(JSON.stringify({runtime: site.runtime, versions: {[site.version]: entry}}));
    } else {
      const bad = state.bad[file]?.shift();
      if (bad === 'silent') return state.held.push(res);
      // As a Wi-Fi network's sign-in page: status 200, but not the file. Or the first half of it.
      if (bad === 'page') return res.writeHead(200, {'Content-Type': 'text/html', 'Cache-Control': 'max-age=600'}).end('<!doctype html><title>Sign in</title>');
      if (bad === 'half') { const all = fs.readFileSync(path.join(root, name)); return res.writeHead(200, {'Content-Type': TYPES[path.extname(name)] ?? 'application/octet-stream', 'Cache-Control': 'max-age=600'}).end(all.subarray(0, all.length >> 1)); }
      if (bad) return res.writeHead(bad).end();
      const at = path.join(root, name);
      if (!at.startsWith(root + path.sep) || !fs.existsSync(at) || !fs.statSync(at).isFile()) return res.writeHead(404).end();
      body = fs.readFileSync(at);
    }
    const headers = {'Content-Type': TYPES[path.extname(name)] ?? 'application/octet-stream', 'Cache-Control': 'max-age=600'};
    if (/\bgzip\b/.test(req.headers['accept-encoding'] ?? '')) {
      // Each file is packed once, so that the times below are not those of gzip.
      if (!packed.has(name) || name.endsWith('status.json')) packed.set(name, gzipSync(body));
      body = packed.get(name); headers['Content-Encoding'] = 'gzip';
    }
    res.writeHead(200, {...headers, 'Content-Length': body.length}).end(body);
  });
  return new Promise(done => server.listen(0, '127.0.0.1', () => done({server, state, port: server.address().port})));
}

// In the frame's page: connect once, then ask() sends a command and gives its answer.
function connect() {
  const channel = new MessageChannel(), replies = new Map();
  let id = 0;
  window.events = []; window.steps = [];
  channel.port1.onmessage = ({data}) => {
    if (data.event) return events.push(data);
    if (data.progress) return steps.push(data.progress);
    replies.get(data.id)?.(data);
  };
  window.ask = (cmd, args) => new Promise(done => { replies.set(++id, done); channel.port1.postMessage({id, cmd, args}); });
  return new Promise(done => {
    replies.set(0, done);
    window.postMessage({type: 'connect'}, location.origin, [channel.port2]);
  });
}

export async function open(folder) {
  const root = path.resolve(folder);
  const manifest = JSON.parse(fs.readFileSync(path.join(root, site.folder, site.version, 'offline-manifest.json')));
  const {server, state, port} = await serve(root);
  const base = `http://127.0.0.1:${port}/${site.folder}${site.version}/`;
  const browser = await playwright.chromium.launch({executablePath: process.env.CHROMIUM, args: ['--no-sandbox']});
  const at = {
    base, state, manifest, browser, context: null, page: null,
    async fresh() { await at.context?.close(); at.context = await browser.newContext(); },
    async visit() {
      await at.page?.close().catch(() => {});
      at.page = await at.context.newPage();
      at.page.on('pageerror', error => { throw error; });
      await at.page.goto(base + 'frame.html');
      await at.page.evaluate(connect);
    },
    raw: (cmd, args) => at.page.evaluate(([cmd, args]) => ask(cmd, args), [cmd, args]),
    async ask(cmd, args) {
      const reply = await at.raw(cmd, args);
      assert.equal(reply.ok, true, cmd + ': ' + JSON.stringify(reply));
      return reply.result;
    },
    events: () => at.page.evaluate(() => events.splice(0)),
    async close() {
      await browser.close();
      for (const res of state.held) res.destroy();
      server.closeAllConnections(); server.close();
    },
  };
  await at.fresh();
  return at;
}

// Runs named steps one after the other. ONLY=text runs the steps whose name has the text.
export async function run(at, steps) {
  let failed = 0;
  try {
    for (const [name, step] of Object.entries(steps)) {
      if (process.env.ONLY && !name.includes(process.env.ONLY)) continue;
      const began = Date.now();
      try { await step(); console.log(`ok   ${name} (${((Date.now() - began) / 1000).toFixed(1)} s)`); }
      catch (error) { failed++; console.log(`FAIL ${name}\n${error.stack}`); Object.assign(at.state, {online: true, status: 'hosted', bad: {}}); }
    }
  } finally { await at.close(); }
  console.log(failed ? `${failed} failed` : 'All of it works.');
  process.exitCode = failed ? 1 : 0;
}

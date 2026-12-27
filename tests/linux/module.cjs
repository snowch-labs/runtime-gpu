// SPDX-License-Identifier: MIT
// libsimulated-gpu.so behind the interface of cuda-sim.js, so that tests/driver.test.mjs and
// tests/patches.test.mjs check it too. tests/linux/run.sh copies this file to cuda-sim.js.
// Each module is one process (server.c). A call goes to it as a line, and waits for the answer.
const fs = require('fs'), os = require('os'), path = require('path');
const {spawn, execFileSync} = require('child_process');
const START = 0xA0000000, SIZE = 1 << 28;           // server.c: ARENA
const heap = new Uint8Array(START + SIZE);          // only the used pages take memory
const POINTERS = new Set(['gpgpusim_printf_take', 'gpgpusim_counts_take', 'gpgpusim_timing_take']);
const running = new Set();
process.on('exit', () => { for (const stop of running) stop(); });

module.exports = async options => {
  for (const stop of running) stop();               // a test uses one module at a time, or reads an old one's memory
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'linux-sim-'));
  const at = name => path.join(dir, name);
  fs.copyFileSync(path.join(__dirname, 'gpgpusim.config'), at('gpgpusim.config'));
  const arena = fs.openSync(at('arena'), 'w+'); fs.ftruncateSync(arena, SIZE);
  execFileSync('mkfifo', [at('to'), at('from')]);
  const said = fs.openSync(at('said'), 'w+'), env = {...process.env}, m = {ENV: env, HEAPU8: heap};
  for (const f of options.preRun ?? []) f(m);
  const child = spawn(path.join(__dirname, 'server'), [at('arena'), String(SIZE), at('to'), at('from')], {cwd: dir, env, stdio: ['ignore', said, said]});
  const to = fs.openSync(at('to'), 'w'), from = fs.openSync(at('from'), 'r');
  let top = 16, live = 0, heard = 0, rest = '';
  const stop = () => { running.delete(stop); child.kill('SIGKILL'); for (const f of [arena, to, from, said]) fs.closeSync(f); fs.rmSync(dir, {recursive: true}); };
  running.add(stop); child.unref();

  const print = () => {
    const more = Buffer.alloc(fs.fstatSync(said).size - heard);
    if (!more.length) return;
    fs.readSync(said, more, 0, more.length, heard); heard += more.length;
    for (const line of more.toString().replace(/\n$/, '').split('\n')) options.print(line);
  };
  const read = () => {
    const chunk = Buffer.alloc(1 << 16);
    while (!rest.includes('\n')) {
      const n = fs.readSync(from, chunk);
      if (!n) { print(); throw Error('the simulator stopped'); }
      rest += chunk.toString('latin1', 0, n);
    }
    const end = rest.indexOf('\n'), line = rest.slice(0, end); rest = rest.slice(end + 1);
    return line;
  };
  const give = () => fs.writeSync(arena, heap, START, top, 0), take = () => fs.readSync(arena, heap, START, top, 0);
  const functions = [];
  const ask = (kind, name, args) => {
    give();
    fs.writeSync(to, [kind, name, ...args.map(a => BigInt.asUintN(64, BigInt(a)))].join(' ') + '\n');
    for (;;) {
      const [what, ...words] = read().split(' ');
      take();
      if (what !== 'B') { print(); return words[0]; }
      const back = functions[words[0]];
      const answer = back.f(...words.slice(1, 1 + back.f.length).map(Number)) ?? 0;
      give(); fs.writeSync(to, `V ${answer}\n`);
    }
  };
  const memory = (p, n) => p >= START && p < START + SIZE ? Buffer.from(heap.slice(p, p + n)) : Buffer.from(ask('M', 'x', [p, n]), 'hex');
  Object.assign(m, {
    FS: {chdir() {}},
    _malloc(n) { const p = START + top; top += Math.ceil(n / 16 + 1) * 16; live++; if (top > SIZE) throw Error('arena full'); return p; },
    _free() { live--; },
    UTF8ToString(p) {
      if (!p) return '';
      if (p >= START && p < START + SIZE) return Buffer.from(heap.subarray(p, heap.indexOf(0, p))).toString();
      return memory(p, Number(ask('L', 'x', [p]))).toString();
    },
    addFunction(f) { functions.push({f}); return Number(ask('F', 'x', [functions.length - 1])); },
    // What a test reads from memory that the library gave it.
    memory,
  });
  heap.fill(0, START, START + (1 << 20));
  return new Proxy(m, {get(target, name) {
    if (name in target || typeof name !== 'string' || !/^_gp/.test(name)) return target[name];
    return target[name] = (...args) => { const r = ask('C', name.slice(1), args); return POINTERS.has(name.slice(1)) ? Number(r) : Number(BigInt.asIntN(32, BigInt(r))); };
  }});
};

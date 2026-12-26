// The trial page's bridge: Linux (runtime-linux v0.2.0-rc.3) runs the C++
// program; its requests come on the guest's serial line ttyS2, and the
// simulated GPU of runtime-gpu v0.1.0-rc.2 answers them.
import {launch} from '/runtime-linux/v0.2.0-rc.3/runtime.mjs';

const LIMIT_MS = 10000;   // how long one kernel may run
export const log = [];
let gpuAsk, gpuStarted, vm, guest, bridgeSource;

function frame(src) {
  return new Promise((ok, no) => {
    let n = 1; const wait = {};
    const f = document.createElement('iframe'); f.src = src; f.hidden = true;
    addEventListener('message', e => {
      if (e.source !== f.contentWindow || e.data?.type !== 'runtime-frame-ready') return;
      const c = new MessageChannel();
      c.port1.onmessage = ({data}) => {
        const w = wait[data.id]; if (!w || !('ok' in data)) return;
        delete wait[data.id]; data.ok ? w[0](data.result) : w[1](Object.assign(Error(data.error), {code: data.code}));
      };
      f.contentWindow.postMessage({type: 'connect'}, location.origin, [c.port2]);
      ok((cmd, args) => new Promise((a, z) => { wait[n] = [a, z]; c.port1.postMessage({id: n++, cmd, args}); }));
    });
    document.body.append(f); setTimeout(() => no(Error('no frame')), 30000);
  });
}

export async function startGpu(ready) {
  if (!gpuAsk) gpuAsk = await frame('/runtime-gpu/v0.1.0-rc.2/frame.html');
  bridgeSource ??= await (await fetch(new URL('bridge.py', import.meta.url))).text();
  const t = performance.now();
  await gpuAsk('start', {compiler: 'late', ...(ready ? {ready} : {})});
  gpuStarted = true;
  return performance.now() - t;
}

export async function startLinux() {
  const t = performance.now();
  ({vm, guest} = await launch(new AbortController().signal, e => console.error('linux', e)));
  let line = [];
  vm.add_listener('serial2-output-byte', byte => {
    if (byte !== 10) return line.push(byte);
    const text = new TextDecoder().decode(Uint8Array.from(line)); line = [];
    answer(text).then(reply => vm.serial_send_bytes(2, new TextEncoder().encode(reply + '\n')));
  });
  return performance.now() - t;
}

// One request from the C program, one Python run in runtime-gpu.
async function answer(text) {
  const t = performance.now(), op = text.split(' ')[1];
  const source = "import sys, types\nif 'gpubridge' not in sys.modules:\n" +
    "    m = types.ModuleType('gpubridge'); exec(SRC, m.__dict__); sys.modules['gpubridge'] = m\n" +
    'print(sys.modules["gpubridge"].handle(REQ))\n';
  const run = 'SRC = ' + JSON.stringify(bridgeSource) + '\nREQ = ' + JSON.stringify(text) + '\n' + source;
  let reply;
  try {
    if (!gpuStarted) await startGpu();
    const r = await gpuAsk('run', {source: run, filename: 'bridge.py', limit: LIMIT_MS});
    if (r.timeout || r.ended) {
      gpuStarted = false;
      reply = 'A 4 ' + btoa('The kernel did not end within ' + LIMIT_MS / 1000 + ' seconds, so it was stopped. ' +
        'Look for a loop whose end never comes, or a __syncthreads() that not every thread of the block reaches.');
      startGpu().catch(() => {});
    } else if (r.programError) {
      reply = 'A 999 ' + btoa('The bridge failed: ' + (r.error || '').slice(-600));
    } else reply = r.stdout.trim().split('\n').pop();
  } catch (e) {
    gpuStarted = false;
    reply = 'A 999 ' + btoa('The simulated GPU stopped: ' + e.message);
  }
  log.push({op, ms: Math.round(performance.now() - t), bytes: text.length});
  return reply;
}

export const run = (script) => guest.run(script);
export const putFile = (name, bytes) => vm.create_file(name, bytes);
export const readFile = (name) => vm.read_file(name);

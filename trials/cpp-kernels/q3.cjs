// node q3.cjs publish        : builds add.cu in Linux once, keeps add.x86 (the lesson's ready-made program)
// node q3.cjs measure        : phone-sized Chromium. A: the ready-made program. B: then a changed program, built with Clang.
// Memory: PSS of the tab's renderer and of all Chrome processes, sampled every 100 ms. No limit is enforced.
const {chromium, devices} = require('playwright'), fs = require('fs'), os = require('os'), path = require('path'), zlib = require('zlib');
const {serve} = require('./serve.cjs');
const here = f => fs.readFileSync(__dirname + '/' + f, 'utf8');
const put = (name, text) => `cat > ${name} <<'EOF_FILE'\n${text}\nEOF_FILE\n`;
const setup = 'mkdir -p /opt/gpu && cd /opt/gpu\n' + ['gpu.h', 'gpu-host.c', 'gpucc'].map(f => put(f, here(f))).join('') + 'chmod +x gpucc\n';
function pss(dir) {
  const parent = {}, cmd = {};
  for (const pid of fs.readdirSync('/proc').filter(x => /^\d+$/.test(x))) {
    try { parent[pid] = fs.readFileSync(`/proc/${pid}/stat`, 'utf8').replace(/^.*\) /, '').split(' ')[1];
      cmd[pid] = fs.readFileSync(`/proc/${pid}/cmdline`, 'utf8'); } catch {}
  }
  const ours = new Set(Object.keys(cmd).filter(p => cmd[p].includes(dir)));
  for (let grew = true; grew;) { grew = false; for (const p in parent) if (!ours.has(p) && ours.has(parent[p])) { ours.add(p); grew = true; } }
  let tab = 0, all = 0;
  for (const pid of ours) {
    try { const kb = Number(/Pss:\s+(\d+)/.exec(fs.readFileSync(`/proc/${pid}/smaps_rollup`, 'utf8'))[1]);
      all += kb; if (cmd[pid].includes('--type=renderer')) tab = Math.max(tab, kb); } catch {}
  }
  return {tab: tab / 1024, all: all / 1024};
}
(async () => {
  const mode = process.argv[2], s = await serve('/home/user/www'), served = new Map();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'q3-'));
  const ctx = await chromium.launchPersistentContext(dir, {...devices['Pixel 7']});
  let peak = {tab: 0, all: 0}; const sampler = setInterval(() => { const m = pss(dir); peak.tab = Math.max(peak.tab, m.tab); peak.all = Math.max(peak.all, m.all); }, 100);
  const gzDone = new Map();
  const gz = () => { let raw = 0, z = 0; for (const u of served.keys()) { const f = path.join('/home/user/www', u);
    if (!fs.existsSync(f) || fs.statSync(f).isDirectory()) continue;
    if (!gzDone.has(f)) { const d = fs.readFileSync(f); gzDone.set(f, [d.length, /\.(gz|zip|whl|png|jpg)$/.test(f) ? d.length : zlib.gzipSync(d, {level: 6}).length]); }
    raw += gzDone.get(f)[0]; z += gzDone.get(f)[1]; } return `files so far ${(raw / 1e6).toFixed(1)} MB, gzip ${(z / 1e6).toFixed(1)} MB`; };
  const mark = (label, t0, b0) => { const m = pss(dir); console.log('   ' + gz());
    console.log(`${label}: ${((Date.now() - t0) / 1000).toFixed(1)} s, ${((s.stat.bytes - b0) / 1e6).toFixed(1)} MB served; now tab ${m.tab.toFixed(0)} MB, Chrome ${m.all.toFixed(0)} MB; peak so far tab ${peak.tab.toFixed(0)} MB, Chrome ${peak.all.toFixed(0)} MB`); };
  try {
    const p = ctx.pages()[0] || await ctx.newPage();
    p.on('request', r => { const u = new URL(r.url()).pathname; served.set(u, (served.get(u) || 0) + 1); });
    await p.goto(s.url + 'trial/page/' + (mode === 'phone' ? 'phone' : 'index') + '.html'); await p.waitForFunction(() => window.trialReady);
    let t = Date.now(), b = s.stat.bytes;
    if (mode !== 'phone') { await p.evaluate(() => trial.startLinux()); mark('Linux ready', t, b); }
    if (!['inlinux', 'tcc', 'case'].includes(mode)) { t = Date.now(); b = s.stat.bytes; await p.evaluate(() => trial.startGpu()); mark('GPU ready', t, b); }
    if (mode === 'case') {
      const prog = `#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
long n; int *a;
void *work(void *x) { for (int i = 0; i < 1000000; i++) n++; return x; }
int main(void) {
  a = malloc(1000 * sizeof *a);
  for (int i = 0; i < 1000; i++) a[i] = i;
  pthread_t t[2];
  for (int i = 0; i < 2; i++) pthread_create(&t[i], 0, work, 0);
  for (int i = 0; i < 2; i++) pthread_join(t[i], 0);
  printf("%ld %d\\n", n, a[999]);
  free(a);
  return 0;
}`;
      const cases = {
        gcc: 'gcc -O2 -pthread p.c -o p && ./p',
        gdb: 'gcc -g -O0 -pthread p.c -o p && gdb -q -batch -ex "break work" -ex run -ex bt -ex continue ./p 2>&1 | tail -3',
        asan: 'gcc -g -fsanitize=address -pthread p.c -o p && ./p',
        tsan: 'gcc -g -fsanitize=thread -pthread p.c -o p && ./p 2>&1 | grep -m1 -E "WARNING|^[0-9]"',
        simd: 'gcc -O3 -mavx2 -pthread p.c -o p && ./p',
      };
      const c = process.argv[3];
      for (const label of [c, c + ' again']) {
        t = Date.now(); b = s.stat.bytes;
        const r = await p.evaluate(s => trial.run(s), 'mkdir -p /tmp/c && cd /tmp/c\n' + put('p.c', prog) + cases[c]);
        mark(label + ' (' + (r.out + r.err).trim().replace(/\n/g, ' / ').slice(0, 160) + ')', t, b);
      }
    } else if (mode === 'tcc') {
      let r = await p.evaluate(() => trial.run('ls /tmp/tiny | head -5; /tmp/tiny/tcc -v 2>&1 | head -1'));
      console.log('tcc:', r.out.trim().replace(/\n/g, ' / '), r.err.trim());
      await p.evaluate(s => trial.run(s), setup);
      const dev = 'mkdir -p /tmp/w && cd /tmp/w\n' + put('add.cu', here('add.cu')) + 'clang -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_70 -O2 -S -I/opt/gpu add.cu -o add.ptx 2>/dev/null && echo ptx';
      for (const label of ['F. Clang, GPU part only', 'F. again']) {
        t = Date.now(); b = s.stat.bytes; r = await p.evaluate(s => trial.run(s), dev); mark(label + ' (' + r.out.trim() + ')', t, b);
      }
      const host = 'cd /tmp/w\n' + put('h.c', '#include <stdio.h>\nint gpu_launch(const char*, int, int, ...);\nint main(void){ float a[1000]; for (int i = 0; i < 1000; i++) a[i] = i; printf("%g\\n", a[999]); return 0; }') +
        's=$(date +%s%N); /tmp/tiny/tcc -B/tmp/tiny -nostdlib -nostdinc -I/tmp/tiny/include -I/usr/include/x86_64-linux-gnu -I/usr/include /usr/lib/x86_64-linux-gnu/crt1.o /usr/lib/x86_64-linux-gnu/crti.o h.c -lc /tmp/tiny/libtcc1.a /usr/lib/x86_64-linux-gnu/crtn.o -o h && ./h; e=$(date +%s%N); echo "tcc build+run $(( (e-s)/1000000 )) ms"; s=$(date +%s%N); gcc h.c -o h2 && ./h2; e=$(date +%s%N); echo "gcc build+run $(( (e-s)/1000000 )) ms"';
      t = Date.now(); b = s.stat.bytes; r = await p.evaluate(s => trial.run(s), host); mark('G. a C host file (' + (r.out + r.err).trim().replace(/\n/g, ' / ') + ')', t, b);
    } else if (mode === 'inlinux') {
      // The simulator inside Linux: the program carries GPGPU-Sim and our driver (in-linux/). No runtime-gpu.
      t = Date.now(); b = s.stat.bytes;
      for (const f of ['add', 'four', 'gpgpusim.config']) await p.evaluate(f => trial.putUrl(f, '/trial/in-linux/' + f), f);
      await p.evaluate(() => trial.run('mkdir -p /opt/gpu && cp /mnt/host/gpgpusim.config /opt/gpu/ && chmod +x /mnt/host/add /mnt/host/four'));
      mark('files in place (5.8 MB a program)', t, b);
      for (const [n, label] of [['add', 'D. add, simulator in Linux'], ['add', 'D. again'], ['four', 'D. four kernels']]) {
        t = Date.now(); b = s.stat.bytes;
        const r = await p.evaluate(n => trial.run('cd /mnt/host && s=$(date +%s%N); ./' + n + '; e=$(date +%s%N); echo "in Linux: $(( (e-s)/1000000 )) ms" >&2; grep -E "VmHWM" /proc/self/status > /dev/null'), n);
        mark(label + ' (' + r.out.trim().replace(/\n/g, ' / ') + ' | ' + r.err.trim().replace(/\n/g, ' / ') + ')', t, b);
      }
      const r = await p.evaluate(() => trial.run('cd /mnt/host && /usr/bin/time -v ./four 2>&1 | grep -E "Maximum resident|Elapsed" || (./four & sleep 0.5; grep VmHWM /proc/$!/status; wait)'));
      await p.evaluate(s => trial.run(s), setup);
      for (const label of ['E. Clang builds a changed program, Linux only', 'E. again']) {
        t = Date.now(); b = s.stat.bytes;
        const e = await p.evaluate(s => trial.run(s), 'mkdir -p /tmp/w && cd /tmp/w\n' + put('add.cu', here('add.cu').replace('a[i] + b[i]', 'a[i] * b[i]')) + '/opt/gpu/gpucc add.cu -o add && echo built');
        mark(label + ' (' + (e.out.trim() || e.err.slice(0, 200)) + ')', t, b);
      }
    } else if (mode === 'phone') {
      for (const [name, label] of [['add', 'C. ready-made add, no Linux'], ['add', 'C. again'], ['four', 'C. ready-made four kernels']]) {
        t = Date.now(); b = s.stat.bytes;
        const r = await p.evaluate(n => trial.runReady(n), name);
        mark(label + ' (' + r.out.trim().replace(/\n/g, ' / ') + (r.err ? ' ERR ' + r.err : '') + ')', t, b);
      }
      await new Promise(r => setTimeout(r, 3000)); mark('after 3 s quiet', Date.now(), s.stat.bytes);
    } else if (mode === 'publish') {
      await p.evaluate(s => trial.run(s), setup);
      const r = await p.evaluate(s => trial.run(s), 'mkdir -p /tmp/w && cd /tmp/w\n' + put('add.cu', here('add.cu')) + '/opt/gpu/gpucc add.cu -o add && cp add /mnt/host/add && ./add');
      console.log(r.out, r.err);
      const bytes = await p.evaluate(async () => Array.from(await trial.readFile('add')));
      fs.writeFileSync(__dirname + '/add.x86', Buffer.from(bytes)); console.log('kept add.x86', bytes.length, 'bytes');
    } else {
      t = Date.now(); b = s.stat.bytes;
      const prog = [...fs.readFileSync(__dirname + '/add.x86')];
      await p.evaluate(async bytes => trial.putFile('add', Uint8Array.from(bytes)), prog);
      let r = await p.evaluate(() => trial.run('cp /mnt/host/add /tmp/add && chmod +x /tmp/add && /tmp/add'));
      mark('A. ready-made program ran (' + r.out.trim() + ')', t, b);
      t = Date.now(); b = s.stat.bytes;
      r = await p.evaluate(() => trial.run('/tmp/add'));
      mark('A. again (' + r.out.trim() + ')', t, b);
      const changed = here('add.cu').replace('c[i] = a[i] + b[i]', 'c[i] = a[i] * b[i]');
      await p.evaluate(s => trial.run(s), setup);
      t = Date.now(); b = s.stat.bytes;
      r = await p.evaluate(s => trial.run(s), 'mkdir -p /tmp/w && cd /tmp/w\n' + put('add.cu', changed) + '/opt/gpu/gpucc add.cu -o add && ./add');
      mark('B. changed program built and ran (' + (r.out.trim() || r.err.slice(0, 200)) + ')', t, b);
      t = Date.now(); b = s.stat.bytes;
      r = await p.evaluate(s => trial.run(s), 'cd /tmp/w\n' + put('add.cu', changed.replace('n = 1000', 'n = 999')) + '/opt/gpu/gpucc add.cu -o add && ./add');
      mark('B. changed again (' + r.out.trim() + ')', t, b);
      await new Promise(r => setTimeout(r, 3000)); mark('after 3 s quiet', Date.now(), s.stat.bytes);
      // Compressed size of what was served, file by file, gzip -6 (Pages serves gzip for most types).
      let raw = 0, gz = 0;
      for (const u of served.keys()) { const f = path.join('/home/user/www', u); if (!fs.existsSync(f) || fs.statSync(f).isDirectory()) continue;
        const data = fs.readFileSync(f); raw += data.length; gz += /\.(gz|zip|whl|png|jpg)$/.test(f) ? data.length : zlib.gzipSync(data, {level: 6}).length; }
      console.log(`distinct files served: ${(raw / 1e6).toFixed(1)} MB, about ${(gz / 1e6).toFixed(1)} MB with gzip`);
    }
  } catch (e) { console.log('ERR', String(e).slice(0, 1200)); } finally { clearInterval(sampler); await ctx.close(); s.close(); }
})();

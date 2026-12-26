// node linux-clang.cjs OUT.ptx : compiles kernels.cu with gpu.h by the Clang 14
// of runtime-linux v0.2.0-rc.3, in Chromium, and writes the PTX.
const {chromium} = require('playwright'), fs = require('fs'), {serve, connect} = require('./serve.cjs');
const here = f => fs.readFileSync(__dirname + '/' + f, 'utf8');
const put = (name, text) => `cat > ${name} <<'EOF_${name.replace(/\W/g, '')}'\n${text}\nEOF_${name.replace(/\W/g, '')}\n`;
(async () => {
  const s = await serve('/home/user/www'), b = await chromium.launch();
  try {
    const p = await b.newPage(); await p.goto(s.url);
    await connect(p, '/runtime-linux/v0.2.0-rc.3/frame.html');
    let t = Date.now(); await p.evaluate(() => ask('start', {}));
    console.log('linux start', Date.now() - t, 'ms', (s.stat.bytes / 1e6).toFixed(1), 'MB');
    const script = 'mkdir -p /tmp/k && cd /tmp/k\n' + put('gpu.h', here('gpu.h')) + put('kernels.cu', here('kernels.cu')) +
      'clang --version | head -1\ntime clang -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_70 -O2 -S kernels.cu -o k.ptx 2>&1 | grep -v -i warn\nbase64 -w0 k.ptx\n';
    for (const round of [1, 2]) {
      const at = s.stat.bytes; t = Date.now();
      const r = await p.evaluate(s => ask('run', {script: s}), script);
      const out = r.out || '';
      const m = out.match(/([A-Za-z0-9+/=]{200,})\s*$/);
      console.log('round', round, Date.now() - t, 'ms', ((s.stat.bytes - at) / 1e6).toFixed(1), 'MB more;', out.replace(m?.[1] || '', '').trim().replace(/\n/g, ' | '), r.status);
      if (m) fs.writeFileSync(process.argv[2], Buffer.from(m[1], 'base64'));
      else console.log(JSON.stringify(r).slice(0, 1500));
    }
  } catch (e) { console.log('ERR', String(e).slice(0, 800)); } finally { await b.close(); s.close(); }
})();

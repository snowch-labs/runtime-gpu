// node q2.cjs PROGRAM.cu [...]: builds each program with gpucc inside Linux and runs it through the bridge.
const {chromium} = require('playwright'), fs = require('fs'), {serve} = require('./serve.cjs');
const here = f => fs.readFileSync(__dirname + '/' + f, 'utf8');
const put = (name, text) => `cat > ${name} <<'EOF_FILE'\n${text}\nEOF_FILE\n`;
(async () => {
  const s = await serve('/home/user/www'), b = await chromium.launch();
  try {
    const p = await b.newPage(); p.on('console', m => m.type() === 'error' && console.log('console:', m.text().slice(0, 300)));
    await p.goto(s.url + 'trial/page/index.html'); await p.waitForFunction(() => window.trialReady);
    console.log('linux start ms', Math.round(await p.evaluate(() => trial.startLinux())), (s.stat.bytes / 1e6).toFixed(1), 'MB');
    console.log('gpu start ms', Math.round(await p.evaluate(() => trial.startGpu())), (s.stat.bytes / 1e6).toFixed(1), 'MB');
    const setup = 'mkdir -p /opt/gpu && cd /opt/gpu\n' + ['gpu.h', 'gpu-host.c', 'gpucc'].map(f => put(f, here(f))).join('') + 'chmod +x gpucc\n';
    console.log(JSON.stringify(await p.evaluate(s => trial.run(s), setup)));
    for (const f of process.argv.slice(2)) {
      const name = f.replace(/.*\//, '').replace(/\.cu$/, '');
      const script = 'mkdir -p /tmp/w && cd /tmp/w\n' + put(name + '.cu', fs.readFileSync(f, 'utf8')) +
        `s=$(date +%s%N); /opt/gpu/gpucc ${name}.cu -o ${name} || exit 1; e=$(date +%s%N); echo "built in $(( (e-s)/1000000 )) ms" >&2\n` +
        `s=$(date +%s%N); ./${name}; r=$?; e=$(date +%s%N); echo "ran in $(( (e-s)/1000000 )) ms, exit $r" >&2\n`;
      for (const round of [1, 2]) {
        const at = s.stat.bytes, t = Date.now();
        const r = await p.evaluate(s => { trial.log.length = 0; return trial.run(s); }, script);
        const log = await p.evaluate(() => trial.log.map(x => x.op + ':' + x.ms).join(' '));
        console.log(`=== ${name} round ${round}: ${Date.now() - t} ms, ${((s.stat.bytes - at) / 1e6).toFixed(1)} MB more, status ${r.status}`);
        console.log(r.out.trimEnd()); console.log('[stderr] ' + r.err.trimEnd()); console.log('[requests] ' + log);
      }
    }
  } catch (e) { console.log('ERR', String(e).slice(0, 1200)); } finally { await b.close(); s.close(); }
})();

// node q1-gpu.cjs PTXFILE : runs ptx-run.py in runtime-gpu v0.1.0-rc.2.
const {chromium} = require('playwright'), fs = require('fs'), {serve, connect} = require('./serve.cjs');
(async () => {
  const s = await serve('/home/user/www'), b = await chromium.launch();
  try {
    const p = await b.newPage(); await p.goto(s.url);
    console.log('frame', await connect(p, '/runtime-gpu/v0.1.0-rc.2/frame.html'));
    let t = Date.now(); const st = await p.evaluate(() => ask('start', {compiler: 'late'}));
    console.log('start', Date.now() - t, 'ms', (s.stat.bytes / 1e6).toFixed(1), 'MB read', 'times', JSON.stringify(st.times));
    const src = 'PTX = ' + JSON.stringify(fs.readFileSync(process.argv[2], 'utf8')) + '\n' + fs.readFileSync(__dirname + '/ptx-run.py', 'utf8');
    t = Date.now(); const r = await p.evaluate(s => ask('run', {source: s, filename: 'ptx-run.py'}), src);
    console.log('run', Date.now() - t, 'ms'); console.log(r.stdout); if (r.error) console.log('ERROR', r.error);
  } catch (e) { console.log('ERR', String(e).slice(0, 800)); } finally { await b.close(); s.close(); }
})();

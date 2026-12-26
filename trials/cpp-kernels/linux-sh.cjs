// node linux-sh.cjs SCRIPTFILE : runs one shell script in runtime-linux v0.2.0-rc.3 and prints its output.
const {chromium} = require('playwright'), fs = require('fs'), {serve, connect} = require('./serve.cjs');
(async () => {
  const s = await serve('/home/user/www'), b = await chromium.launch();
  try {
    const p = await b.newPage(); await p.goto(s.url);
    await connect(p, '/runtime-linux/v0.2.0-rc.3/frame.html'); await p.evaluate(() => ask('start', {}));
    const r = await p.evaluate(s => ask('run', {script: s}), fs.readFileSync(process.argv[2], 'utf8'));
    console.log(r.out, 'status', r.status);
  } catch (e) { console.log('ERR', String(e).slice(0, 800)); } finally { await b.close(); s.close(); }
})();

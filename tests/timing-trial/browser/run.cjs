// Trial 2: serve tests/timing-trial/browser with cuda-sim.js, cuda-sim.wasm, gpgpusim.config and kernels.mjs beside index.html
// at http://127.0.0.1:8765/ (for example python3 -m http.server 8765), then: node run.cjs
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  p.on('pageerror', e => console.log('pageerror', e.message));
  await p.goto('http://127.0.0.1:8765/index.html');
  await p.waitForFunction(() => document.title === 'done', null, { timeout: 300000 });
  const r = await p.evaluate(() => window.result);
  for (const row of r.rows) console.log(JSON.stringify(row));
  console.log('jsHeapMB', r.jsHeapMB, 'chromium', b.version());
  await b.close();
})();

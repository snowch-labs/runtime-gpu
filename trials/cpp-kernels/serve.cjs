// A small static server and a page that talks to a runtime's frame.
// node serve.cjs ROOT  -> exports {open(frame), close}
const fs = require('fs'), http = require('http'), path = require('path');
const types = {'.mjs': 'text/javascript', '.js': 'text/javascript', '.html': 'text/html', '.json': 'application/json', '.wasm': 'application/wasm', '.css': 'text/css'};
exports.serve = (root) => new Promise(ok => {
  const stat = {bytes: 0, files: 0};
  const srv = http.createServer((q, r) => {
    const u = decodeURIComponent(q.url.split('?')[0]);
    if (u === '/') return r.writeHead(200, {'content-type': 'text/html'}), r.end('<!doctype html><body></body>');
    const p = path.join(root, path.normalize(u));
    if (!p.startsWith(root) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) return r.writeHead(404), r.end();
    const b = fs.readFileSync(p); stat.bytes += b.length; stat.files++;
    r.writeHead(200, {'content-type': types[path.extname(p)] || 'application/octet-stream', 'content-length': b.length});
    r.end(b);
  });
  srv.listen(0, '127.0.0.1', () => ok({url: 'http://127.0.0.1:' + srv.address().port + '/', stat, close: () => srv.close()}));
});
// Put a frame in the page and give the page ask(cmd, args), with events in window.events.
exports.connect = (page, frame, name = 'ask') => page.evaluate(([frame, name]) => new Promise((ok, no) => {
  let n = 1; const wait = {}; window.events = window.events || [];
  const f = document.createElement('iframe'); f.src = frame; f.style = 'width:400px;height:200px';
  addEventListener('message', e => {
    if (e.source !== f.contentWindow || e.data?.type !== 'runtime-frame-ready') return;
    const c = new MessageChannel();
    c.port1.onmessage = ({data}) => {
      if (data.event) return window.events.push({frame: name, ...data});
      const w = wait[data.id]; if (!w || !('ok' in data)) return;
      delete wait[data.id]; data.ok ? w[0](data.result) : w[1](Error(data.code + ': ' + data.error + ' ' + JSON.stringify(data.detail || '')));
    };
    window[name] = (cmd, args) => new Promise((a, z) => { wait[n] = [a, z]; c.port1.postMessage({id: n++, cmd, args}); });
    f.contentWindow.postMessage({type: 'connect'}, location.origin, [c.port2]); ok(e.data.version);
  });
  document.body.append(f); setTimeout(() => no(Error('no frame ' + frame)), 30000);
}), [frame, name]);

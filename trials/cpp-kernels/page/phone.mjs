// The phone path of the trial: no Linux. The lesson's own program was built
// ahead of time to WebAssembly (build-wasm.sh); runtime-gpu answers its lines.
import {answer} from './gpu-line.mjs';
export async function runReady(name) {
  const make = (await import('./' + name + '.js')).default;
  let out = '', err = '';
  const t = performance.now();
  const program = await make({print: s => { out += s + '\n'; }, printErr: s => { err += s + '\n'; }, gpuLine: answer});
  // With Asyncify, main gives control back at each line it waits for; ccall with async gives its real end.
  const status = await program.ccall('main', 'number', ['number', 'number'], [0, 0], {async: true});
  return {out, err, status, ms: Math.round(performance.now() - t)};
}

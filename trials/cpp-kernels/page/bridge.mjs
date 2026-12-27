// The trial page's bridge: Linux (runtime-linux v0.2.0-rc.3) runs the C++
// program; its requests come on the guest's serial line ttyS2, and
// gpu-line.mjs answers them with the simulated GPU of runtime-gpu.
import {launch} from '/runtime-linux/v0.2.0-rc.3/runtime.mjs';
import {answer, startGpu, log} from './gpu-line.mjs';
export {startGpu, log};
let vm, guest;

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

export const run = (script) => guest.run(script);
export const putFile = (name, bytes) => vm.create_file(name, bytes);
export const readFile = (name) => vm.read_file(name);
export const putUrl = async (name, url) => vm.create_file(name, new Uint8Array(await (await fetch(url)).arrayBuffer()));

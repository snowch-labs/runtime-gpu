// SPDX-License-Identifier: MIT
// Trial 2 (cycles on the small model GPU): a small harness over the standalone
// module cuda-sim.js, as tests/driver.test.mjs uses it. Not a test of the suite.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";

export const dir = resolve(process.env.GPGPUSIM_ARTIFACTS ?? new URL("../../build/gpgpu-sim/out", import.meta.url).pathname);
let factory, wasmModule;

// config: text of a gpgpusim.config to use in place of the built one.
export async function newSim({ config, env = {} } = {}) {
  if (!factory) {
    factory = createRequire(import.meta.url)(resolve(dir, "cuda-sim.js"));
    wasmModule = await WebAssembly.compile(readFileSync(resolve(dir, "cuda-sim.wasm")));
  }
  const chatter = [];
  const m = await factory({
    print: (l) => chatter.push(l), printErr: (l) => chatter.push(l),
    instantiateWasm(imports, receive) {
      const instance = new WebAssembly.Instance(wasmModule, imports);
      receive(instance, wasmModule);
      return instance.exports;
    },
    preRun: [(mod) => { mod.ENV.PTX_SIM_MODE_FUNC = "1"; Object.assign(mod.ENV, env); }],
  });
  if (config) m.FS.writeFile("/sim/gpgpusim.config", config);
  m.FS.chdir("/sim");
  return new Sim(m, chatter);
}

export class Sim {
  constructor(m, chatter) { this.m = m; this.chatter = chatter; this.out = m._malloc(64); }
  view() { return new DataView(this.m.HEAPU8.buffer); }
  u32(p = this.out) { return this.view().getUint32(p, true); }
  bytes(data) { const p = this.m._malloc(Math.max(8, data.length)); this.m.HEAPU8.set(data, p); return p; }
  str(t) { return this.bytes(new TextEncoder().encode(t + "\0")); }
  call(name, ...a) { return this.m["_" + name](...a); }
  ok(name, ...a) { const r = this.call(name, ...a); if (r !== 0) throw Error(`${name} returned ${r}\n${this.chatter.slice(-30).join("\n")}`); return r; }
  start() {
    this.ok("gpu_init", 0);
    this.ok("gpu_device_primary_ctx_retain", this.out, 0);
    this.ok("gpu_ctx_set_current", this.u32());
    return this;
  }
  load(ptx) { this.ok("gpu_module_load_data", this.out, this.str(ptx)); return this.u32(); }
  fn(mod, name) { this.ok("gpu_module_get_function", this.out, mod, this.str(name)); return this.u32(); }
  entry(ptx) { return this.fn(this.load(ptx), /\.entry\s+([^\s(]+)/.exec(ptx)[1]); }
  alloc(n) { this.ok("gpu_mem_alloc", this.out, n); return this.u32(); }
  put(typed) {
    const d = this.alloc(typed.byteLength), b = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
    const p = this.bytes(b); this.ok("gpu_memcpy_host_to_device", d, p, b.length); this.m._free(p); return d;
  }
  get(Type, d, count) {
    const n = count * Type.BYTES_PER_ELEMENT, p = this.m._malloc(Math.max(8, n));
    this.ok("gpu_memcpy_device_to_host", p, d, n);
    const r = new Type(this.m.HEAPU8.slice(p, p + n).buffer); this.m._free(p); return r;
  }
  params(args) {
    const slots = this.m._malloc(8 * args.length + 4 * args.length + 8), table = slots + 8 * args.length;
    args.forEach(([kind, value], k) => {
      const at = slots + 8 * k, v = this.view();
      if (kind === "u64") v.setBigUint64(at, BigInt(value), true);
      else if (kind === "u32") v.setUint32(at, value, true);
      else if (kind === "s32") v.setInt32(at, value, true);
      else if (kind === "f32") v.setFloat32(at, value, true);
      else throw Error(kind);
      v.setUint32(table + 4 * k, at, true);
    });
    return table;
  }
  launch(f, grid, block, args = [], shared = 0) {
    const [gx, gy = 1, gz = 1] = [grid].flat(), [bx, by = 1, bz = 1] = [block].flat();
    return this.call("gpu_launch_kernel", f, gx, gy, gz, bx, by, bz, shared, 0, args.length ? this.params(args) : 0, 0);
  }
  timing(mode, limit = 0) { this.ok("gpgpusim_timing_mode", mode, limit); }
  timingTake() { return JSON.parse(this.m.UTF8ToString(this.call("gpgpusim_timing_take"))); }
  heapBytes() { return this.m.HEAPU8.buffer.byteLength; }
}

// A Numba array argument: meminfo, parent, nitems, itemsize, data, shape, stride (1-D).
export const numbaArray = (d, n, itemsize) =>
  [["u64", 0], ["u64", 0], ["u64", n], ["u64", itemsize], ["u64", d], ["u64", n], ["u64", itemsize]];

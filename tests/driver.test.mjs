// SPDX-License-Identifier: MIT
// Written clean-room from docs/clean-room/driver-spec.md (sections 9 and 12.6).
//
// The driver specification's acceptance tests T-1 to T-29, run against the
// driver directly: the standalone module cuda-sim.js/.wasm, which links the
// same objects as simulated-gpu.so (runtime/recipes/gpgpu-sim/build.sh). Every test gets a
// fresh simulator, as another course does. The tests that the specification
// assigns to a browser page (T-2, T-3 and T-9 to T-13 through Numba) also run
// there, in tests/browser/programs.mjs; here they are checked at the driver.
//
//   GPGPUSIM_ARTIFACTS=DIR node --test tests/driver.test.mjs
//
// DIR holds cuda-sim.js and cuda-sim.wasm (default: build/gpgpu-sim/out, where
// runtime/build.sh gpgpu-sim puts them).
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { test } from "node:test";

const dir = resolve(process.env.GPGPUSIM_ARTIFACTS ?? new URL("../build/gpgpu-sim/out", import.meta.url).pathname);
const present = existsSync(resolve(dir, "cuda-sim.js"));
// On a server (CI) nothing may be skipped because the build is missing.
if (process.env.CI && !present) throw Error(`no cuda-sim.js in ${dir}`);
const fixtures = new URL("./driver/", import.meta.url);
const kernelsPtx = readFileSync(new URL("kernels.ptx", fixtures), "utf8");

// Bytes of a pointer in the simulator: 4 in WebAssembly, 8 in the library for Linux (tests/linux/run.sh).
const P = Number(process.env.GPGPUSIM_POINTER ?? 4);
const words = (...v) => new Uint8Array((P === 8 ? BigUint64Array.from(v, BigInt) : Uint32Array.from(v)).buffer);
const MiB = 1 << 20;
const POOL = 64 * MiB;

// ------------------------------------------------------------- harness

let factory, wasmModule, lastChatter = [];
async function newSim() {
  if (!factory) {
    factory = createRequire(import.meta.url)(resolve(dir, "cuda-sim.js"));
    wasmModule = await WebAssembly.compile(readFileSync(resolve(dir, "cuda-sim.wasm")));
  }
  const chatter = (lastChatter = []);
  // As that course's worker: instantiateWasm, PTX_SIM_MODE_FUNC in preRun.
  const m = await factory({
    print: (line) => chatter.push(line),
    printErr: (line) => chatter.push(line),
    instantiateWasm(imports, receive) {
      const instance = new WebAssembly.Instance(wasmModule, imports);
      receive(instance, wasmModule);
      return instance.exports;
    },
    preRun: [(mod) => { mod.ENV.PTX_SIM_MODE_FUNC = "1"; }],
  });
  m.FS.chdir("/sim");
  return new Sim(m, chatter);
}

class Sim {
  constructor(m, chatter) {
    this.m = m;
    this.chatter = chatter;
    this.out = m._malloc(64);
  }
  view() { return new DataView(this.m.HEAPU8.buffer); }
  u32(p = this.out) { return this.view().getUint32(p, true); }
  i32(p = this.out) { return this.view().getInt32(p, true); }
  bytes(data) {
    const p = this.m._malloc(Math.max(8, data.length));
    this.m.HEAPU8.set(data, p);
    return p;
  }
  str(text) { return this.bytes(new TextEncoder().encode(text + "\0")); }
  call(name, ...args) { return this.m["_" + name](...args); }
  ok(name, ...args) {
    const r = this.call(name, ...args);
    assert.equal(r, 0, `${name} returned ${r}`);
    return r;
  }
  // gpu_init, primary context of ordinal 0 retained and current (12.4 item 1).
  start(ordinal = 0) {
    this.ok("gpu_init", 0);
    return this.retainCurrent(ordinal);
  }
  retainCurrent(ordinal) {
    this.ok("gpu_device_primary_ctx_retain", this.out, ordinal);
    const ctx = this.u32();
    this.ok("gpu_ctx_set_current", ctx);
    return ctx;
  }
  load(ptx) {
    this.ok("gpu_module_load_data", this.out, this.str(ptx));
    return this.u32();
  }
  fn(module, name) {
    this.ok("gpu_module_get_function", this.out, module, this.str(name));
    return this.u32();
  }
  alloc(bytes, name = "gpu_mem_alloc", ...more) {
    this.ok(name, this.out, bytes, ...more);
    return this.u32();
  }
  memInfo() {
    this.ok("gpu_mem_get_info", this.out, this.out + P);
    return { free: this.u32(), total: this.u32(this.out + P) };
  }
  htod(dptr, typed, name = "gpu_memcpy_host_to_device") {
    const bytes = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
    const p = this.bytes(bytes);
    const r = this.call(name, dptr, p, bytes.length);
    this.m._free(p);
    return r;
  }
  dtoh(Type, dptr, count, name = "gpu_memcpy_device_to_host") {
    const n = count * Type.BYTES_PER_ELEMENT;
    const p = this.m._malloc(Math.max(8, n));
    this.ok(name, p, dptr, n);
    const result = new Type(this.m.HEAPU8.slice(p, p + n).buffer);
    this.m._free(p);
    return result;
  }
  // Arguments: [kind, value] with kind u64/u32/s32/f32/f64; each in its own
  // 8-byte slot of a table, as both clients pass them.
  params(args) {
    const slots = this.m._malloc(8 * args.length + P * args.length + 8);
    const table = slots + 8 * args.length;
    args.forEach(([kind, value], k) => {
      const at = slots + 8 * k, v = this.view();
      if (kind === "u64") v.setBigUint64(at, BigInt(value), true);
      else if (kind === "u32") v.setUint32(at, value, true);
      else if (kind === "s32") v.setInt32(at, value, true);
      else if (kind === "f32") v.setFloat32(at, value, true);
      else if (kind === "f64") v.setFloat64(at, value, true);
      else throw new Error(kind);
      v.setUint32(table + P * k, at, true);
      if (P === 8) v.setUint32(table + P * k + 4, 0, true);
    });
    return table;
  }
  launch(f, grid, block, args = [], shared = 0, name = "gpu_launch_kernel") {
    const [gx, gy = 1, gz = 1] = [grid].flat(), [bx, by = 1, bz = 1] = [block].flat();
    const table = args.length ? this.params(args) : 0;
    if (name === "gpu_launch_cooperative_kernel") return this.call(name, f, gx, gy, gz, bx, by, bz, shared, 0, table);
    return this.call(name, f, gx, gy, gz, bx, by, bz, shared, 0, table, 0);
  }
  printfTake() {
    const p = this.call("gpgpusim_printf_take");
    return p ? this.m.UTF8ToString(p) : "";
  }
  uuid(ordinal) {
    this.ok("gpu_device_get_uuid", this.out, ordinal);
    return [...this.m.HEAPU8.slice(this.out, this.out + 16)];
  }
  count() {
    this.ok("gpu_device_get_count", this.out);
    return this.i32();
  }
}

const only = process.env.DRIVER_TEST_ONLY;
const it = (name, body) => test(name, { skip: (!present && `no cuda-sim.js in ${dir}`) || (only && !name.startsWith(only + " ") && "not selected") }, async () => {
  try { await body(); } catch (error) { if (process.env.DRIVER_TEST_CHATTER) console.log(lastChatter.slice(-40).join("\n")); throw error; }
});
const ptxHeader = ".version 7.0\n.target sm_70\n.address_size 64\n";

// A kernel storing one value: ld from src (optional), op, st to the out param.
const storeKernel = (name, body, regs = "") => `
.visible .entry ${name}(.param .u64 out_param)
{
  .reg .b64 %rd<4>;
  .reg .b32 %r<8>;
  .reg .f32 %f<8>;
  .reg .pred %p<4>;
  ${regs}
  ld.param.u64 %rd1, [out_param];
  cvta.to.global.u64 %rd2, %rd1;
  ${body}
  ret;
}
`;

// --------------------------------------------- devices and visibility

it("T-1 default inventory", async () => {
  const s = await newSim();
  s.ok("gpu_init", 0);
  assert.equal(s.count(), 1);
  s.ok("gpu_device_compute_capability", s.out, s.out + 4, 0);
  assert.deepEqual([s.i32(), s.i32(s.out + 4)], [8, 0]);
  s.ok("gpu_device_get_attribute", s.out, 75, 0);
  assert.equal(s.i32(), 8);
  s.ok("gpu_device_get_attribute", s.out, 76, 0);
  assert.equal(s.i32(), 0);
  s.ok("gpgpusim_set_visible_devices", 2, 0, 1, 0);
  const a = s.uuid(0), b = s.uuid(1);
  assert.notDeepEqual(a, b);
  assert.deepEqual(s.uuid(0), a);
  assert.deepEqual(s.uuid(1), b);
  s.ok("gpu_device_get_name", s.out, 64, 0);
  assert.match(s.m.UTF8ToString(s.out), /GPGPU-Sim/);
  s.ok("gpu_driver_get_version", s.out);
  assert.equal(s.i32(), 12020);
});

it("T-2 reordering", async () => {
  const s = await newSim();
  s.ok("gpu_init", 0);
  const A = Array.from({ length: 16 }, (_, i) => 0xa0 + i), B = Array.from({ length: 16 }, (_, i) => 0xb0 + i);
  s.ok("gpgpusim_set_device_uuid", 0, s.bytes(Uint8Array.from(A)));
  s.ok("gpgpusim_set_device_uuid", 1, s.bytes(Uint8Array.from(B)));
  s.ok("gpgpusim_set_visible_devices", 2, 1, 0, 0);
  assert.deepEqual(s.uuid(0), B);
  assert.deepEqual(s.uuid(1), A);
});

it("T-3 no devices", async () => {
  const s = await newSim();
  s.ok("gpu_init", 0);
  assert.equal(s.call("gpgpusim_set_visible_devices", 0, 0, 1, 0), 0);
  assert.equal(s.count(), 0);
  assert.equal(s.call("gpu_device_get", s.out, 0), 101);
});

it("T-4 rejections", async () => {
  const s = await newSim();
  s.ok("gpu_init", 0);
  const before = s.uuid(0);
  for (const args of [[3, 0, 1, 0], [2, 0, 0, 0], [1, 2, 0, 0]]) {
    assert.notEqual(s.call("gpgpusim_set_visible_devices", ...args), 0, String(args));
    assert.equal(s.count(), 1);
    assert.deepEqual(s.uuid(0), before);
  }
});

it("T-5 idempotent configure", async () => {
  const s = await newSim();
  const ctx = s.start();
  const p = s.alloc(16);
  s.htod(p, Int32Array.of(1, 2, 3, 4));
  s.ok("gpgpusim_set_visible_devices", 1, 0, 1, 0);
  assert.deepEqual([...s.dtoh(Int32Array, p, 4)], [1, 2, 3, 4]);
  s.ok("gpu_ctx_get_current", s.out);
  assert.equal(s.u32(), ctx);
});

// --------------------------------------------------------------- memory

it("T-6 budget", async () => {
  const s = await newSim();
  s.start();
  assert.deepEqual(s.memInfo(), { free: POOL, total: POOL });
  const p = s.alloc(257);
  assert.equal(s.memInfo().free, POOL - 512);
  s.ok("gpu_mem_free", p);
  assert.equal(s.memInfo().free, POOL);
});

it("T-7 coalescing and out of memory", async () => {
  const s = await newSim();
  s.start();
  const blocks = Array.from({ length: 64 }, () => s.alloc(MiB));
  for (const start of [1, 0]) for (let i = start; i < 64; i += 2) s.ok("gpu_mem_free", blocks[i]);
  assert.equal(s.memInfo().free, POOL);
  s.alloc(POOL);
  assert.equal(s.call("gpu_mem_alloc", s.out, 256), 2);
});

it("T-8 independent pools", async () => {
  const s = await newSim();
  s.ok("gpu_init", 0);
  s.ok("gpgpusim_set_visible_devices", 2, 0, 1, 0);
  s.retainCurrent(0);
  const p0 = s.alloc(MiB);
  s.ok("gpu_device_primary_ctx_retain", s.out, 1);
  const ctx1 = s.u32();
  s.ok("gpu_ctx_push_current", ctx1);
  assert.equal(s.memInfo().free, POOL);
  const p1 = s.alloc(MiB);
  s.ok("gpu_ctx_pop_current", s.out);
  assert.equal(s.memInfo().free, POOL - MiB);
  assert.equal(Math.floor((p0 - 0xc0000000) / 0x20000000), 0);
  assert.equal(Math.floor((p1 - 0xc0000000) / 0x20000000), 1);
});

// --------------------------------------------------------- kernel output

// Numba's packing (8-byte slots, %lld, double, string address), as in
// tests/numba-docs/kernel_print.py.
const printPtx = ptxHeader + `
.extern .func (.param .b32 func_retval0) vprintf(.param .b64 vprintf_param_0, .param .b64 vprintf_param_1);
.global .align 1 .b8 fmt[19] = {37, 108, 108, 100, 32, 37, 102, 32, 37, 115, 32, 37, 108, 108, 100, 10, 0, 0, 0};
.global .align 1 .b8 word[5] = {116, 101, 120, 116, 0};
.visible .entry show()
{
  .local .align 8 .b8 depot[32];
  .reg .b32 %r<4>;
  .reg .b64 %rd<12>;
  .reg .f64 %fd<2>;
  mov.u64 %rd1, depot;
  cvta.local.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  cvt.u64.u32 %rd3, %r1;
  mov.u64 %rd4, 7;
  st.local.u64 [%rd1], %rd4;
  mov.f64 %fd1, 0d400C000000000000;
  st.local.f64 [%rd1+8], %fd1;
  mov.u64 %rd5, word;
  cvta.global.u64 %rd6, %rd5;
  st.local.u64 [%rd1+16], %rd6;
  st.local.u64 [%rd1+24], %rd3;
  mov.u64 %rd7, fmt;
  cvta.global.u64 %rd8, %rd7;
  {
  .reg .b32 temp;
  .param .b64 param0;
  st.param.b64 [param0], %rd8;
  .param .b64 param1;
  st.param.b64 [param1], %rd2;
  .param .b32 retval0;
  call.uni (retval0), vprintf, (param0, param1);
  ld.param.b32 temp, [retval0];
  }
  ret;
}
`;

it("T-9 printf", async () => {
  const s = await newSim();
  s.start();
  const f = s.fn(s.load(printPtx), "show");
  s.ok("gpu_launch_kernel", f, 1, 1, 1, 2, 1, 1, 0, 0, 0, 0);
  s.ok("gpu_ctx_synchronize");
  assert.equal(s.printfTake(), "7 3.500000 text 0\n7 3.500000 text 1\n");
  assert.equal(s.printfTake(), "");
});

const dynSharedPtx = ptxHeader + `
.extern .shared .align 4 .b8 dyn_a[];
.extern .shared .align 4 .b8 dyn_b[];
.visible .entry alias(.param .u64 out_param)
{
  .reg .b64 %rd<4>;
  .reg .b32 %r<4>;
  .reg .f32 %f<4>;
  ld.param.u64 %rd1, [out_param];
  cvta.to.global.u64 %rd2, %rd1;
  mov.f32 %f1, 0f4048F5C3;
  st.shared.f32 [dyn_a], %f1;
  bar.sync 0;
  ld.shared.f32 %f2, [dyn_b];
  ld.shared.u32 %r1, [dyn_b];
  mov.u32 %r2, %dynamic_smem_size;
  st.global.f32 [%rd2], %f2;
  st.global.u32 [%rd2+4], %r1;
  st.global.u32 [%rd2+8], %r2;
  ret;
}
`;

it("T-10 dynamic shared memory", async () => {
  const s = await newSim();
  s.start();
  const f = s.fn(s.load(dynSharedPtx), "alias");
  const out = s.alloc(16);
  s.ok("gpu_launch_kernel", f, 1, 1, 1, 1, 1, 1, 8, 0, s.params([["u64", out]]), 0);
  const words = s.dtoh(Uint32Array, out, 3);
  assert.equal(new Float32Array(words.buffer)[0].toFixed(6), "3.140000");
  assert.equal(words[1], 1078523331);
  assert.equal(words[2], 8);
});

// ------------------------------------------------------ cooperative launches

// Every thread marks its slot, syncs the grid, then reads a slot written by
// another block (Numba's cg.this_grid().sync() calls these two functions).
const gridSyncPtx = ptxHeader + `
.extern .func (.param .b64 func_retval0) cudaCGGetIntrinsicHandle(.param .b32 p0);
.extern .func (.param .b32 func_retval0) cudaCGSynchronize(.param .b64 p0, .param .b32 p1);
.visible .entry gridsync(.param .u64 marks_param, .param .u64 out_param, .param .u32 n_param)
{
  .reg .b64 %rd<12>;
  .reg .b32 %r<12>;
  ld.param.u64 %rd1, [marks_param];
  cvta.to.global.u64 %rd2, %rd1;
  ld.param.u64 %rd3, [out_param];
  cvta.to.global.u64 %rd4, %rd3;
  ld.param.u32 %r1, [n_param];
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mov.u32 %r4, %tid.x;
  mad.lo.s32 %r5, %r2, %r3, %r4;
  mul.wide.u32 %rd5, %r5, 4;
  add.s64 %rd6, %rd2, %rd5;
  add.s32 %r6, %r5, 1;
  st.global.u32 [%rd6], %r6;
  {
  .param .b32 param0;
  st.param.b32 [param0], 4;
  .param .b64 retval0;
  call.uni (retval0), cudaCGGetIntrinsicHandle, (param0);
  ld.param.b64 %rd7, [retval0];
  }
  {
  .param .b64 param0;
  st.param.b64 [param0], %rd7;
  .param .b32 param1;
  st.param.b32 [param1], 0;
  .param .b32 retval0;
  call.uni (retval0), cudaCGSynchronize, (param0, param1);
  ld.param.b32 %r7, [retval0];
  }
  add.s32 %r8, %r5, %r3;
  rem.u32 %r9, %r8, %r1;
  mul.wide.u32 %rd8, %r9, 4;
  add.s64 %rd9, %rd2, %rd8;
  ld.global.u32 %r10, [%rd9];
  add.s64 %rd10, %rd4, %rd5;
  st.global.u32 [%rd10], %r10;
  ret;
}
`;

it("T-11 grid sync", async () => {
  const s = await newSim();
  s.start();
  const f = s.fn(s.load(gridSyncPtx), "gridsync");
  for (const [grid, block] of [[2, 16], [32, 32]]) {
    const n = grid * block, marks = s.alloc(4 * n), out = s.alloc(4 * n);
    assert.equal(s.launch(f, grid, block, [["u64", marks], ["u64", out], ["u32", n]], 0, "gpu_launch_cooperative_kernel"), 0);
    const got = s.dtoh(Uint32Array, out, n);
    const want = Uint32Array.from({ length: n }, (_, i) => ((i + block) % n) + 1);
    assert.deepEqual(got, want, `grid ${grid} x ${block}`);
  }
  // Numba's max_cooperative_grid_blocks(32): blocks per SM times SMs.
  s.ok("gpu_occupancy_max_active_blocks_per_multiprocessor", s.out, f, 32, 0);
  const perSM = s.i32();
  s.ok("gpu_device_get_attribute", s.out, 16, 0);
  assert.ok(perSM * s.i32() >= 32);
});

it("T-12 cooperative limit", async () => {
  const s = await newSim();
  s.start();
  const f = s.fn(s.load(gridSyncPtx), "gridsync");
  for (const [blocks, code] of [[81, 720], [80, 0]]) {
    const n = blocks * 32, marks = s.alloc(4 * n), out = s.alloc(4 * n);
    assert.equal(s.launch(f, blocks, 32, [["u64", marks], ["u64", out], ["u32", n]], 0, "gpu_launch_cooperative_kernel"), code);
    const ran = s.dtoh(Uint32Array, marks, n).some((v) => v !== 0);
    assert.equal(ran, code === 0);
  }
});

// ------------------------------------------------------- streams and events

it("T-13 stream and event acceptance", async () => {
  const s = await newSim();
  s.start();
  s.ok("gpu_stream_create", s.out, 1);
  const stream = s.u32();
  s.ok("gpu_event_create", s.out, 0);
  const event = s.u32();
  s.ok("gpu_event_record", event, stream);
  assert.equal(s.call("gpu_event_query", event), 0);
  s.ok("gpu_event_synchronize", event);
  s.ok("gpu_stream_wait_event", stream, event, 0);
  const calls = [];
  const callback = s.m.addFunction((h, status, data) => calls.push([h, status, data]), "viii");
  s.ok("gpu_stream_add_callback", stream, callback, 1234, 0);
  assert.deepEqual(calls, [[stream, 0, 1234]]);
  s.ok("gpu_stream_synchronize", stream);
  assert.deepEqual(calls.length, 1);
  const host = s.bytes(new Uint8Array(Int32Array.of(5, 6).buffer));
  const p = s.alloc(8);
  s.ok("gpu_memcpy_host_to_device_async", p, host, 8, stream);
  s.ok("gpu_memset_bytes_async", p, 0, 4, stream);
  s.ok("gpu_memcpy_device_to_host_async", host, p, 8, stream);
  assert.deepEqual([...new Int32Array(s.m.HEAPU8.slice(host, host + 8).buffer)], [0, 6]);
  s.ok("gpu_event_create", s.out, 0);
  const later = s.u32();
  s.ok("gpu_event_record", later, 0);
  s.ok("gpu_event_elapsed_time", s.out, event, later);
  assert.ok(s.view().getFloat32(s.out, true) >= 0);
  s.ok("gpu_stream_destroy", stream);
  assert.equal(s.call("gpu_stream_destroy", stream), 400);
});

// --------------------------------------------------------------- peers

it("T-14 peer codes", async () => {
  const s = await newSim();
  s.ok("gpu_init", 0);
  s.ok("gpgpusim_set_visible_devices", 2, 0, 1, 0b0010);
  s.ok("gpu_device_can_access_peer", s.out, 0, 1);
  assert.equal(s.i32(), 1);
  s.ok("gpu_device_can_access_peer", s.out, 1, 0);
  assert.equal(s.i32(), 0);
  const ctx0 = s.retainCurrent(0);
  const p0 = s.alloc(256);
  const ctx1 = s.retainCurrent(1);
  const p1 = s.alloc(256);
  s.htod(p1, Int32Array.of(41, 42));
  assert.equal(s.call("gpu_ctx_enable_peer_access", ctx0, 0), 217);
  s.ok("gpu_ctx_set_current", ctx0);
  assert.equal(s.call("gpu_ctx_enable_peer_access", ctx1, 0), 0);
  assert.equal(s.call("gpu_ctx_enable_peer_access", ctx1, 0), 704);
  assert.equal(s.call("gpu_memcpy_device_to_device", p0, p1, 8), 0);
  assert.deepEqual([...s.dtoh(Int32Array, p0, 2)], [41, 42]);
  assert.equal(s.call("gpu_memcpy_device_to_device", p1, p0, 8), 705);
});

// -------------------------------------------------------------- modules

const globalModule = (value) => ptxHeader + `
.global .align 4 .u32 g = ${value};
` + storeKernel("k", "ld.global.u32 %r1, [g];\n  st.global.u32 [%rd2], %r1;");

it("T-15 module isolation", async () => {
  const s = await newSim();
  s.start();
  const a = s.load(globalModule(1)), b = s.load(globalModule(2));
  const where = (module) => {
    s.ok("gpu_module_get_global", s.out, s.out + P, module, s.str("g"));
    assert.equal(s.u32(s.out + P), 4);
    return s.u32();
  };
  assert.notEqual(where(a), where(b));
  const out = s.alloc(4);
  const run = (module) => {
    s.ok("gpu_launch_kernel", s.fn(module, "k"), 1, 1, 1, 1, 1, 1, 0, 0, s.params([["u64", out]]), 0);
    return s.dtoh(Uint32Array, out, 1)[0];
  };
  assert.equal(run(a), 1);
  assert.equal(run(b), 2);
  const kb = s.fn(b, "k");
  s.ok("gpu_module_unload", a);
  s.ok("gpu_launch_kernel", kb, 1, 1, 1, 1, 1, 1, 0, 0, s.params([["u64", out]]), 0);
  assert.equal(s.dtoh(Uint32Array, out, 1)[0], 2);
  // A global's bytes can be copied like an allocation's (3.5).
  s.htod(where(b), Uint32Array.of(9));
  s.ok("gpu_launch_kernel", kb, 1, 1, 1, 1, 1, 1, 0, 0, s.params([["u64", out]]), 0);
  assert.equal(s.dtoh(Uint32Array, out, 1)[0], 9);
});

it("T-16 initializers", async () => {
  const s = await newSim();
  s.start();
  const ptx = ptxHeader + `
.const .align 4 .f32 c[2] = {1.5, -2.0};
.const .align 4 .f32 h[2] = {0f3FC00000, 0fC0000000};
` + storeKernel("k", `ld.const.f32 %f1, [c];
  ld.const.f32 %f2, [c+4];
  ld.const.f32 %f3, [h];
  ld.const.f32 %f4, [h+4];
  st.global.f32 [%rd2], %f1;
  st.global.f32 [%rd2+4], %f2;
  st.global.f32 [%rd2+8], %f3;
  st.global.f32 [%rd2+12], %f4;`);
  const out = s.alloc(16);
  s.ok("gpu_launch_kernel", s.fn(s.load(ptx), "k"), 1, 1, 1, 1, 1, 1, 0, 0, s.params([["u64", out]]), 0);
  assert.deepEqual([...s.dtoh(Float32Array, out, 4)], [1.5, -2, 1.5, -2]);
});

it("T-17 lookup errors", async () => {
  const s = await newSim();
  s.start();
  const m = s.load(globalModule(1));
  assert.equal(s.call("gpu_module_get_function", s.out, m, s.str("missing")), 500);
  assert.equal(s.call("gpu_module_get_global", s.out, s.out + 4, m, s.str("missing")), 500);
  s.ok("gpu_module_unload", m);
  assert.equal(s.call("gpu_module_unload", m), 400);
});

it("T-18 load options", async () => {
  const s = await newSim();
  s.start();
  // Numba's five options: info log, its size, error log, its size, verbose.
  const size = 64;
  const info = s.m._malloc(size), error = s.m._malloc(size);
  s.m.HEAPU8.fill(0xff, info, info + size);
  s.m.HEAPU8.fill(0xff, error, error + size);
  const options = s.bytes(new Uint8Array(Int32Array.of(3, 4, 5, 6, 12).buffer));
  const values = s.bytes(words(info, size, error, size, 1));
  s.ok("gpu_module_load_data_ex", s.out, s.str(globalModule(3)), 5, options, values);
  for (const [buffer, slot] of [[info, 1], [error, 3]]) {
    const text = s.m.HEAPU8.slice(buffer, buffer + size);
    assert.ok(text.indexOf(0) >= 0 && text.indexOf(0) < size);
    assert.ok(s.u32(values + P * slot) < size);
  }
  // Not PTX: INVALID_IMAGE, with a message in the error log. (The size
  // slots now hold the lengths written, so give the sizes again.)
  const again = s.bytes(words(info, size, error, size, 1));
  assert.equal(s.call("gpu_module_load_data_ex", s.out, s.str("\x7fELF"), 5, options, again), 200);
  assert.ok(s.m.UTF8ToString(error).length > 0);
});

// ------------------------------------------------- contexts and validation

it("T-19 contexts", async () => {
  const s = await newSim();
  s.ok("gpu_init", 0);
  const state = () => {
    s.ok("gpu_device_primary_ctx_get_state", 0, s.out, s.out + 4);
    return s.i32(s.out + 4);
  };
  assert.equal(state(), 0);
  s.ok("gpu_device_primary_ctx_retain", s.out, 0);
  const ctx = s.u32();
  assert.equal(state(), 1);
  s.ok("gpu_device_primary_ctx_retain", s.out, 0);
  assert.equal(s.u32(), ctx);
  assert.equal(state(), 1);
  assert.equal(s.call("gpu_device_primary_ctx_set_flags", 0, 0), 708);
  s.ok("gpu_device_primary_ctx_release", 0);
  assert.equal(state(), 1);
  s.ok("gpu_device_primary_ctx_release", 0);
  assert.equal(state(), 0);
  s.ok("gpu_device_primary_ctx_set_flags", 0, 4);
  assert.equal(s.call("gpu_ctx_pop_current", s.out), 201);

  s.ok("gpu_device_primary_ctx_retain", s.out, 0);
  s.ok("gpu_ctx_push_current", s.u32());
  s.alloc(5 * MiB);
  assert.equal(s.memInfo().free, POOL - 5 * MiB);
  s.ok("gpu_device_primary_ctx_reset", 0);
  s.ok("gpu_device_primary_ctx_retain", s.out, 0);
  s.ok("gpu_ctx_push_current", s.u32());
  assert.equal(s.memInfo().free, POOL);

  // A created context, destroyed, is reported as destroyed.
  s.ok("gpu_ctx_create", s.out, 0, 0);
  const created = s.u32();
  s.ok("gpu_ctx_destroy", created);
  assert.equal(s.call("gpu_ctx_push_current", created), 709);
});

it("T-20 validation", async () => {
  const s = await newSim();
  s.start();
  const p = s.alloc(256);
  assert.equal(s.htod(p + 1, new Uint8Array(256)), 1);
  assert.equal(s.htod(p + 256, new Uint8Array(1)), 1);
  assert.equal(s.htod(p, new Uint8Array(256)), 0);
  assert.equal(s.call("gpu_device_get", s.out, 2), 101);
  const f = s.fn(s.load(globalModule(1)), "k");
  assert.equal(s.launch(f, 1, [33, 33, 1], [["u64", p]]), 1);
  assert.equal(s.call("gpu_mem_free", p + 4), 1);
});

// ----------------------------------------------------------- conversions

// [name, PTX type of input, input bits writer, instruction, output type]
const conversions = [
  ["rni_s32_f32_a", "f32", 2.5, "cvt.rni.s32.f32", "s32", 2],
  ["rni_s32_f32_b", "f32", 3.5, "cvt.rni.s32.f32", "s32", 4],
  ["rzi_s32_f32", "f32", -2.7, "cvt.rzi.s32.f32", "s32", -2],
  ["rpi_s32_f32", "f32", 2.1, "cvt.rpi.s32.f32", "s32", 3],
  ["rmi_s32_f32", "f32", -2.1, "cvt.rmi.s32.f32", "s32", -3],
  ["rzi_s32_nan", "f32", NaN, "cvt.rzi.s32.f32", "s32", 0],
  ["rzi_s32_big", "f32", 3e9, "cvt.rzi.s32.f32", "s32", 2147483647],
  ["rzi_u32_neg", "f32", -1, "cvt.rzi.u32.f32", "u32", 0],
  ["rz_f32_s32", "s32", 16777217, "cvt.rz.f32.s32", "f32", 16777216],
  ["rp_f32_s32", "s32", 16777217, "cvt.rp.f32.s32", "f32", 16777218],
  ["rn_f32_u64", "u64", 2n ** 64n - 1n, "cvt.rn.f32.u64", "f32", 18446744073709551616],
  ["rz_f32_u64", "u64", 2n ** 64n - 1n, "cvt.rz.f32.u64", "f32", 18446742974197923840],
  ["sat_f32", "f32", 1.5, "cvt.sat.f32.f32", "f32", 1],
  ["sat_f32_nan", "f32", NaN, "cvt.sat.f32.f32", "f32", 0],
  ["ex2_f32", "f32", 3, "ex2.approx.f32", "f32", 8],
  ["rsqrt_f32", "f32", 4, "rsqrt.approx.f32", "f32", 0.5],
];
const reg = { f32: "%f", s32: "%r", u32: "%r", u64: "%rd" };
const ptxType = { f32: "f32", s32: "s32", u32: "u32", u64: "u64" };

it("T-21 conversions", async () => {
  const s = await newSim();
  s.start();
  const entries = conversions.map(([name, from, , op, to]) => `
.visible .entry ${name}(.param .u64 in_param, .param .u64 out_param)
{
  .reg .b64 %rd<8>;
  .reg .b32 %r<4>;
  .reg .f32 %f<4>;
  ld.param.u64 %rd1, [in_param];
  cvta.to.global.u64 %rd2, %rd1;
  ld.param.u64 %rd3, [out_param];
  cvta.to.global.u64 %rd4, %rd3;
  ld.global.${ptxType[from]} ${reg[from]}${from === "u64" ? 5 : 1}, [%rd2];
  ${op} ${reg[to]}2, ${reg[from]}${from === "u64" ? 5 : 1};
  st.global.${ptxType[to]} [%rd4], ${reg[to]}2;
  ret;
}`).join("\n");
  const m = s.load(ptxHeader + entries);
  const input = s.alloc(8), out = s.alloc(8);
  for (const [name, from, value, , to, want] of conversions) {
    const bytes = new DataView(new ArrayBuffer(8));
    if (from === "f32") bytes.setFloat32(0, value, true);
    else if (from === "s32") bytes.setInt32(0, value, true);
    else bytes.setBigUint64(0, value, true);
    s.htod(input, new Uint8Array(bytes.buffer));
    s.ok("gpu_launch_kernel", s.fn(m, name), 1, 1, 1, 1, 1, 1, 0, 0, s.params([["u64", input], ["u64", out]]), 0);
    const got = to === "f32" ? s.dtoh(Float32Array, out, 1)[0]
      : to === "s32" ? s.dtoh(Int32Array, out, 1)[0] : s.dtoh(Uint32Array, out, 1)[0];
    assert.ok(Object.is(got, want) || got === want, `${name}: got ${got}, want ${want}`);
  }
});

// ------------------------------------------------------ unsupported paths

it("T-22 unsupported paths", async () => {
  const s = await newSim();
  s.start();
  assert.equal(s.call("gpu_mem_host_alloc", s.out, 64, 2), 801);
  const p = s.alloc(64);
  assert.equal(s.call("gpu_ipc_get_mem_handle", s.out, p), 801);
  assert.equal(typeof s.m._gpu_ipc_open_mem_handle, "function");
  assert.equal(s.call("gpu_mem_host_get_device_pointer", s.out, s.out, 0), 801);
  s.ok("gpu_mem_host_alloc", s.out, 64, 0);
  const host = s.u32();
  s.ok("gpu_mem_host_get_flags", s.out, host + 8);
  assert.equal(s.u32(), 0);
  s.ok("gpu_mem_free_host", host);
  assert.equal(s.call("gpu_mem_free_host", host), 1);
  s.ok("gpu_mem_host_register", s.out, 32, 0);
  assert.equal(s.call("gpu_mem_host_register", s.out + 16, 32, 0), 712);
  s.ok("gpu_mem_host_unregister", s.out);
  assert.equal(s.call("gpu_mem_host_unregister", s.out), 713);
});

// ------------------------------------------------------ managed memory (O-33)

it("T-22a managed memory", async () => {
  const s = await newSim();
  s.start();
  s.ok("gpu_device_get_attribute", s.out, 83, 0);
  if (P === 8) {  // the library for Linux has none
    assert.equal(s.i32(), 0);
    assert.equal(s.call("gpu_mem_alloc_managed", s.out, 64, 1), 801);
    return;
  }
  assert.equal(s.i32(), 1);
  const n = 1000, f = s.fn(s.load(kernelsPtx), "_Z6vecAddPfS_S_i");
  assert.equal(s.call("gpu_mem_alloc_managed", s.out, 4 * n, 3), 1);
  assert.equal(s.call("gpu_mem_alloc_managed", s.out, 0, 1), 1);
  const [a, b, c] = [1, 2, 1].map(flag => s.alloc(4 * n, "gpu_mem_alloc_managed", flag));
  // The CPU sees the block at its address, zeroed, as a GPU allocation starts.
  const host = p => new Float32Array(s.m.HEAPU8.buffer, p, n);
  assert.ok(host(c).every(v => v === 0));
  host(a).set(Float32Array.from({ length: n }, (_, i) => i));
  host(b).set(Float32Array.from({ length: n }, (_, i) => 2 * i));
  // A kernel reads what the CPU wrote, and the CPU then reads what the kernel wrote: no copy in between.
  assert.equal(s.launch(f, 4, 256, [["u64", a], ["u64", b], ["u64", c], ["s32", n]]), 0);
  assert.deepEqual(host(c), Float32Array.from({ length: n }, (_, i) => 3 * i));
  host(a).fill(5);
  assert.equal(s.launch(f, 4, 256, [["u64", a], ["u64", b], ["u64", c], ["s32", n]]), 0);
  assert.equal(host(c)[10], 25);
  // Copies and fills of managed memory agree with the CPU's bytes.
  assert.deepEqual(s.dtoh(Float32Array, a, 2), Float32Array.of(5, 5));
  assert.equal(s.htod(b + 4, Float32Array.of(7)), 0);
  assert.equal(host(b)[1], 7);
  assert.equal(host(b)[2], 4);  // the rest of the block is the CPU's, not an older copy
  s.ok("gpu_memset_bytes", c, 0, 8);
  assert.deepEqual([...host(c).slice(0, 3)], [0, 0, 9]);
  // A plain GPU array and a managed one copy into each other.
  const d = s.alloc(4 * n);
  s.ok("gpu_memcpy_device_to_device", d, a, 4 * n);
  s.ok("gpu_memcpy_device_to_device", c, d, 4);
  assert.equal(host(c)[0], 5);
  // Its attributes: managed, on device 0, and its own range.
  s.ok("gpu_pointer_get_attribute", s.out, 8, a + 16);
  assert.equal(s.i32(), 1);
  s.ok("gpu_pointer_get_attribute", s.out, 8, d);
  assert.equal(s.i32(), 0);
  s.ok("gpu_pointer_get_attribute", s.out, 9, a);
  assert.equal(s.i32(), 0);
  s.ok("gpu_mem_get_address_range", s.out, s.out + P, a + 40);
  assert.equal(s.u32(), a);
  // Freed once; then it is not an allocation.
  s.ok("gpu_mem_free", a);
  assert.equal(s.call("gpu_mem_free", a), 1);
  assert.equal(s.call("gpu_pointer_get_attribute", s.out, 8, a), 1);
  // Managed memory has 64 MiB of its own, below the address where the simulator's other memory spaces begin,
  // however much memory the CPU has taken; freed memory comes back.
  for (const p of [b, c]) s.ok("gpu_mem_free", p);
  const MiB = 1 << 20, taken = [];
  for (let k = 0; k < 8; k++) taken.push(s.alloc(8 * MiB, "gpu_mem_alloc_managed", 1));
  assert.ok(taken.every(p => p + 8 * MiB <= 0x1F880000), taken.map(p => p.toString(16)).join());
  assert.equal(s.call("gpu_mem_alloc_managed", s.out, 256, 1), 2);
  const filler = s.m._malloc(256 * MiB);  // the CPU takes far more memory
  assert.ok(filler, "the CPU's 256 MiB");
  s.ok("gpu_mem_free", taken[3]);
  assert.equal(s.alloc(8 * MiB, "gpu_mem_alloc_managed", 1), taken[3]);
  s.m._free(filler);
});

// ------------------------------------------------------- a course that compiles CUDA C (12.6)

it("T-23 start-up and load", async () => {
  const s = await newSim();
  s.ok("gpu_init", 0);
  s.ok("gpu_device_get", s.out, 0);
  s.ok("gpu_device_primary_ctx_retain", s.out + 4, s.i32());
  s.ok("gpu_ctx_set_current", s.u32(s.out + 4));
  s.ok("gpu_module_load_data", s.out, s.str(kernelsPtx));
  assert.notEqual(s.u32(), 0);
});

it("T-24 mangled lookup and widening", async () => {
  const s = await newSim();
  s.start();
  const f = s.fn(s.load(kernelsPtx), "_Z6vecAddPfS_S_i");
  assert.equal(s.call("gpu_module_get_function", s.out, s.load(kernelsPtx), s.str("vecAdd")), 500);
  const n = 1000;
  const a = Float32Array.from({ length: n }, (_, i) => i), b = Float32Array.from({ length: n }, (_, i) => 2 * i);
  const [da, db, dc] = [a, b, a].map(() => s.alloc(4 * n, "gpu_mem_alloc_v2"));
  s.htod(da, a, "gpu_memcpy_host_to_device_v2");
  s.htod(db, b, "gpu_memcpy_host_to_device_v2");
  assert.equal(s.launch(f, 4, 256, [["u64", da], ["u64", db], ["u64", dc], ["s32", n]]), 0);
  s.ok("gpu_ctx_synchronize");
  assert.deepEqual(s.dtoh(Float32Array, dc, n, "gpu_memcpy_device_to_host_v2"), Float32Array.from({ length: n }, (_, i) => 3 * i));
});

it("T-25 printf packing", async () => {
  const s = await newSim();
  s.start();
  const f = s.fn(s.load(kernelsPtx), "_Z11printValuesv");
  assert.equal(s.launch(f, 1, 32), 0);
  s.ok("gpu_ctx_synchronize");
  assert.equal(s.printfTake(), "7 3.500000 x 9\n".repeat(2));
});

it("T-26 intrinsics", async () => {
  const s = await newSim();
  s.start();
  const f = s.fn(s.load(kernelsPtx), "_Z10intrinsicsPiPKi");
  const values = Int32Array.from({ length: 256 }, (_, i) => ((i * 37) % 256) - 100);
  const input = s.alloc(4 * 256), out = s.alloc(4 * 11);
  s.htod(input, values);
  s.htod(out, Int32Array.of(0, 2147483647, -2147483648, 0, 0, 0, 0, 0, 0, 0, 0));
  assert.equal(s.launch(f, 1, 256, [["u64", out], ["u64", input]]), 0);
  const got = s.dtoh(Int32Array, out, 11);
  assert.equal(got[0], 256);
  assert.equal(got[1], Math.min(...values));
  assert.equal(got[2], Math.max(...values));
  for (let w = 0; w < 8; w++) {
    const sum = values.slice(32 * w, 32 * w + 32).reduce((x, y) => x + y, 0);
    assert.equal(got[3 + w], sum, `warp ${w}`);
  }
});

it("T-27 out-of-bounds store", async () => {
  const s = await newSim();
  s.start();
  const f = s.fn(s.load(kernelsPtx), "_Z12writePastEndPii");
  // 256 guard bytes each side of a 256-element buffer.
  const base = s.alloc(1024 + 512, "gpu_mem_alloc_v2");
  s.ok("gpu_memset_bytes_v2", base, 0xcd, 1024 + 512);
  const user = base + 256;
  assert.equal(s.launch(f, 1, 32, [["u64", user], ["s32", 256]]), 0);
  s.ok("gpu_ctx_synchronize");
  const after = s.dtoh(Uint8Array, user + 1024, 256, "gpu_memcpy_device_to_host_v2");
  assert.deepEqual([...after.slice(0, 4)], [0x78, 0x56, 0x34, 0x12]);
  assert.ok(after.slice(4).every((v) => v === 0xcd));
});

it("T-28 _v2 aliases", async () => {
  const s = await newSim();
  s.start();
  for (const name of ["gpu_mem_alloc", "gpu_mem_free", "gpu_memset_bytes", "gpu_memcpy_host_to_device", "gpu_memcpy_device_to_host"]) {
    assert.equal(typeof s.m["_" + name], "function", name);
    assert.equal(typeof s.m["_" + name + "_v2"], "function", name + "_v2");
  }
  const a = s.alloc(1000, "gpu_mem_alloc"), b = s.alloc(1000, "gpu_mem_alloc_v2");
  s.ok("gpu_memset_bytes_v2", a, 7, 1000);
  s.ok("gpu_memset_bytes", b, 9, 1000);
  s.htod(a, Uint8Array.of(1, 2), "gpu_memcpy_host_to_device_v2");
  s.htod(b, Uint8Array.of(3, 4), "gpu_memcpy_host_to_device");
  assert.deepEqual([...s.dtoh(Uint8Array, a, 3, "gpu_memcpy_device_to_host")], [1, 2, 7]);
  assert.deepEqual([...s.dtoh(Uint8Array, b, 3, "gpu_memcpy_device_to_host_v2")], [3, 4, 9]);
  s.ok("gpu_mem_free_v2", a);
  s.ok("gpu_mem_free", b);
  assert.equal(s.call("gpu_mem_free", a), 1);
  assert.equal(s.memInfo().free, POOL);
});

it("T-29 shared-memory limit", async () => {
  const s = await newSim();
  s.start();
  const ptx = ptxHeader + `
.shared .align 4 .b8 tile[1024];
` + storeKernel("k", "ld.shared.u32 %r1, [tile];\n  st.global.u32 [%rd2], %r1;");
  const f = s.fn(s.load(ptx), "k");
  s.ok("gpu_func_get_attribute", s.out, 1, f);
  assert.equal(s.i32(), 1024);
  const out = s.alloc(4);
  assert.equal(s.launch(f, 1, 1, [["u64", out]], 49152), 701);
  assert.equal(s.launch(f, 1, 1, [["u64", out]], 49152 - 1024), 0);
});

it("T-30 timed launches", async () => {
  const s = await newSim();
  s.start();
  const take = () => JSON.parse(s.m.UTF8ToString(s.call("gpgpusim_timing_take")));
  assert.equal(s.call("gpgpusim_timing_mode", 2, 0), 1);
  // Each thread writes its index plus one; 100 registers declared, a few used.
  const ptx = ptxHeader + `
.visible .func nothing()
{
  ret;
}
.visible .entry wide(.param .u64 out_param)
{
  .reg .b64 %rd<4>;
  .reg .b32 %r<100>;
  ld.param.u64 %rd1, [out_param];
  cvta.to.global.u64 %rd1, %rd1;
  mov.u32 %r1, %tid.x;
  add.u32 %r2, %r1, 1;
  mul.wide.u32 %rd2, %r1, 4;
  add.s64 %rd3, %rd1, %rd2;
  st.global.u32 [%rd3], %r2;
  ret;
}
.visible .entry calls(.param .u64 out_param)
{
  .reg .b64 %rd<4>;
  .reg .b32 %r<100>;
  ld.param.u64 %rd1, [out_param];
  cvta.to.global.u64 %rd1, %rd1;
  call nothing;
  mov.u32 %r1, 1;
  st.global.u32 [%rd1], %r1;
  ret;
}
.visible .entry spin(.param .u64 out_param)
{
  .reg .b32 %r<4>;
  .reg .pred %p<2>;
  mov.u32 %r1, 0;
again:
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p1, %r1, 100000;
  @%p1 bra again;
  ret;
}
`;
  const m = s.load(ptx);
  const wide = s.fn(m, "wide"), calls = s.fn(m, "calls"), spin = s.fn(m, "spin");
  const out = s.alloc(4096);
  // Off by default: a launch adds nothing to the report.
  assert.equal(s.launch(wide, 1, 1024, [["u64", out]]), 0);
  const functional = [...s.dtoh(Uint32Array, out, 1024)];
  assert.deepEqual(take(), []);
  s.htod(out, new Uint32Array(1024));
  s.ok("gpgpusim_timing_mode", 1, 0);
  assert.equal(s.launch(wide, 1, 1024, [["u64", out]]), 0);
  assert.deepEqual([...s.dtoh(Uint32Array, out, 1024)], functional);
  assert.equal(functional[1023], 1024);
  const [timed] = take();
  assert.equal(timed.kernel, "wide");
  assert.deepEqual([timed.finished, timed.stopped], [true, false]);
  assert.ok(timed.cycles > 0);
  assert.ok(timed.registers < 100, `registers ${timed.registers}`);
  assert.ok(timed.blocksPerSM >= 1);
  assert.equal(timed.threadInstructions, 1024 * 8);
  assert.deepEqual(take(), []);
  // A call hides the callee's registers: the declared count stays.
  assert.equal(s.launch(calls, 1, 32, [["u64", out]]), 0);
  assert.equal(take()[0].registers, 100 + 4);  // as O-15 counts them
  // A guarded definition may not happen, so the old value stays alive: at the
  // add, 7 in %r2 next to %r1, %r3 and the 64-bit address (5; 4 without it).
  const guarded = s.fn(s.load(ptxHeader + `
.visible .entry guarded(.param .u64 out_param)
{
  .reg .pred %p<2>;
  .reg .b64 %rd<2>;
  .reg .b32 %r<4>;
  ld.param.u64 %rd1, [out_param];
  cvta.to.global.u64 %rd1, %rd1;
  mov.u32 %r2, 7;
  mov.u32 %r1, %tid.x;
  add.u32 %r3, %r1, 1;
  setp.eq.u32 %p1, %r3, 1;
  @%p1 mov.u32 %r2, 5;
  st.global.u32 [%rd1], %r2;
  ret;
}
`), "guarded");
  assert.equal(s.launch(guarded, 1, 32, [["u64", out]]), 0);
  assert.equal(take()[0].registers, 5);
  // Stopped at the limit: 719, and every later timed launch too.
  s.ok("gpgpusim_timing_mode", 1, 100);
  assert.equal(s.launch(spin, 1, 32, [["u64", out]]), 719);
  const [stopped] = take();
  assert.deepEqual([stopped.finished, stopped.stopped], [false, true]);
  assert.equal(s.launch(wide, 1, 32, [["u64", out]]), 719);
  // The model still holds the stopped launch: a cooperative launch and a
  // functional one are refused too.
  assert.equal(s.launch(wide, 1, 32, [["u64", out]], 0, "gpu_launch_cooperative_kernel"), 719);
  s.ok("gpgpusim_timing_mode", 0, 0);
  assert.equal(s.launch(wide, 1, 32, [["u64", out]]), 719);
});

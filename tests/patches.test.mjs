// SPDX-License-Identifier: MIT
// Tests of GPGPU-Sim patches 0001-0013, 0017, 0018, 0020-0023 that run through the
// driver: the standalone module cuda-sim.js/.wasm, as tests/driver.test.mjs
// does. They are the "suggested new tests" of docs/clean-room/patches-spec.md
// that need a kernel (tests/sim-units.test.mjs holds the ones that call the
// simulator directly) and the acceptance tests of
// docs/clean-room/patch-0017-spec.md and docs/clean-room/patch-0018-spec.md.
//
//   GPGPUSIM_ARTIFACTS=DIR node --test tests/patches.test.mjs
//
// DIR holds cuda-sim.js and cuda-sim.wasm (default: build/gpgpu-sim/out, where
// runtime/build.sh gpgpu-sim puts them). Each test
// names the patch it checks; PATCHES_TEST_ONLY=0011 runs one patch's tests.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { test } from "node:test";

const dir = resolve(process.env.GPGPUSIM_ARTIFACTS ?? new URL("../build/gpgpu-sim/out", import.meta.url).pathname);
const present = existsSync(resolve(dir, "cuda-sim.js"));
// On a server (CI) nothing may be skipped because the build is missing.
if (process.env.CI && !present) throw Error(`no cuda-sim.js in ${dir}`);

// Bytes of a pointer in the simulator: 4 in WebAssembly, 8 in the library for Linux (tests/linux/run.sh).
const P = Number(process.env.GPGPUSIM_POINTER ?? 4);
let factory, wasmModule;
async function newSim() {
  if (!factory) {
    factory = createRequire(import.meta.url)(resolve(dir, "cuda-sim.js"));
    wasmModule = await WebAssembly.compile(readFileSync(resolve(dir, "cuda-sim.wasm")));
  }
  const chatter = [];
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
  const s = new Sim(m, chatter);
  s.ok("gpu_init", 0);
  s.ok("gpu_device_primary_ctx_retain", s.out, 0);
  s.ok("gpu_ctx_set_current", s.u32());
  return s;
}

class Sim {
  constructor(m, chatter) {
    this.m = m;
    this.chatter = chatter;
    this.out = m._malloc(64);
  }
  view() { return new DataView(this.m.HEAPU8.buffer); }
  u32(p = this.out) { return this.view().getUint32(p, true); }
  str(text) {
    const data = new TextEncoder().encode(text + "\0");
    const p = this.m._malloc(data.length);
    this.m.HEAPU8.set(data, p);
    return p;
  }
  call(name, ...args) { return this.m["_" + name](...args); }
  ok(name, ...args) {
    const r = this.call(name, ...args);
    assert.equal(r, 0, `${name} returned ${r}`);
  }
  load(ptx) { this.ok("gpu_module_load_data", this.out, this.str(ptx)); return this.u32(); }
  fn(module, name) { this.ok("gpu_module_get_function", this.out, module, this.str(name)); return this.u32(); }
  alloc(bytes) { this.ok("gpu_mem_alloc", this.out, bytes); return this.u32(); }
  htod(dptr, typed) {
    const bytes = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
    const p = this.m._malloc(bytes.length);
    this.m.HEAPU8.set(bytes, p);
    this.ok("gpu_memcpy_host_to_device", dptr, p, bytes.length);
    this.m._free(p);
  }
  dtoh(Type, dptr, count) {
    const n = count * Type.BYTES_PER_ELEMENT, p = this.m._malloc(n);
    this.ok("gpu_memcpy_device_to_host", p, dptr, n);
    const result = new Type(this.m.HEAPU8.slice(p, p + n).buffer);
    this.m._free(p);
    return result;
  }
  // Each argument in its own 8-byte slot, pointed to from a table.
  params(args) {
    const slots = this.m._malloc((8 + P) * args.length + 8), table = slots + 8 * args.length;
    args.forEach(([kind, value], k) => {
      const at = slots + 8 * k, v = this.view();
      if (kind === "u64") v.setBigUint64(at, BigInt(value), true);
      else v.setUint32(at, value, true);
      v.setUint32(table + P * k, at, true);
      if (P === 8) v.setUint32(table + P * k + 4, 0, true);
    });
    return table;
  }
  launch(f, grid, block, args = [], { shared = 0, cooperative = false } = {}) {
    const table = args.length ? this.params(args) : 0;
    if (cooperative) return this.call("gpu_launch_cooperative_kernel", f, grid, 1, 1, block, 1, 1, shared, 0, table);
    return this.call("gpu_launch_kernel", f, grid, 1, 1, block, 1, 1, shared, 0, table, 0);
  }
  printfTake() { return this.m.UTF8ToString(this.call("gpgpusim_printf_take")); }
}

const only = process.env.PATCHES_TEST_ONLY;
const it = (patch, name, body) => test(`${patch} ${name}`, {
  skip: (!present && `no cuda-sim.js in ${dir}`) || (only && only !== patch && "not selected"),
}, body);

const header = ".version 7.0\n.target sm_70\n.address_size 64\n";
// PTX byte-array initialiser for a NUL-terminated string.
const bytes = (text) => [...new TextEncoder().encode(text), 0].join(", ");
const byteLength = (text) => new TextEncoder().encode(text).length + 1;

// One thread; out_param points at the output buffer (%rd2, global).
const single = (name, body, regs = "") => header + `
.visible .entry ${name}(.param .u64 out_param)
{
  .reg .b64 %rd<8>;
  .reg .b32 %r<8>;
  .reg .b16 %rs<4>;
  .reg .f32 %f<8>;
  .reg .f64 %fd<8>;
  .reg .pred %p<4>;
  ${regs}
  ld.param.u64 %rd1, [out_param];
  cvta.to.global.u64 %rd2, %rd1;
  ${body}
  ret;
}
`;

async function runSingle(ptx, name, outBytes = 64, extra = []) {
  const s = await newSim();
  const f = s.fn(s.load(ptx), name);
  const out = s.alloc(outBytes);
  s.htod(out, new Uint8Array(outBytes));
  assert.equal(s.launch(f, 1, 1, [["u64", out], ...extra]), 0);
  return { s, out };
}

// ---------------------------------------------------------------- 0005

it("0005", "an aborting load prints no crash banner", async () => {
  const s = await newSim();
  assert.throws(() => s.call("gpu_module_load_data", s.out, s.str(header + ".visible .entry broken( {\n")));
  const text = s.chatter.join("\n");
  assert.match(text, /parser error/);
  assert.doesNotMatch(text, /=== CRASH|Backtrace:/);
});

// ---------------------------------------------------------------- 0006

it("0006", ".common linkage", async () => {
  const ptx = header + ".common .global .align 4 .u32 g;\n" + single("common_k", `
  mov.u32 %r1, 5;
  st.global.u32 [g], %r1;
  ld.global.u32 %r2, [g];
  st.global.u32 [%rd2], %r2;`).slice(header.length);
  const { s, out } = await runSingle(ptx, "common_k");
  assert.equal(s.dtoh(Uint32Array, out, 1)[0], 5);
});

it("0006", "hexadecimal double literals", async () => {
  const { s, out } = await runSingle(single("dlit", `
  mov.f64 %fd1, 0d400C000000000000;
  st.global.f64 [%rd2], %fd1;
  mov.f64 %fd2, 0dBFF0000000000000;
  st.global.f64 [%rd2+8], %fd2;
  mov.f64 %fd3, 0d7FF8000000000000;
  st.global.f64 [%rd2+16], %fd3;`), "dlit");
  const [a, b, c] = s.dtoh(Float64Array, out, 3);
  assert.equal(a, 3.5);
  assert.equal(b, -1);
  assert.ok(Number.isNaN(c));
});

it("0006", "copysign", async () => {
  const { s, out } = await runSingle(single("cs", `
  mov.f32 %f1, 0f80000000;
  mov.f32 %f2, 0f40200000;
  copysign.f32 %f3, %f1, %f2;
  st.global.f32 [%rd2], %f3;
  mov.f32 %f4, 0f3F800000;
  mov.f32 %f5, 0fC0400000;
  copysign.f32 %f6, %f4, %f5;
  st.global.f32 [%rd2+4], %f6;
  mov.f64 %fd1, 0dBFF0000000000000;
  mov.f64 %fd2, 0d0000000000000000;
  copysign.f64 %fd3, %fd1, %fd2;
  st.global.f64 [%rd2+8], %fd3;`), "cs");
  const f = s.dtoh(Float32Array, out, 2), d = s.dtoh(Float64Array, out, 2);
  assert.ok(Object.is(f[0], -2.5));
  assert.ok(Object.is(f[1], 3));
  assert.ok(Object.is(d[1], -0));
});

it("0006", "%dynamic_smem_size", async () => {
  const s = await newSim();
  const f = s.fn(s.load(single("dyn", `
  mov.u32 %r1, %dynamic_smem_size;
  st.global.u32 [%rd2], %r1;`)), "dyn");
  for (const shared of [0, 256]) {
    const out = s.alloc(4);
    assert.equal(s.launch(f, 1, 1, [["u64", out]], { shared }), 0);
    assert.equal(s.dtoh(Uint32Array, out, 1)[0], shared);
  }
});

// ---------------------------------------------------------------- 0008

// Numba's print packing, two threads (as T-9).
const printPtx = header + `
.extern .func (.param .b32 func_retval0) vprintf(.param .b64 vprintf_param_0, .param .b64 vprintf_param_1);
.global .align 1 .b8 fmt[${byteLength("%lld\n")}] = {${bytes("%lld\n")}};
.visible .entry show()
{
  .local .align 8 .b8 depot[8];
  .reg .b32 %r<4>;
  .reg .b64 %rd<12>;
  mov.u64 %rd1, depot;
  cvta.local.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  cvt.u64.u32 %rd3, %r1;
  st.local.u64 [%rd1], %rd3;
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

it("0008", "no PDOM chatter per vprintf call", async () => {
  const s = await newSim();
  const f = s.fn(s.load(printPtx), "show");
  assert.equal(s.launch(f, 1, 2), 0);
  assert.equal(s.printfTake(), "0\n1\n");
  const lines = s.chatter;
  assert.equal(lines.filter((l) => l.includes("PDOM analysis already done for vprintf")).length, 0);
  assert.equal(lines.filter((l) => l.includes("finding reconvergence points for 'vprintf'")).length, 1);
});

// ---------------------------------------------------------------- 0009

const cgDecls = `
.extern .func (.param .b64 func_retval0) cudaCGGetIntrinsicHandle(.param .b32 p0);
.extern .func (.param .b32 func_retval0) cudaCGSynchronize(.param .b64 p0, .param .b32 p1);
`;
// Grid sync; the result of cudaCGSynchronize goes to %r<result>.
const gridSync = (result) => `
  {
  .param .b32 param0;
  st.param.b32 [param0], 4;
  .param .b64 retval0;
  call.uni (retval0), cudaCGGetIntrinsicHandle, (param0);
  ld.param.b64 %rd20, [retval0];
  }
  {
  .param .b64 param0;
  st.param.b64 [param0], %rd20;
  .param .b32 param1;
  st.param.b32 [param1], 0;
  .param .b32 retval0;
  call.uni (retval0), cudaCGSynchronize, (param0, param1);
  ld.param.b32 %r${result}, [retval0];
  }`;

// Common prologue: %rd2 marks, %rd4 out, %r1 n, %r2 ctaid, %r3 ntid,
// %r4 tid, %r5 global index, %rd5 its byte offset, %rd6 &marks[index].
const coopKernel = (name, body, extra = "") => header + cgDecls + extra + `
.visible .entry ${name}(.param .u64 marks_param, .param .u64 out_param, .param .u32 n_param)
{
  .reg .b64 %rd<24>;
  .reg .b32 %r<24>;
  .reg .pred %p<4>;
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
  add.s64 %rd10, %rd4, %rd5;
  ${body}
  ret;
}
`;

// Reads marks[(index + ntid) mod n] into %r10.
const readNextBlock = `
  add.s32 %r8, %r5, %r3;
  rem.u32 %r9, %r8, %r1;
  mul.wide.u32 %rd8, %r9, 4;
  add.s64 %rd9, %rd2, %rd8;
  ld.global.u32 %r10, [%rd9];`;

async function coop(ptx, name, grid, block, cooperative = true) {
  const s = await newSim();
  const f = s.fn(s.load(ptx), name);
  const n = grid * block, marks = s.alloc(4 * n), out = s.alloc(4 * n);
  s.htod(marks, new Uint32Array(n));
  s.htod(out, new Uint32Array(n));
  assert.equal(s.launch(f, grid, block, [["u64", marks], ["u64", out], ["u32", n]], { cooperative }), 0);
  return { s, n, marks: s.dtoh(Uint32Array, marks, n), out: s.dtoh(Uint32Array, out, n) };
}

// Reads marks[((index + ntid) mod n) xor 1] into %r10: the next block's
// thread on the other branch of an odd/even divergence.
const readNextBlockOtherLane = readNextBlock.replace("mul.wide.u32 %rd8, %r9, 4;",
  "xor.b32 %r9, %r9, 1;\n  mul.wide.u32 %rd8, %r9, 4;");

it("0009", "divergent sync", async () => {
  // Odd and even lanes sync at different call sites, then read a mark the
  // other branch wrote in the next block.
  const ptx = coopKernel("divergent", `
  add.s32 %r6, %r5, 1;
  and.b32 %r7, %r4, 1;
  setp.eq.u32 %p1, %r7, 0;
  @%p1 bra EVEN;
  st.global.u32 [%rd6], %r6;
  ${gridSync(11)}
  ${readNextBlockOtherLane}
  bra.uni DONE;
EVEN:
  st.global.u32 [%rd6], %r6;
  ${gridSync(12)}
  ${readNextBlockOtherLane}
DONE:
  st.global.u32 [%rd10], %r10;`);
  const { n, out } = await coop(ptx, "divergent", 4, 32);
  assert.deepEqual(out, Uint32Array.from({ length: n }, (_, i) => (((i + 32) % n) ^ 1) + 1));
});

it("0009", "separate shared memory per block", async () => {
  const ptx = coopKernel("shared_k", `
  setp.ne.u32 %p1, %r4, 0;
  @%p1 bra WAIT;
  st.shared.u32 [word], %r2;
WAIT:
  bar.sync 0;
  ${gridSync(11)}
  ld.shared.u32 %r12, [word];
  st.global.u32 [%rd10], %r12;`, ".shared .align 4 .u32 word;\n");
  const { n, out } = await coop(ptx, "shared_k", 8, 64);
  assert.deepEqual(out, Uint32Array.from({ length: n }, (_, i) => Math.floor(i / 64)));
});

it("0009", "early exit before the sync", async () => {
  // Odd blocks return before syncing; even blocks read the next even block.
  const ptx = coopKernel("early", `
  and.b32 %r7, %r2, 1;
  setp.ne.u32 %p1, %r7, 0;
  @%p1 bra EXIT;
  add.s32 %r6, %r5, 1;
  st.global.u32 [%rd6], %r6;
  ${gridSync(11)}
  shl.b32 %r13, %r3, 1;
  add.s32 %r8, %r5, %r13;
  rem.u32 %r9, %r8, %r1;
  mul.wide.u32 %rd8, %r9, 4;
  add.s64 %rd9, %rd2, %rd8;
  ld.global.u32 %r10, [%rd9];
  st.global.u32 [%rd10], %r10;
EXIT:`);
  const { n, out } = await coop(ptx, "early", 4, 32);
  const want = Uint32Array.from({ length: n }, (_, i) =>
    Math.floor(i / 32) % 2 ? 0 : ((i + 64) % n) + 1);
  assert.deepEqual(out, want);
});

it("0009", "intrinsic results, cooperative or not", async () => {
  // out[i] = handle (low word), marks[i] = the sync's result + 7.
  const ptx = coopKernel("results", `
  ${gridSync(11)}
  cvt.u32.u64 %r12, %rd20;
  st.global.u32 [%rd10], %r12;
  add.s32 %r13, %r11, 7;
  st.global.u32 [%rd6], %r13;`);
  for (const cooperative of [false, true]) {
    const { out, marks } = await coop(ptx, "results", 1, 32, cooperative);
    assert.ok(out.every((v) => v !== 0), "non-zero handle");
    assert.ok(marks.every((v) => v === 7), "cudaCGSynchronize returns 0");
  }
});

// ---------------------------------------------------------------- 0010

// A Clang-style vprintf call: the arguments packed naturally in a local
// buffer by 'stores', the format in 'space' (global or const).
const printfKernel = (name, format, stores, depot, { space = "global", extra = "" } = {}) => header + `
.extern .func (.param .b32 func_retval0) vprintf(.param .b64 vprintf_param_0, .param .b64 vprintf_param_1);
.${space} .align 1 .b8 fmt[${byteLength(format)}] = {${bytes(format)}};
${extra}
.visible .entry ${name}()
{
  .local .align 8 .b8 depot[${depot}];
  .reg .b32 %r<4>;
  .reg .b64 %rd<12>;
  .reg .f64 %fd<4>;
  mov.u64 %rd1, depot;
  cvta.local.u64 %rd2, %rd1;
  ${stores}
  mov.u64 %rd7, fmt;
  cvta.${space}.u64 %rd8, %rd7;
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

async function printed(ptx, name) {
  const s = await newSim();
  const f = s.fn(s.load(ptx), name);
  assert.equal(s.launch(f, 1, 1), 0);
  return s.printfTake();
}

const storeInt = (offset, value) => `mov.u32 %r1, ${value};\n  st.local.u32 [%rd1+${offset}], %r1;`;
const storeDouble = (offset, hex) => `mov.f64 %fd1, 0d${hex};\n  st.local.f64 [%rd1+${offset}], %fd1;`;
const f64hex = (x) => {
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x);
  return v.getBigUint64(0).toString(16).toUpperCase().padStart(16, "0");
};

it("0010", "conversion table", async () => {
  const format = "[%5d|%-5d|%05.1f|%x|%X|%o|%c|%%|%e|%g|%10s|%.2s|%hd|%q]";
  const stores = [
    storeInt(0, 42), storeInt(4, 42), storeDouble(8, f64hex(3.14159)),
    storeInt(16, 255), storeInt(20, 255), storeInt(24, 8), storeInt(28, 65),
    storeDouble(32, f64hex(1234.5)), storeDouble(40, f64hex(0.0001)),
    "mov.u64 %rd3, abc;\n  cvta.global.u64 %rd4, %rd3;\n  st.local.u64 [%rd1+48], %rd4;",
    "mov.u64 %rd5, xyz;\n  cvta.global.u64 %rd6, %rd5;\n  st.local.u64 [%rd1+56], %rd6;",
    storeInt(64, 70000),
  ].join("\n  ");
  const extra = `.global .align 1 .b8 abc[4] = {${bytes("abc")}};\n.global .align 1 .b8 xyz[4] = {${bytes("xyz")}};`;
  assert.equal(await printed(printfKernel("table", format, stores, 72, { extra }), "table"),
    "[   42|42   |003.1|ff|FF|10|A|%|1.234500e+03|0.0001|       abc|xy|70000|%q]");
});

it("0010", "fewer arguments than conversions", async () => {
  assert.equal(await printed(printfKernel("few", "%d %d", storeInt(0, 5), 8), "few"), "5 0");
});

it("0010", "format string in .const (cvta.const)", async () => {
  assert.equal(await printed(printfKernel("cfmt", "const %d\n", storeInt(0, 3), 8, { space: "const" }), "cfmt"),
    "const 3\n");
});

it("0010", "%p", async () => {
  const stores = "mov.u64 %rd3, 16;\n  st.local.u64 [%rd1], %rd3;";
  assert.equal(await printed(printfKernel("ptr", "%p", stores, 8), "ptr"), "0x10");
});

// ---------------------------------------------------------------- 0011

it("0011", "neg.f32 and neg.f64 flip the sign bit", async () => {
  const { s, out } = await runSingle(single("negk", `
  mov.f32 %f1, 0f00000000;
  neg.f32 %f2, %f1;
  st.global.f32 [%rd2], %f2;
  mov.f32 %f3, 0f80000000;
  neg.f32 %f4, %f3;
  st.global.f32 [%rd2+4], %f4;
  mov.f32 %f5, 0f3FC00000;
  neg.f32 %f6, %f5;
  st.global.f32 [%rd2+8], %f6;
  mov.f64 %fd1, 0d0000000000000000;
  neg.f64 %fd2, %fd1;
  st.global.f64 [%rd2+16], %fd2;`), "negk");
  const w = s.dtoh(Uint32Array, out, 6);
  assert.deepEqual([...w.slice(0, 3)].map((x) => x.toString(16)), ["80000000", "0", "bfc00000"]);
  assert.deepEqual([w[4], w[5]], [0, 0x80000000]);
});

it("0011", "setp.eq/ne on .b32 and .b16 ignore the upper storage bits", async () => {
  const s = await newSim();
  const f = s.fn(s.load(header + `
.visible .entry setpk(.param .u64 out_param, .param .u64 in_param)
{
  .reg .b64 %rd<8>;
  .reg .b32 %r<12>;
  .reg .b16 %rs<4>;
  .reg .pred %p<4>;
  ld.param.u64 %rd1, [out_param];
  cvta.to.global.u64 %rd2, %rd1;
  ld.param.u64 %rd3, [in_param];
  cvta.to.global.u64 %rd4, %rd3;
  mov.b32 %r1, -1;
  ld.global.u32 %r2, [%rd4];
  setp.eq.b32 %p1, %r1, %r2;
  selp.u32 %r3, 1, 0, %p1;
  st.global.u32 [%rd2], %r3;
  setp.ne.b32 %p2, %r1, %r2;
  selp.u32 %r4, 1, 0, %p2;
  st.global.u32 [%rd2+4], %r4;
  mov.b16 %rs1, -1;
  ld.global.u16 %rs2, [%rd4];
  setp.eq.b16 %p3, %rs1, %rs2;
  selp.u32 %r5, 1, 0, %p3;
  st.global.u32 [%rd2+8], %r5;
  ret;
}
`), "setpk");
  const out = s.alloc(16), input = s.alloc(4);
  s.htod(input, Uint32Array.of(0xffffffff));
  assert.equal(s.launch(f, 1, 1, [["u64", out], ["u64", input]]), 0);
  assert.deepEqual([...s.dtoh(Uint32Array, out, 3)], [1, 0, 1]);
});

// ---------------------------------------------------------------- 0012

it("0012", "repeated .param device-function calls", async () => {
  const s = await newSim();
  const f = s.fn(s.load(header + `
.func (.param .b32 r) add2(.param .b32 a, .param .b32 b)
{
  .reg .b32 %r<4>;
  ld.param.b32 %r1, [a];
  ld.param.b32 %r2, [b];
  add.s32 %r3, %r1, %r2;
  st.param.b32 [r], %r3;
  ret;
}
.visible .entry callk(.param .u64 out_param)
{
  .reg .b64 %rd<8>;
  .reg .b32 %r<8>;
  ld.param.u64 %rd1, [out_param];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  mul.wide.u32 %rd3, %r1, 4;
  add.s64 %rd4, %rd2, %rd3;
  {
  .param .b32 p0;
  st.param.b32 [p0], 2;
  .param .b32 p1;
  st.param.b32 [p1], 40;
  .param .b32 rv;
  call.uni (rv), add2, (p0, p1);
  ld.param.b32 %r2, [rv];
  }
  st.global.u32 [%rd4], %r2;
  ret;
}
`), "callk");
  const out = s.alloc(4 * 64);
  for (let i = 0; i < 100; i++) {
    s.htod(out, new Uint32Array(64));
    assert.equal(s.launch(f, 1, 64, [["u64", out]]), 0);
    assert.ok(s.dtoh(Uint32Array, out, 64).every((v) => v === 42), `launch ${i}`);
  }
  assert.doesNotMatch(s.chatter.join("\n"), /double free|free\(\): invalid|heap corruption|Aborted/i);
});

// ---------------------------------------------------------------- 0017
// wmma.mma with FP16 A and B fragments (docs/clean-room/patch-0017-spec.md).
// Every value below is a small integer (or 0.5), so every product and partial
// sum is exact in FP32 and in FP16, whatever the summation order, and the
// results are compared bit for bit with a CPU reference.

// IEEE binary16 bits of x; x must be zero or a normal binary16 value.
function halfBits(x) {
  const sign = x < 0 || Object.is(x, -0) ? 0x8000 : 0;
  const a = Math.abs(x);
  if (a === 0) return sign;
  const e = Math.floor(Math.log2(a));
  const mantissa = a / 2 ** e - 1;
  assert.ok(e >= -14 && e <= 15 && Number.isInteger(mantissa * 1024), `${x} is not exact in binary16`);
  return sign | ((e + 15) << 10) | (mantissa * 1024);
}

const square = (f) => Array.from({ length: 16 }, (_, i) => Array.from({ length: 16 }, (_, j) => f(i, j)));
const intA = square((i, k) => ((3 * i + k) % 7) - 3);
const intB = square((k, j) => ((2 * k + 3 * j) % 5) - 2);
const zeroC = square(() => 0);
const diagC = square((i, j) => i - j);

// The kernel as LLVM 23.1.0's NVPTX back end emits it for fill_fragment,
// two load_matrix_sync, mma_sync and store_matrix_sync (spec section 1):
// parameters A, B, D; C is zero, held in .b32 registers.
const llvmTile = `.version 6.0
.target sm_70
.address_size 64
.visible .entry _Z4tilePKDF16_S0_Pf(
	.param .u64 .ptr .align 1 _Z4tilePKDF16_S0_Pf_param_0,
	.param .u64 .ptr .align 1 _Z4tilePKDF16_S0_Pf_param_1,
	.param .u64 .ptr .align 1 _Z4tilePKDF16_S0_Pf_param_2
)
{
	.local .align 4 .b8 	__local_depot0[32];
	.reg .b64 	%SP;
	.reg .b64 	%SPL;
	.reg .pred 	%p<2>;
	.reg .b32 	%r<34>;
	.reg .b64 	%rd<7>;
	mov.b64 	%SPL, __local_depot0;
	ld.param.b64 	%rd5, [_Z4tilePKDF16_S0_Pf_param_2];
	ld.param.b64 	%rd4, [_Z4tilePKDF16_S0_Pf_param_1];
	ld.param.b64 	%rd3, [_Z4tilePKDF16_S0_Pf_param_0];
	add.u64 	%rd1, %SPL, 0;
	mov.b64 	%rd6, 0;
$L__BB0_1:
	.pragma "nounroll";
	add.s64 	%rd2, %rd1, %rd6;
	st.local.b32 	[%rd2], 0;
	add.s64 	%rd6, %rd6, 4;
	setp.ne.b64 	%p1, %rd6, 32;
	@%p1 bra 	$L__BB0_1;
	mov.b32 	%r1, 16;
	wmma.load.a.sync.aligned.row.m16n16k16.global.f16 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%rd3], %r1;
	wmma.load.b.sync.aligned.row.m16n16k16.global.f16 {%r10,%r11,%r12,%r13,%r14,%r15,%r16,%r17}, [%rd4], %r1;
	ld.local.b32 	%r18, [%rd1];
	ld.local.b32 	%r19, [%rd1+4];
	ld.local.b32 	%r20, [%rd1+8];
	ld.local.b32 	%r21, [%rd1+12];
	ld.local.b32 	%r22, [%rd1+16];
	ld.local.b32 	%r23, [%rd1+20];
	ld.local.b32 	%r24, [%rd1+24];
	ld.local.b32 	%r25, [%rd1+28];
	wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32 {%r26,%r27,%r28,%r29,%r30,%r31,%r32,%r33}, {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, {%r10,%r11,%r12,%r13,%r14,%r15,%r16,%r17}, {%r18,%r19,%r20,%r21,%r22,%r23,%r24,%r25};
	wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%rd5], {%r26,%r27,%r28,%r29,%r30,%r31,%r32,%r33}, %r1;
	ret;
}
`;

const fragment = (first, count) => `{${Array.from({ length: count }, (_, k) => `%r${first + k}`).join(", ")}}`;
const accRegs = (type) => (type === "f32" ? 8 : 4);

// D = A x B + C (and, with chain, D = A x B + D once more, feeding the first
// result back as the accumulator), all four matrices with leading dimension
// ldm; C is loaded and D stored row-major.
function wmmaKernel({ alay, blay, dtype, ctype, ldm, chain }) {
  const a = fragment(2, 8), b = fragment(10, 8), c = fragment(18, accRegs(ctype));
  const d = fragment(26, accRegs(dtype)), d2 = fragment(34, accRegs(dtype));
  return header + `
.visible .entry wmmak(.param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u64 pd)
{
  .reg .b64 %rd<5>;
  .reg .b32 %r<48>;
  ld.param.u64 %rd1, [pa];
  ld.param.u64 %rd2, [pb];
  ld.param.u64 %rd3, [pc];
  ld.param.u64 %rd4, [pd];
  mov.b32 %r1, ${ldm};
  wmma.load.a.sync.aligned.${alay}.m16n16k16.global.f16 ${a}, [%rd1], %r1;
  wmma.load.b.sync.aligned.${blay}.m16n16k16.global.f16 ${b}, [%rd2], %r1;
  wmma.load.c.sync.aligned.row.m16n16k16.global.${ctype} ${c}, [%rd3], %r1;
  wmma.mma.sync.aligned.${alay}.${blay}.m16n16k16.${dtype}.${ctype} ${d}, ${a}, ${b}, ${c};
  ${chain ? `wmma.mma.sync.aligned.${alay}.${blay}.m16n16k16.${dtype}.${dtype} ${d2}, ${a}, ${b}, ${d};` : ""}
  wmma.store.d.sync.aligned.row.m16n16k16.global.${dtype} [%rd4], ${chain ? d2 : d}, %r1;
  ret;
}
`;
}

// Lays out a 16x16 matrix in a 16 x ldm buffer (row: m[r][c] at r*ldm + c;
// col: at r + c*ldm); the unused elements hold pad.
function layOut(m, layout, ldm, Type, encode, pad) {
  const buffer = new Type(16 * ldm).fill(encode(pad));
  for (let r = 0; r < 16; r++) {
    for (let c = 0; c < 16; c++) buffer[layout === "row" ? r * ldm + c : r + c * ldm] = encode(m[r][c]);
  }
  return buffer;
}

async function runWmma(A, B, C, { alay = "row", blay = "row", dtype = "f32", ctype = "f32", ldm = 16, pad = 0, chain = false } = {}) {
  const s = await newSim();
  const f = s.fn(s.load(wmmaKernel({ alay, blay, dtype, ctype, ldm, chain })), "wmmak");
  const half = (m, layout) => layOut(m, layout, ldm, Uint16Array, halfBits, pad);
  const acc = (type, m) => (type === "f32"
    ? layOut(m, "row", ldm, Float32Array, (x) => x, pad)
    : layOut(m, "row", ldm, Uint16Array, halfBits, pad));
  const inputs = [half(A, alay), half(B, blay), acc(ctype, C)];
  const sentinel = dtype === "f32" ? new Uint32Array(16 * ldm).fill(0xdeadbeef) : new Uint16Array(16 * ldm).fill(0xbeef);
  const ptrs = [...inputs, sentinel].map((data) => {
    const p = s.alloc(data.byteLength);
    s.htod(p, data);
    return p;
  });
  assert.equal(s.launch(f, 1, 32, ptrs.map((p) => ["u64", p])), 0);
  const raw = s.dtoh(sentinel.constructor, ptrs[3], 16 * ldm);
  // The padding of D must be untouched.
  for (let r = 0; r < 16; r++) {
    for (let c = 16; c < ldm; c++) assert.equal(raw[r * ldm + c], sentinel[0], `D padding at ${r},${c} was written`);
  }
  // Expected D, exact: products and sums of small integers.
  const expected = square((i, j) => {
    let sum = 0;
    for (let k = 0; k < 16; k++) sum += A[i][k] * B[k][j];
    return (chain ? 2 * sum : sum) + C[i][j];
  });
  const got = [], want = [];
  for (let i = 0; i < 16; i++) {
    for (let j = 0; j < 16; j++) {
      got.push(raw[i * ldm + j]);
      want.push(dtype === "f32" ? new Uint32Array(Float32Array.of(expected[i][j]).buffer)[0] : halfBits(expected[i][j]));
    }
  }
  const show = (bits) => (dtype === "f32" ? new Float32Array(Uint32Array.of(bits).buffer)[0] : bits.toString(16));
  const wrong = got.findIndex((v, n) => v !== want[n]);
  assert.equal(wrong, -1, wrong < 0 ? "" :
    `D[${Math.floor(wrong / 16)}][${wrong % 16}] = ${show(got[wrong])}, expected ${show(want[wrong])}`);
}

it("0017", "the LLVM tile kernel: all-a times all-ones gives 16a", async () => {
  const s = await newSim();
  const f = s.fn(s.load(llvmTile), "_Z4tilePKDF16_S0_Pf");
  for (const a of [0, 1, 2, 3, 0.5, -1]) {
    const pa = s.alloc(512), pb = s.alloc(512), pd = s.alloc(1024);
    s.htod(pa, new Uint16Array(256).fill(halfBits(a)));
    s.htod(pb, new Uint16Array(256).fill(halfBits(1)));
    s.htod(pd, new Float32Array(256).fill(-7));
    assert.equal(s.launch(f, 1, 32, [["u64", pa], ["u64", pb], ["u64", pd]]), 0);
    const d = [...s.dtoh(Float32Array, pd, 256)];
    assert.ok(d.every((v) => v === 16 * a), `a = ${a}: D holds ${[...new Set(d)].join(", ")}`);
  }
});

it("0017", "f32.f32: integer matrices give the exact product", () => runWmma(intA, intB, zeroC));

it("0017", "f32.f32: the C accumulator is added exactly", () => runWmma(intA, intB, diagC));

for (const alay of ["row", "col"]) {
  for (const blay of ["row", "col"]) {
    it("0017", `f32.f32: layouts ${alay}.${blay}`, () => runWmma(intA, intB, diagC, { alay, blay }));
  }
}

it("0017", "f32.f32: ldm 32 reads and writes only the 16x16 tiles", () =>
  runWmma(intA, intB, diagC, { ldm: 32, pad: 5 }));

it("0017", "f32.f32: layouts col.col with ldm 32", () =>
  runWmma(intA, intB, diagC, { alay: "col", blay: "col", ldm: 32, pad: 5 }));

it("0017", "f16.f16: integer matrices give the exact product, rounded to FP16", () =>
  runWmma(intA, intB, diagC, { dtype: "f16", ctype: "f16" }));

for (const [alay, blay] of [["row", "col"], ["col", "row"]]) {
  it("0017", `f16.f16: layouts ${alay}.${blay} with ldm 32`, () =>
    runWmma(intA, intB, diagC, { alay, blay, dtype: "f16", ctype: "f16", ldm: 32, pad: 5 }));
}

it("0017", "f32.f16 and f16.f32: mixed accumulator types", async () => {
  await runWmma(intA, intB, diagC, { dtype: "f32", ctype: "f16" });
  await runWmma(intA, intB, diagC, { dtype: "f16", ctype: "f32" });
});

it("0017", "a result fed back as the accumulator (f32 and f16)", async () => {
  await runWmma(intA, intB, diagC, { chain: true });
  await runWmma(intA, intB, diagC, { dtype: "f16", ctype: "f16", chain: true });
});

// ---------------------------------------------------------------- 0018
// Scalar and packed FP16 arithmetic (docs/clean-room/patch-0018-spec.md).
// Values are IEEE binary16 bit patterns. Expected results are computed here:
// the inputs are decoded to doubles, the operation is done in double and the
// result is rounded once to binary16, to nearest with ties to even.

// The exact value of binary16 bits h.
function f16Value(h) {
  const sign = h & 0x8000 ? -1 : 1, exponent = (h >> 10) & 0x1f, fraction = h & 0x3ff;
  if (exponent === 0x1f) return fraction ? NaN : sign * Infinity;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  return sign * (1024 + fraction) * 2 ** (exponent - 25);
}
const f16IsNaN = (h) => (h & 0x7fff) > 0x7c00;

// x as a multiple of the binary16 ulp of its binade (subnormals share the
// ulp of the smallest binade, 2^-24): [exponent of that binade, x / ulp].
function f16Units(a) {
  let e = -14;
  while (e < 15 && a >= 2 ** (e + 1)) e++;
  return [e, a / 2 ** (e - 10)];
}

// x + err (err a correction far below x's ulp, from twoSum) rounded once to
// binary16, to nearest, ties to even. A NaN gives 0x7e00 (compared only as a
// NaN).
function f16Round(x, err = 0) {
  if (Number.isNaN(x)) return 0x7e00;
  const sign = x < 0 || Object.is(x, -0) ? 0x8000 : 0;
  const a = Math.abs(x);
  if (a === Infinity) return sign | 0x7c00;
  const [e, units] = f16Units(a);
  let n = Math.floor(units);
  const rest = units - n;
  // An exact tie in x is broken by err, the part of the exact value x lost.
  const tieUp = err === 0 ? n % 2 === 1 : (err > 0) === (x > 0);
  if (rest > 0.5 || (rest === 0.5 && tieUp)) n++;
  const bits = ((e + 15) << 10) + n - 1024;  // also right for subnormals (e = -14)
  return sign | Math.min(bits, 0x7c00);
}

// The exact a + b as s + err (Knuth's twoSum), so that a fused a * b + c
// (a * b is exact in double) can be rounded once.
function twoSum(a, b) {
  const s = a + b, bv = s - a, av = s - bv;
  return [s, (a - av) + (b - bv)];
}

const f16Ops = {
  add: (a, b) => f16Round(f16Value(a) + f16Value(b)),
  sub: (a, b) => f16Round(f16Value(a) - f16Value(b)),
  mul: (a, b) => f16Round(f16Value(a) * f16Value(b)),
  fma: (a, b, c) => {
    const p = f16Value(a) * f16Value(b), q = f16Value(c);
    if (!Number.isFinite(p) || !Number.isFinite(q)) return f16Round(p + q);
    return f16Round(...twoSum(p, q));
  },
  neg: (a) => a ^ 0x8000,
  abs: (a) => a & 0x7fff,
  min: (a, b) => f16MinMax(a, b, false),
  max: (a, b) => f16MinMax(a, b, true),
};
function f16MinMax(a, b, max) {
  if (f16IsNaN(a) && f16IsNaN(b)) return 0x7e00;
  if (f16IsNaN(a)) return b;
  if (f16IsNaN(b)) return a;
  const u = f16Value(a), v = f16Value(b);
  if (u === v) return (max ? (a & 0x8000) && !(b & 0x8000) : !(a & 0x8000) && (b & 0x8000)) ? b : a;
  return (max ? u > v : u < v) ? a : b;
}

// Bit equality, any NaN matching any NaN.
const sameF16 = (got, want) => got === want || (f16IsNaN(got) && f16IsNaN(want));
const hex4 = (h) => h.toString(16).padStart(4, "0");

// Deterministic pseudo-random 32-bit numbers (xorshift32).
function xorshift(seed) {
  let x = seed >>> 0;
  return () => {
    x ^= x << 13; x >>>= 0;
    x ^= x >>> 17;
    x ^= x << 5; x >>>= 0;
    return x;
  };
}

// One thread per record. Record i holds six binary16 values at inp + 16i:
// a, b, c of lane 0 (%h1, %h2, %h3) and of lane 1 (%h5, %h6, %h7). body leaves
// the two results in %h4 and %h8, stored at out + 4i. %r6, %r7 and %r8 hold
// {a, a'}, {b, b'} and {c, c'} packed as .f16x2 (lane 0 in bits 0-15).
const f16Kernel = (body, reg = ".b16") => header + `
.visible .entry f16k(.param .u64 inp, .param .u64 out, .param .u32 n)
{
  .reg .pred %p<4>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<8>;
  .reg .f32 %f<4>;
  .reg ${reg} %h<12>;
  ld.param.u64 %rd1, [inp];
  ld.param.u64 %rd2, [out];
  ld.param.u32 %r1, [n];
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mov.u32 %r4, %tid.x;
  mad.lo.s32 %r5, %r2, %r3, %r4;
  setp.ge.u32 %p1, %r5, %r1;
  @%p1 bra $Ldone;
  cvta.to.global.u64 %rd1, %rd1;
  cvta.to.global.u64 %rd2, %rd2;
  mul.wide.u32 %rd3, %r5, 16;
  add.s64 %rd4, %rd1, %rd3;
  ld.global.b16 %h1, [%rd4];
  ld.global.b16 %h2, [%rd4+2];
  ld.global.b16 %h3, [%rd4+4];
  ld.global.b16 %h5, [%rd4+6];
  ld.global.b16 %h6, [%rd4+8];
  ld.global.b16 %h7, [%rd4+10];
  mov.b32 %r6, {%h1, %h5};
  mov.b32 %r7, {%h2, %h6};
  mov.b32 %r8, {%h3, %h7};
  ${body}
  mul.wide.u32 %rd5, %r5, 4;
  add.s64 %rd6, %rd2, %rd5;
  st.global.b16 [%rd6], %h4;
  st.global.b16 [%rd6+2], %h8;
$Ldone:
  ret;
}
`;

// Runs body over records ([a, b, c, a', b', c']); returns [[d, d'], ...].
async function runF16(body, records, reg = ".b16") {
  const s = await newSim();
  const f = s.fn(s.load(f16Kernel(body, reg)), "f16k");
  const n = records.length, inp = s.alloc(16 * n), out = s.alloc(4 * n);
  const data = new Uint16Array(8 * n);
  records.forEach((r, i) => data.set(r, 8 * i));
  s.htod(inp, data);
  s.htod(out, new Uint16Array(2 * n).fill(0xdead));
  assert.equal(s.launch(f, Math.ceil(n / 128), 128, [["u64", inp], ["u64", out], ["u32", n]]), 0);
  const got = s.dtoh(Uint16Array, out, 2 * n);
  return records.map((_, i) => [got[2 * i], got[2 * i + 1]]);
}

// The instruction on lane 0 and on lane 1, as two .f16 instructions or as
// one .f16x2 instruction.
function f16Body(instr, operands, packed) {
  if (!packed) {
    const lane = (d, regs) => `${instr}.f16 ${d}, ${regs.slice(0, operands).join(", ")};`;
    return lane("%h4", ["%h1", "%h2", "%h3"]) + "\n  " + lane("%h8", ["%h5", "%h6", "%h7"]);
  }
  return `${instr}.f16x2 %r9, ${["%r6", "%r7", "%r8"].slice(0, operands).join(", ")};\n  mov.b32 {%h4, %h8}, %r9;`;
}

// Checks every record's two results against op on the CPU.
async function checkF16(instr, operands, op, records, { packed = false, reg = ".b16", exact = false } = {}) {
  const results = await runF16(f16Body(instr, operands, packed), records, reg);
  const bad = [];
  results.forEach((got, i) => {
    for (const lane of [0, 1]) {
      const args = records[i].slice(3 * lane, 3 * lane + operands);
      const want = op(...args);
      if (!(exact ? got[lane] === want : sameF16(got[lane], want))) {
        bad.push(`${instr}${packed ? ".f16x2" : ".f16"}(${args.map(hex4).join(", ")}) = ${hex4(got[lane])}, expected ${hex4(want)}`);
      }
    }
  });
  assert.deepEqual(bad.slice(0, 10), [], `${bad.length} of ${2 * records.length} results wrong`);
}

// Special values: signed zeros, the smallest and largest subnormals, the
// smallest normal, 1.0, the largest finite value, infinities, a NaN, and a
// few ordinary values.
const SPECIAL = [0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00,
  0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x3555, 0x4200, 0xc500];
const pairsOf = (values) => values.flatMap((a) => values.map((b) => [a, b]));

// Two records' worth of inputs per test case: lane 1 takes the case k steps
// further on, so each lane sees every case.
function toRecords(cases) {
  return cases.map((x, i) => {
    const y = cases[(i + 7) % cases.length];
    return [x[0], x[1] ?? 0, x[2] ?? 0, y[0], y[1] ?? 0, y[2] ?? 0];
  });
}

// The inputs of test 2 for one operation: every pair of special values (with
// c drawn from them too), pairs whose results overflow or are subnormal,
// cases whose exact result lies halfway between two binary16 values, and
// pseudo-random bit patterns.
function arithmeticCases(name) {
  const cases = [];
  pairsOf(SPECIAL).forEach(([a, b], i) => cases.push([a, b, SPECIAL[(5 * i + 3) % SPECIAL.length]]));
  const big = [0x7bff, 0x7bfe, 0x7800, 0x5c00, 0x5bff, 0x4c00, 0x4800, 0xfbff, 0xdc00];
  pairsOf(big).forEach(([a, b], i) => cases.push([a, b, big[(i + 2) % big.length]]));
  const small = [0x0001, 0x0002, 0x0003, 0x00ff, 0x0400, 0x0401, 0x1400, 0x1000, 0x3800, 0x3400, 0x2c00, 0x8001, 0x83ff, 0xb800];
  pairsOf(small).forEach(([a, b], i) => cases.push([a, b, small[(i + 5) % small.length]]));
  // Halfway cases: operands with short significands and nearby exponents,
  // kept when the exact result is a tie (and not one that overflows).
  const next = xorshift(0x18 + name.length);
  const short = () => {
    const r = next();
    return (r & 0x8000) | ((((r >> 16) % 22) + 4) << 10) | ((r & 0x3f) << 4);
  };
  let ties = 0;
  for (let tries = 0; ties < 40 && tries < 200000; tries++) {
    const a = short();
    let b = short();
    if (name === "add" || name === "sub") b = (b & 0x83ff) | (Math.max(1, ((a >> 10) & 0x1f) - 1 - (next() % 12)) << 10);
    const c = name === "fma" ? short() : 0;
    const exact = name === "add" ? f16Value(a) + f16Value(b) : name === "sub" ? f16Value(a) - f16Value(b)
      : f16Value(a) * f16Value(b) + f16Value(c);
    if (name === "fma" && !Number.isFinite(exact)) continue;
    const [e, units] = f16Units(Math.abs(exact));
    if (units - Math.floor(units) === 0.5 && e < 15) {
      cases.push([a, b, c]);
      ties++;
    }
  }
  assert.equal(ties, 40, `${name}: found ${ties} halfway cases`);
  for (let k = 0; k < 120; k++) {
    const r = next(), r2 = next();
    cases.push([r & 0xffff, r >>> 16, r2 & 0xffff]);
  }
  return cases;
}

const TABLE_PAIRS = [[0x4000, 0x4000], [0x3c00, 0x3800], [0xc200, 0x3c00]];  // (2, 2), (1, 0.5), (-3, 1)

// Section 1 of the specification: body leaves its result in %h4 (and, for
// the high half of a packed result, %h8).
const SPEC_TABLE = [
  ["add.f16", "add.f16 %h4, %h1, %h2;", [0x4400, 0x3e00, 0xc000]],
  ["add.rn.f16", "add.rn.f16 %h4, %h1, %h2;", [0x4400, 0x3e00, 0xc000]],
  ["sub.f16", "sub.f16 %h4, %h1, %h2;", [0x0000, 0x3800, 0xc400]],
  ["mul.f16", "mul.f16 %h4, %h1, %h2;", [0x4400, 0x3800, 0xc200]],
  ["fma.rn.f16 d, a, b, a", "fma.rn.f16 %h4, %h1, %h2, %h1;", [0x4600, 0x3e00, 0xc600]],
  ["neg.f16", "neg.f16 %h4, %h1;", [0xc000, 0xbc00, 0x4200]],
  ["abs.f16", "abs.f16 %h4, %h1;", [0x4000, 0x3c00, 0x4200]],
  ["min.f16", "min.f16 %h4, %h1, %h2;", [0x4000, 0x3800, 0xc200]],
  ["max.f16", "max.f16 %h4, %h1, %h2;", [0x4000, 0x3c00, 0x3c00]],
  ["setp.lt.f16 and selp.b16", "setp.lt.f16 %p2, %h1, %h2;\n  selp.b16 %h4, 1, 0, %p2;", [0, 0, 1]],
  ["cvt.f32.f16 then cvt.rn.f16.f32", "cvt.f32.f16 %f1, %h1;\n  cvt.rn.f16.f32 %h4, %f1;", [0x4000, 0x3c00, 0xc200]],
  ["cvt.rn.f16.f32 of 1/3", "mov.f32 %f1, 0f3EAAAAAB;\n  cvt.rn.f16.f32 %h4, %f1;", [0x3555, 0x3555, 0x3555]],
  ["add.f16x2 (a+a, low half)", "mov.b32 %r6, {%h1, %h2};\n  add.f16x2 %r9, %r6, %r6;\n  mov.b32 {%h4, %h8}, %r9;", [0x4400, 0x4000, 0xc600]],
  ["add.f16x2 (b+b, high half)", "mov.b32 %r6, {%h1, %h2};\n  add.f16x2 %r9, %r6, %r6;\n  mov.b32 {%h8, %h4}, %r9;", [0x4400, 0x3c00, 0x4000]],
  ["mul.f16x2 (a*a, low half)", "mov.b32 %r6, {%h1, %h2};\n  mul.f16x2 %r9, %r6, %r6;\n  mov.b32 {%h4, %h8}, %r9;", [0x4400, 0x3c00, 0x4880]],
  ["fma.rn.f16x2 (a*a+a, low half)", "mov.b32 %r6, {%h1, %h2};\n  fma.rn.f16x2 %r9, %r6, %r6, %r6;\n  mov.b32 {%h4, %h8}, %r9;", [0x4600, 0x4000, 0x4600]],
  ["neg.f16x2 (low half)", "mov.b32 %r6, {%h1, %h2};\n  neg.f16x2 %r9, %r6;\n  mov.b32 {%h4, %h8}, %r9;", [0xc000, 0xbc00, 0x4200]],
];

for (const reg of [".f16", ".b16"]) {
  it("0018", `the table of section 1, registers declared ${reg}`, async () => {
    const records = TABLE_PAIRS.map(([a, b]) => [a, b, 0, a, b, 0]);
    const bad = [];
    for (const [name, body, want] of SPEC_TABLE) {
      const got = (await runF16(body, records, reg)).map((r) => r[0]);
      if (got.some((g, i) => g !== want[i])) bad.push(`${name}: ${got.map(hex4).join(" ")}, expected ${want.map(hex4).join(" ")}`);
    }
    assert.deepEqual(bad, []);
  });
}

for (const [name, operands] of [["add", 2], ["sub", 2], ["mul", 2], ["fma", 3]]) {
  const instr = name === "fma" ? "fma.rn" : name;
  it("0018", `${instr}.f16 and .f16x2: special, overflowing, subnormal, halfway and random inputs`, async () => {
    const cases = arithmeticCases(name);
    assert.ok(cases.length >= 200);
    const records = toRecords(cases);
    await checkF16(instr, operands, f16Ops[name], records);
    await checkF16(instr, operands, f16Ops[name], records, { packed: true });
  });
}

it("0018", "add.f16, mul.f16 and fma.rn.f16 with registers declared .f16", async () => {
  const records = toRecords(pairsOf(SPECIAL).map(([a, b], i) => [a, b, SPECIAL[i % SPECIAL.length]]));
  await checkF16("add", 2, f16Ops.add, records, { reg: ".f16" });
  await checkF16("mul", 2, f16Ops.mul, records, { reg: ".f16" });
  await checkF16("fma.rn", 3, f16Ops.fma, records, { reg: ".f16" });
});

it("0018", "halfway results round to even", async () => {
  // 1 + 2^-11 lies halfway between 1 and 1 + 2^-10: even is 1. 1 + 3 * 2^-11
  // lies halfway between 1 + 2^-10 and 1 + 2^-9: even is 1 + 2^-9. 65504 + 16
  // lies halfway between 65504 and 65536: even is 65536, which overflows.
  // 2^-24 * 0.5 lies halfway between 0 and 2^-24: even is 0; 3 * 2^-24 * 0.5
  // rounds to 2 * 2^-24.
  const records = [[0x3c00, 0x1000, 0, 0x3c00, 0x1600, 0], [0x7bff, 0x4c00, 0, 0x7bff, 0x4800, 0]];
  const got = await runF16(f16Body("add", 2, false), records);
  assert.deepEqual(got.map((r) => r.map(hex4)), [["3c00", "3c02"], ["7c00", "7bff"]]);
  const products = await runF16(f16Body("mul", 2, false), [[0x0001, 0x3800, 0, 0x0003, 0x3800, 0]]);
  assert.deepEqual(products.map((r) => r.map(hex4)), [["0000", "0002"]]);
});

for (const packed of [false, true]) {
  it("0018", `neg, abs, min and max${packed ? ".f16x2" : ".f16"} over the special values`, async () => {
    const records = toRecords(pairsOf(SPECIAL));
    // neg and abs keep a NaN's payload: compared bit for bit.
    await checkF16("neg", 1, f16Ops.neg, records, { packed, exact: true });
    await checkF16("abs", 1, f16Ops.abs, records, { packed, exact: true });
    await checkF16("min", 2, f16Ops.min, records, { packed });
    await checkF16("max", 2, f16Ops.max, records, { packed });
  });
}

it("0018", "min and max: NaN operands and signed zeros", async () => {
  // (NaN, 1), (1, NaN), (NaN, NaN), (-0, +0), (+0, -0), (-inf, NaN)
  const records = [[0x7e00, 0x3c00, 0, 0x3c00, 0x7e00, 0], [0x7e00, 0x7e01, 0, 0x8000, 0x0000, 0],
    [0x0000, 0x8000, 0, 0xfc00, 0x7e00, 0]];
  const show = (rows) => rows.flat().map((h) => (f16IsNaN(h) ? "NaN" : hex4(h)));
  assert.deepEqual(show(await runF16(f16Body("min", 2, false), records)), ["3c00", "3c00", "NaN", "8000", "8000", "fc00"]);
  assert.deepEqual(show(await runF16(f16Body("max", 2, false), records)), ["3c00", "3c00", "NaN", "0000", "0000", "fc00"]);
});

const CMP = {
  eq: (u, v) => u === v, ne: (u, v) => u !== v && !Number.isNaN(u) && !Number.isNaN(v),
  lt: (u, v) => u < v, le: (u, v) => u <= v, gt: (u, v) => u > v, ge: (u, v) => u >= v,
  equ: (u, v) => !(u < v || u > v), neu: (u, v) => u !== v, ltu: (u, v) => !(u >= v), leu: (u, v) => !(u > v),
  gtu: (u, v) => !(u <= v), geu: (u, v) => !(u < v),
  num: (u, v) => !Number.isNaN(u) && !Number.isNaN(v), nan: (u, v) => Number.isNaN(u) || Number.isNaN(v),
};

for (const packed of [false, true]) {
  it("0018", `setp with every comparison${packed ? ", .f16x2 with two predicates" : ""}`, async () => {
    const records = toRecords(pairsOf(SPECIAL));
    for (const [cmp, test] of Object.entries(CMP)) {
      const body = packed
        ? `setp.${cmp}.f16x2 %p2|%p3, %r6, %r7;\n  selp.b16 %h4, 1, 0, %p2;\n  selp.b16 %h8, 1, 0, %p3;`
        : `setp.${cmp}.f16 %p2, %h1, %h2;\n  selp.b16 %h4, 1, 0, %p2;\n  setp.${cmp}.f16 %p3, %h5, %h6;\n  selp.b16 %h8, 1, 0, %p3;`;
      const results = await runF16(body, records);
      const bad = [];
      results.forEach((got, i) => {
        for (const lane of [0, 1]) {
          const [a, b] = records[i].slice(3 * lane, 3 * lane + 2);
          const want = test(f16Value(a), f16Value(b)) ? 1 : 0;
          if (got[lane] !== want) bad.push(`setp.${cmp}(${hex4(a)}, ${hex4(b)}) = ${got[lane]}`);
        }
      });
      assert.deepEqual(bad.slice(0, 10), [], `${bad.length} wrong`);
    }
  });
}

it("0018", ".ftz and .sat forms", async () => {
  const flush = (h) => ((h & 0x7c00) === 0 ? h & 0x8000 : h);
  const sat = (h) => (f16IsNaN(h) ? 0 : (h & 0x8000) && (h & 0x7fff) ? 0 : !(h & 0x8000) && h > 0x3c00 ? 0x3c00 : h);
  const values = [...SPECIAL, 0x3800, 0xb800, 0x3bff, 0x3c01];
  const records = toRecords(pairsOf(values).map(([a, b], i) => [a, b, values[i % values.length]]));
  const ftz = (op) => (...args) => flush(op(...args.map(flush)));
  await checkF16("add.ftz", 2, ftz(f16Ops.add), records);
  await checkF16("mul.ftz", 2, ftz(f16Ops.mul), records, { packed: true });
  await checkF16("fma.rn.ftz", 3, ftz(f16Ops.fma), records);
  await checkF16("min.ftz", 2, ftz(f16Ops.min), records);
  await checkF16("add.sat", 2, (a, b) => sat(f16Ops.add(a, b)), records);
  await checkF16("sub.sat", 2, (a, b) => sat(f16Ops.sub(a, b)), records, { packed: true });
  await checkF16("mul.sat", 2, (a, b) => sat(f16Ops.mul(a, b)), records);
  await checkF16("fma.rn.sat", 3, (a, b, c) => sat(f16Ops.fma(a, b, c)), records, { packed: true });
});

// cvt: one thread per value; the source (8 bytes per value) is loaded with
// ldType into %src and the result stored with stType from %dst.
const cvtKernel = (srcDecl, ldType, dstDecl, stType, instr, outBytes) => header + `
.visible .entry cvtk(.param .u64 inp, .param .u64 out, .param .u32 n)
{
  .reg .pred %p<2>;
  .reg .b32 %r<8>;
  .reg .b64 %rd<8>;
  .reg ${srcDecl} %src;
  .reg ${dstDecl} %dst;
  ld.param.u64 %rd1, [inp];
  ld.param.u64 %rd2, [out];
  ld.param.u32 %r1, [n];
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mov.u32 %r4, %tid.x;
  mad.lo.s32 %r5, %r2, %r3, %r4;
  setp.ge.u32 %p1, %r5, %r1;
  @%p1 bra $Ldone;
  mul.wide.u32 %rd3, %r5, 8;
  add.s64 %rd4, %rd1, %rd3;
  ld.global.${ldType} %src, [%rd4];
  ${instr} %dst, %src;
  mul.wide.u32 %rd5, %r5, ${outBytes};
  add.s64 %rd6, %rd2, %rd5;
  st.global.${stType} [%rd6], %dst;
$Ldone:
  ret;
}
`;

// Runs cvt over the 8-byte inputs (a BigUint64Array); returns the raw
// results as OutType.
async function runCvt(instr, { srcDecl, ldType, dstDecl, stType, OutType }, inputs) {
  const s = await newSim();
  const f = s.fn(s.load(cvtKernel(srcDecl, ldType, dstDecl, stType, instr, OutType.BYTES_PER_ELEMENT)), "cvtk");
  const n = inputs.length, inp = s.alloc(8 * n), out = s.alloc(OutType.BYTES_PER_ELEMENT * n);
  s.htod(inp, inputs);
  s.htod(out, new Uint8Array(OutType.BYTES_PER_ELEMENT * n));
  assert.equal(s.launch(f, Math.ceil(n / 256), 256, [["u64", inp], ["u64", out], ["u32", n]]), 0);
  return s.dtoh(OutType, out, n);
}

const bitsOfF32 = (x) => new Uint32Array(Float32Array.of(x).buffer)[0];
const f32OfBits = (b) => new Float32Array(Uint32Array.of(b).buffer)[0];
const asInputs = (values) => BigUint64Array.from(values.map((v) => BigInt.asUintN(64, BigInt(v))));

it("0018", "cvt.rn.f16.f32: exact, halfway, overflowing and subnormal results", async () => {
  const values = [0, -0, 1, -1, 2, 0.5, 1 / 3, 65504, -65504, 65519.99609375, 65520, -65520, 65536, 1e10,
    1 + 2 ** -11, 1 + 3 * 2 ** -11, -(1 + 2 ** -11), 2048 + 1, 2048 + 3, 2 ** -14, 2 ** -24, 2 ** -25, 3 * 2 ** -25,
    1.25 * 2 ** -24, 1.5 * 2 ** -24, 2 ** -26, 1e-10, 2 ** -149, -(2 ** -149), Infinity, -Infinity, NaN,
    ...SPECIAL.map(f16Value)];
  const next = xorshift(18);
  for (let k = 0; k < 400; k++) {
    // Random FP32 values with exponents across and beyond the binary16 range.
    const r = next();
    values.push(f32OfBits((r & 0x807fffff) | ((((r >>> 23) % 50) + 97) << 23)));
  }
  const f32 = values.map((v) => Math.fround(v));
  const got = await runCvt("cvt.rn.f16.f32", { srcDecl: ".f32", ldType: "b32", dstDecl: ".b16", stType: "b16", OutType: Uint16Array },
    asInputs(f32.map(bitsOfF32)));
  const bad = f32.flatMap((v, i) => (sameF16(got[i], f16Round(v)) ? [] : [`${v} -> ${hex4(got[i])}, expected ${hex4(f16Round(v))}`]));
  assert.deepEqual(bad.slice(0, 10), [], `${bad.length} wrong`);
  assert.equal(got[values.indexOf(65520)], 0x7c00);

  // cvt.rn.f16.f64 rounds the double once (1 + 2^-11 + 2^-40 is above the
  // tie, so it rounds up).
  const doubles = [1, 1 / 3, 65519.99999, 65520, 1 + 2 ** -11, 1 + 2 ** -11 + 2 ** -40, 3 * 2 ** -25, -2.5, 1e300, NaN];
  const view = new DataView(new ArrayBuffer(8));
  const dbits = doubles.map((d) => { view.setFloat64(0, d, true); return view.getBigUint64(0, true); });
  const got64 = await runCvt("cvt.rn.f16.f64", { srcDecl: ".f64", ldType: "b64", dstDecl: ".b16", stType: "b16", OutType: Uint16Array },
    BigUint64Array.from(dbits));
  doubles.forEach((d, i) => assert.ok(sameF16(got64[i], f16Round(d)), `${d} -> ${hex4(got64[i])}, expected ${hex4(f16Round(d))}`));
});

it("0018", "cvt.f32.f16 and back with cvt.rn.f16.f32: every finite binary16 value", async () => {
  const finite = [];
  for (let h = 0; h < 0x10000; h++) if ((h & 0x7c00) !== 0x7c00) finite.push(h);
  const f32 = await runCvt("cvt.f32.f16", { srcDecl: ".b16", ldType: "b16", dstDecl: ".f32", stType: "f32", OutType: Float32Array },
    asInputs(finite));
  const wrongValue = finite.findIndex((h, i) => !Object.is(f32[i], f16Value(h)));
  assert.equal(wrongValue, -1, wrongValue < 0 ? "" : `${hex4(finite[wrongValue])} -> ${f32[wrongValue]}`);
  const back = await runCvt("cvt.rn.f16.f32", { srcDecl: ".f32", ldType: "b32", dstDecl: ".b16", stType: "b16", OutType: Uint16Array },
    asInputs([...f32].map(bitsOfF32)));
  const wrongBack = finite.findIndex((h, i) => back[i] !== h);
  assert.equal(wrongBack, -1, wrongBack < 0 ? "" : `${hex4(finite[wrongBack])} came back as ${hex4(back[wrongBack])}`);
  // and cvt.f64.f16
  const f64 = await runCvt("cvt.f64.f16", { srcDecl: ".b16", ldType: "b16", dstDecl: ".f64", stType: "f64", OutType: Float64Array },
    asInputs(finite.slice(0, 4096)));
  finite.slice(0, 4096).forEach((h, i) => assert.ok(Object.is(f64[i], f16Value(h)), `cvt.f64.f16 ${hex4(h)} -> ${f64[i]}`));
});

it("0018", "cvt between .f16 and .s32 / .u32, with saturation", async () => {
  const halves = [...SPECIAL, 0x3800, 0xb800, 0x3e00, 0xbe00, 0x4100, 0xc100, 0x4248, 0xc248, 0x3bff, 0x7a00];
  const round = { rni: (v) => { const f = Math.floor(v), r = v - f; return r > 0.5 || (r === 0.5 && f % 2 !== 0) ? f + 1 : f; },
    rzi: Math.trunc, rmi: Math.floor, rpi: Math.ceil };
  const clamp = (v, lo, hi) => (Number.isNaN(v) ? 0 : Math.min(hi, Math.max(lo, v)) + 0);  // + 0: no -0
  for (const [mode, fn] of Object.entries(round)) {
    const s32 = await runCvt(`cvt.${mode}.s32.f16`, { srcDecl: ".b16", ldType: "b16", dstDecl: ".s32", stType: "s32", OutType: Int32Array },
      asInputs(halves));
    const u32 = await runCvt(`cvt.${mode}.u32.f16`, { srcDecl: ".b16", ldType: "b16", dstDecl: ".u32", stType: "u32", OutType: Uint32Array },
      asInputs(halves));
    halves.forEach((h, i) => {
      const v = f16Value(h);
      assert.equal(s32[i], clamp(fn(v), -(2 ** 31), 2 ** 31 - 1), `cvt.${mode}.s32.f16 ${hex4(h)}`);
      assert.equal(u32[i], clamp(fn(v), 0, 2 ** 32 - 1), `cvt.${mode}.u32.f16 ${hex4(h)}`);
    });
  }
  // The specification's examples: 65504, infinity and NaN to .s32.
  const ex = await runCvt("cvt.rni.s32.f16", { srcDecl: ".b16", ldType: "b16", dstDecl: ".s32", stType: "s32", OutType: Int32Array },
    asInputs([0x7bff, 0x7c00, 0x7e00, 0xfc00]));
  assert.deepEqual([...ex], [65504, 2147483647, 0, -2147483648]);
  // Narrower destinations saturate to their own range.
  const s16 = await runCvt("cvt.rzi.s16.f16", { srcDecl: ".b16", ldType: "b16", dstDecl: ".s16", stType: "s16", OutType: Int16Array },
    asInputs([0x7bff, 0xfbff, 0x4248]));
  assert.deepEqual([...s16], [32767, -32768, 3]);

  const ints = [0, 1, -1, 7, -7, 1023, 2049, 2051, -2049, 4097, 65504, 65519, 65520, -65520, 100000, 2147483647, -2147483648];
  const fromS32 = await runCvt("cvt.rn.f16.s32", { srcDecl: ".s32", ldType: "b32", dstDecl: ".b16", stType: "b16", OutType: Uint16Array },
    asInputs(ints.map((v) => v >>> 0)));
  ints.forEach((v, i) => assert.equal(hex4(fromS32[i]), hex4(f16Round(v)), `cvt.rn.f16.s32 ${v}`));
  const uints = [0, 1, 2049, 65519, 65520, 4294967295];
  const fromU32 = await runCvt("cvt.rn.f16.u32", { srcDecl: ".u32", ldType: "b32", dstDecl: ".b16", stType: "b16", OutType: Uint16Array },
    asInputs(uints));
  uints.forEach((v, i) => assert.equal(hex4(fromU32[i]), hex4(f16Round(v)), `cvt.rn.f16.u32 ${v}`));
});

// Test 7. PTX that LLVM 23.1.0's NVPTX back end (this repository's
// runtime/recipes/nvptx build, nvptx.js) emitted for this CUDA C++ source, which
// declares the __half functions itself (no CUDA header). The source was
// first compiled to LLVM IR by clang 18 (-x cuda --cuda-device-only
// -nocudainc -nocudalib --cuda-gpu-arch=sm_70 -O2 -emit-llvm, with
// -fnative-half-type and -fnative-half-arguments-and-returns, so that __fp16
// arithmetic is done in half precision); nvptx.js turned the IR into the PTX.
//
//   #define __device__ __attribute__((device))
//   #define __global__ __attribute__((global))
//   typedef __fp16 __half;
//   __device__ __half __hadd(__half a, __half b) { return a + b; }
//   __device__ __half __hmul(__half a, __half b) { return a * b; }
//   __device__ __half __hfma(__half a, __half b, __half c) { return __builtin_fmaf16(a, b, c); }
//   __device__ bool __hlt(__half a, __half b) { return a < b; }
//   __device__ __half __hmin(__half a, __half b) { return __builtin_fminf16(a, b); }
//   __device__ __half __float2half_rn(float f) { return (__half)f; }
//
//   extern "C" __global__ void half_ops(const __half *a, const __half *b,
//                                       const __half *c, const float *f,
//                                       __half *out, unsigned n) {
//     unsigned i = __nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() +
//                  __nvvm_read_ptx_sreg_tid_x();
//     if (i >= n) return;
//     __half x = a[i], y = b[i], z = c[i];
//     out[6 * i + 0] = __hadd(x, y);
//     out[6 * i + 1] = __hmul(x, y);
//     out[6 * i + 2] = __hfma(x, y, z);
//     out[6 * i + 3] = __hlt(x, y) ? (__half)1.0f : (__half)0.0f;
//     out[6 * i + 4] = __hmin(x, y);
//     out[6 * i + 5] = __float2half_rn(f[i]);
//   }
const llvmHalfOps = `//
// Generated by LLVM NVPTX Back-End
//

.version 6.0
.target sm_70
.address_size 64

	// .globl	half_ops

.visible .entry half_ops(
	.param .u64 .ptr .align 1 half_ops_param_0,
	.param .u64 .ptr .align 1 half_ops_param_1,
	.param .u64 .ptr .align 1 half_ops_param_2,
	.param .u64 .ptr .align 1 half_ops_param_3,
	.param .u64 .ptr .align 1 half_ops_param_4,
	.param .u32 half_ops_param_5
)
{
	.reg .pred 	%p<3>;
	.reg .b16 	%rs<10>;
	.reg .b32 	%r<13>;
	.reg .b64 	%rd<23>;

	ld.param.b64 	%rd6, [half_ops_param_0];
	cvta.to.global.u64 	%rd1, %rd6;
	ld.param.b64 	%rd7, [half_ops_param_1];
	cvta.to.global.u64 	%rd2, %rd7;
	ld.param.b64 	%rd8, [half_ops_param_2];
	cvta.to.global.u64 	%rd3, %rd8;
	ld.param.b64 	%rd9, [half_ops_param_3];
	ld.param.b64 	%rd10, [half_ops_param_4];
	cvta.to.global.u64 	%rd4, %rd10;
	cvta.to.global.u64 	%rd5, %rd9;
	ld.param.b32 	%r2, [half_ops_param_5];
	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.s32 	%r1, %r3, %r4, %r5;
	setp.ge.u32 	%p1, %r1, %r2;
	@%p1 bra 	$L__BB0_2;
	mul.wide.u32 	%rd11, %r1, 2;
	add.s64 	%rd12, %rd1, %rd11;
	ld.global.b16 	%rs1, [%rd12];
	add.s64 	%rd13, %rd2, %rd11;
	ld.global.b16 	%rs2, [%rd13];
	add.s64 	%rd14, %rd3, %rd11;
	ld.global.b16 	%rs3, [%rd14];
	add.f16 	%rs4, %rs1, %rs2;
	mul.lo.s32 	%r6, %r1, 6;
	mul.wide.u32 	%rd15, %r6, 2;
	add.s64 	%rd16, %rd4, %rd15;
	st.global.b16 	[%rd16], %rs4;
	mul.f16 	%rs5, %rs1, %rs2;
	st.global.b16 	[%rd16+2], %rs5;
	fma.rn.f16 	%rs6, %rs1, %rs2, %rs3;
	add.s32 	%r7, %r6, 2;
	mul.wide.u32 	%rd17, %r7, 2;
	add.s64 	%rd18, %rd4, %rd17;
	st.global.b16 	[%rd18], %rs6;
	setp.lt.f16 	%p2, %rs1, %rs2;
	selp.b16 	%rs7, 0x3C00, 0x0000, %p2;
	st.global.b16 	[%rd18+2], %rs7;
	cvt.f32.f16 	%r8, %rs2;
	cvt.f32.f16 	%r9, %rs1;
	min.f32 	%r10, %r9, %r8;
	cvt.rn.f16.f32 	%rs8, %r10;
	add.s32 	%r11, %r6, 4;
	mul.wide.u32 	%rd19, %r11, 2;
	add.s64 	%rd20, %rd4, %rd19;
	st.global.b16 	[%rd20], %rs8;
	mul.wide.u32 	%rd21, %r1, 4;
	add.s64 	%rd22, %rd5, %rd21;
	ld.global.b32 	%r12, [%rd22];
	cvt.rn.f16.f32 	%rs9, %r12;
	st.global.b16 	[%rd20+2], %rs9;
$L__BB0_2:
	ret;

}
`;

it("0018", "the LLVM kernel for __hadd, __hmul, __hfma, __hlt, __hmin and __float2half_rn", async () => {
  const cases = pairsOf(SPECIAL).map(([a, b], i) => [a, b, SPECIAL[(3 * i) % SPECIAL.length]]);
  const next = xorshift(0x7);
  for (let k = 0; k < 100; k++) { const r = next(); cases.push([r & 0xffff, r >>> 16, next() & 0xffff]); }
  const floats = cases.map((_, i) => (i % 3 === 0 ? 1 / 3 + i : f32OfBits((next() & 0x807fffff) | ((((next() >>> 23) % 44) + 99) << 23))));
  const s = await newSim();
  const f = s.fn(s.load(llvmHalfOps), "half_ops");
  const n = cases.length;
  const column = (k) => Uint16Array.from(cases.map((c) => c[k]));
  const ptrs = [column(0), column(1), column(2), Float32Array.from(floats)].map((data) => {
    const p = s.alloc(data.byteLength);
    s.htod(p, data);
    return p;
  });
  const out = s.alloc(12 * n);
  s.htod(out, new Uint16Array(6 * n));
  assert.equal(s.launch(f, Math.ceil(n / 128), 128, [...ptrs, out].map((p) => ["u64", p]).concat([["u32", n]])), 0);
  const got = s.dtoh(Uint16Array, out, 6 * n);
  const bad = [];
  cases.forEach(([a, b, c], i) => {
    const want = [f16Ops.add(a, b), f16Ops.mul(a, b), f16Ops.fma(a, b, c),
      f16Value(a) < f16Value(b) ? 0x3c00 : 0, f16Ops.min(a, b), f16Round(Math.fround(floats[i]))];
    want.forEach((w, k) => {
      // __hmin is lowered to min.f32 of the two values converted to FP32;
      // which zero that returns for -0 and +0 is up to min.f32, not FP16.
      const zeros = k === 4 && f16Value(a) === 0 && f16Value(b) === 0;
      if (zeros ? (got[6 * i + k] & 0x7fff) !== 0 : !sameF16(got[6 * i + k], w)) bad.push(`result ${k} of (${[a, b, c].map(hex4).join(", ")}): ${hex4(got[6 * i + k])}, expected ${hex4(w)}`);
    });
  });
  assert.deepEqual(bad.slice(0, 10), [], `${bad.length} wrong`);
});

// ---------------------------------------------------------------- 0020
// Corner cases, with the values that the PTX ISA manual 9.5 gives for them.
// Each test names the page of the manual.

const NAN64 = 0x7ff8000000000000n, TINY = 1;   // TINY: the bits of the smallest subnormal .f32, 2^-149
const minus = (bits) => (bits | 0x80000000) >>> 0;
const kinds = {
  s8: [".s16", "s8", Int8Array], u8: [".u16", "u8", Uint8Array], s16: [".s16", "s16", Int16Array], u16: [".u16", "u16", Uint16Array],
  s32: [".s32", "s32", Int32Array], u32: [".u32", "u32", Uint32Array], s64: [".s64", "s64", BigInt64Array], u64: [".u64", "u64", BigUint64Array],
  f32: [".f32", "f32", Uint32Array],
};
const sources = { f16: [".b16", "b16"], f32: [".f32", "f32"], f64: [".f64", "f64"] };
async function one(instr, to, from, bits) {
  const [dstDecl, stType, OutType] = kinds[to], [srcDecl, ldType] = sources[from];
  return (await runCvt(instr, { srcDecl, ldType, dstDecl, stType, OutType }, BigUint64Array.from([].concat(bits).map(BigInt))));
}

it("0020", "cvt of a NaN to an integer (cvt, Integer Notes)", async () => {
  const quiet = { f16: 0x7e00, f32: 0x7fc00000, f64: NAN64 };
  for (const from of ["f16", "f32", "f64"]) for (const to of ["s8", "u8", "s16", "u16", "s32", "u32", "s64", "u64"]) {
    const width = Number(to.slice(1));
    const top = from === "f64" || width === 64 ? 1n << BigInt(width - 1) : 0n;
    const [got] = await one(`cvt.rzi.${to}.${from}`, to, from, quiet[from]);
    assert.equal(BigInt(got), to[0] === "s" ? BigInt.asIntN(width, top) : top, `cvt.rzi.${to}.${from}`);
  }
});

it("0020", "cvt of a subnormal .f32 (cvt, Subnormal numbers)", async () => {
  const inputs = [TINY, minus(TINY)];
  for (const [mode, up, down] of [["rpi", 1, 0], ["rmi", 0, -1], ["rni", 0, 0], ["rzi", 0, 0]]) {
    for (const to of ["s8", "s32", "s64"]) {
      assert.deepEqual([...await one(`cvt.${mode}.${to}.f32`, to, "f32", inputs)].map(Number), [up, down], `cvt.${mode}.${to}.f32`);
      assert.deepEqual([...await one(`cvt.${mode}.ftz.${to}.f32`, to, "f32", inputs)].map(Number), [0, 0], `cvt.${mode}.ftz.${to}.f32`);
    }
    assert.deepEqual([...await one(`cvt.${mode}.u32.f32`, "u32", "f32", inputs)], [up, 0], `cvt.${mode}.u32.f32`);
    const signed = (v, sign) => bitsOfF32(v === 0 ? sign * 0 : v);
    assert.deepEqual([...await one(`cvt.${mode}.f32.f32`, "f32", "f32", inputs)], [signed(up, 1), signed(down, -1)], `cvt.${mode}.f32.f32`);
    assert.deepEqual([...await one(`cvt.${mode}.ftz.f32.f32`, "f32", "f32", inputs)], [0, minus(0)], `cvt.${mode}.ftz.f32.f32`);
  }
});

it("0020", "special values of rcp, sqrt, rsqrt, sin, cos, lg2 and ex2 (their tables, and .ftz)", async () => {
  const INF = 0x7f800000, ONE = 0x3f800000, NAN32 = "NaN";
  //              -inf        -1          -0          +0   +inf  NaN
  const inputs = [minus(INF), minus(ONE), minus(0), 0, INF, 0x7fc00000];
  const table = {
    "rcp.approx": [minus(0), minus(ONE), minus(INF), INF, 0, NAN32],
    "sqrt.approx": [NAN32, NAN32, minus(0), 0, INF, NAN32],
    "rsqrt.approx": [NAN32, NAN32, minus(INF), INF, 0, NAN32],
    "sin.approx": [NAN32, undefined, minus(0), 0, NAN32, NAN32],
    "cos.approx": [NAN32, undefined, ONE, ONE, NAN32, NAN32],
    "lg2.approx": [NAN32, NAN32, minus(INF), minus(INF), INF, NAN32],
    "ex2.approx": [0, 0x3f000000, ONE, ONE, INF, NAN32],
  };
  const same = (got, want) => want === undefined || (want === NAN32 ? (got & 0x7fffffff) > INF : got === want);
  for (const [op, want] of Object.entries(table)) {
    for (const ftz of ["", ".ftz"]) {
      const got = await one(`${op}${ftz}.f32`, "f32", "f32", inputs);
      want.forEach((w, i) => assert.ok(same(got[i], w), `${op}${ftz}.f32 of ${inputs[i].toString(16)}: ${got[i].toString(16)}`));
    }
    // With .ftz a subnormal input counts as the zero of its sign.
    const flushed = await one(`${op}.ftz.f32`, "f32", "f32", [minus(TINY), TINY]);
    [want[2], want[3]].forEach((w, i) => assert.ok(same(flushed[i], w), `${op}.ftz.f32 of a subnormal: ${flushed[i].toString(16)}`));
  }
  assert.equal((await one("sqrt.approx.f32", "f32", "f32", TINY))[0], bitsOfF32(Math.sqrt(2 ** -149)));
  const big = bitsOfF32(2 ** 127);   // its reciprocal, 2^-127, is subnormal
  assert.equal((await one("rcp.approx.f32", "f32", "f32", big))[0], bitsOfF32(2 ** -127));
  assert.equal((await one("rcp.approx.ftz.f32", "f32", "f32", big))[0], 0);
});

it("0020", "shl and shr take the amount as a .u32 (shl, shr, Notes)", async () => {
  const amounts = [15, 16, 63, 64, 65536, 65537, 0x80000000, 0xffffffff];
  const clamp = (n, width) => BigInt(Math.min(n, width));
  for (const n of amounts) {
    const { s, out } = await runSingle(single("shifts", `
  mov.u32 %r1, ${n};
  mov.b64 %rd3, 0xC000000000000001;
  mov.b16 %rs1, 0x8001;
  shl.b64 %rd4, %rd3, %r1;  st.global.b64 [%rd2], %rd4;
  shr.u64 %rd4, %rd3, %r1;  st.global.b64 [%rd2+8], %rd4;
  shr.s64 %rd4, %rd3, %r1;  st.global.b64 [%rd2+16], %rd4;
  shl.b16 %rs2, %rs1, %r1;  st.global.b16 [%rd2+24], %rs2;
  shr.u16 %rs2, %rs1, %r1;  st.global.b16 [%rd2+26], %rs2;
  shr.s16 %rs2, %rs1, %r1;  st.global.b16 [%rd2+28], %rs2;`), "shifts");
    const wide = s.dtoh(BigUint64Array, out, 3), narrow = s.dtoh(Uint16Array, out + 24, 3);
    const a = 0xC000000000000001n, b = 0x8001n, u = BigInt.asUintN;
    assert.deepEqual([...wide], [u(64, a << clamp(n, 64)), a >> clamp(n, 64), u(64, BigInt.asIntN(64, a) >> clamp(n, 64))], `64 bits by ${n}`);
    assert.deepEqual([...narrow], [u(16, b << clamp(n, 16)), b >> clamp(n, 16), u(16, BigInt.asIntN(16, b) >> clamp(n, 16))].map(Number), `16 bits by ${n}`);
  }
});

it("0020", "atom.add.f32 flushes subnormals on global memory only (atom, Floating-point operations)", async () => {
  const run = async (space, address, first, second) => {
    const { s, out } = await runSingle(header + `
.visible .entry sum_up(.param .u64 out_param)
{
  .reg .b64 %rd<4>;
  .reg .f32 %f<4>;
  .shared .align 4 .b8 cell[4];
  ld.param.u64 %rd1, [out_param];
  mov.u64 %rd2, ${address};
  mov.b32 %f1, ${first};
  mov.b32 %f2, ${second};
  st.${space}.f32 [%rd2], %f1;
  atom.${space}.add.f32 %f3, [%rd2], %f2;
  ld.${space}.f32 %f3, [%rd2];
  st.global.f32 [%rd1+4], %f3;
  ret;
}
`, "sum_up");
    return s.dtoh(Uint32Array, out, 2)[1];
  };
  const normal = 0x00800000, half = 0x80400000;   // 2^-126, and minus half of it
  assert.equal(await run("shared", "cell", 3, 4), 7);
  assert.equal(await run("global", "%rd1", 3, 4), 0);                 // both inputs
  assert.equal(await run("global", "%rd1", normal, 4), normal);       // one input
  assert.equal(await run("shared", "cell", normal, half), 0x00400000);
  assert.equal(await run("global", "%rd1", normal + 1, minus(normal)), 0);   // the result
});

it("0020", "div.approx.f32 by a number beyond 2^126 (div, Notes)", async () => {
  const run = async (op, a, b) => {
    const { s, out } = await runSingle(single("quotient", `
  mov.b32 %f1, ${bitsOfF32(a)};
  mov.b32 %f2, ${bitsOfF32(b)};
  ${op} %f3, %f1, %f2;
  st.global.f32 [%rd2], %f3;`), "quotient");
    return s.dtoh(Float32Array, out, 1)[0];
  };
  const big = 2 ** 127, small = 2 ** -127;
  assert.ok(Object.is(await run("div.approx.f32", 2 ** 100, big), 0));
  assert.ok(Object.is(await run("div.approx.f32", 2 ** 100, -big), -0));
  assert.ok(Number.isNaN(await run("div.approx.f32", Infinity, big)));
  assert.equal(await run("div.approx.f32", 2 ** 100, 2 ** 126), 2 ** -26);
  assert.equal(await run("div.full.f32", 2 ** 100, big), 2 ** -27);
  assert.equal(await run("div.rn.f32", Infinity, big), Infinity);
  assert.equal(await run("div.full.f32", small, 1), small);
  assert.equal(await run("div.full.ftz.f32", small, 1), 0);
});

it("0021", "threads of a warp that wait: together, ended or on different paths (bar.warp.sync, shfl.sync, vote.sync, match.sync)", async () => {
  // %r1 is the lane, %p1 is lane < 2, %p2 is lane >= 16.
  const cases = {
    full: ["bar.warp.sync -1;", 0],
    halves: ["mov.b32 %r2, 65535;\n  shl.b32 %r3, %r2, 16;\n  selp.b32 %r2, %r3, %r2, %p2;\n  bar.warp.sync %r2;", 0],
    // The others never come: they end, as in Numba's cuda.reduce.
    alone: ["@!%p1 bra last;\n  bar.warp.sync -1;\nlast:", 0],
    ended: ["@%p2 ret;\n  bar.warp.sync -1;", 0],
    ownMask: ["@!%p1 bra other;\n  bar.warp.sync 3;\n  bra.uni last;\nother:\n  bar.warp.sync -4;\nlast:", 0],
    branches: ["@!%p1 bra other;\n  bar.warp.sync -1;\n  bra.uni last;\nother:\n  bar.warp.sync -1;\nlast:", 801],
    later: ["@!%p1 bra last;\n  bar.warp.sync -1;\nlast:\n  bar.warp.sync -1;", 801],
    guard: ["@%p1 bar.warp.sync -1;\n  bar.warp.sync -1;", 801],
    shfl: ["@!%p1 bra last;\n  shfl.sync.idx.b32 %r2, %r1, 0, 31, -1;\nlast:\n  shfl.sync.idx.b32 %r2, %r1, 0, 31, -1;", 801],
    vote: ["@!%p1 bra last;\n  vote.sync.ballot.b32 %r2, %p2, -1;\nlast:\n  vote.sync.ballot.b32 %r2, %p2, -1;", 801],
    match: ["@!%p1 bra last;\n  match.any.sync.b32 %r2, %r1, -1;\nlast:\n  match.any.sync.b32 %r2, %r1, -1;", 801],
  };
  for (const [name, [body, want]] of Object.entries(cases)) {
    const s = await newSim();
    const f = s.fn(s.load(header + `
.visible .entry meet(.param .u64 out_param)
{
  .reg .b64 %rd<4>;
  .reg .b32 %r<8>;
  .reg .pred %p<4>;
  mov.u32 %r1, %tid.x;
  and.b32 %r1, %r1, 31;
  setp.lt.u32 %p1, %r1, 2;
  setp.ge.u32 %p2, %r1, 16;
  ${body}
  ret;
}
`), "meet");
    const out = s.alloc(64);
    // Two blocks of 40 threads: the second warp of each has only 8 lanes.
    assert.equal(s.launch(f, 2, 40, [["u64", out]]), want, name);
    if (want) assert.equal(s.launch(f, 1, 1, [["u64", out]]), 0, `${name}: one thread, afterwards`);
  }
});

it("0021", "vote.sync asks only the threads of its membermask (vote.sync)", async () => {
  const s = await newSim();
  const f = s.fn(s.load(header + `
.visible .entry votes(.param .u64 out_param)
{
  .reg .b64 %rd<4>;
  .reg .b32 %r<16>;
  .reg .pred %p<8>;
  ld.param.u64 %rd1, [out_param];
  mov.u32 %r1, %tid.x;
  mul.wide.u32 %rd2, %r1, 16;
  add.s64 %rd1, %rd1, %rd2;
  setp.lt.u32 %p1, %r1, 16;
  mov.b32 %r2, -65536;
  selp.b32 %r2, 65535, %r2, %p1;        // the threads of the own half
  setp.lt.u32 %p2, %r1, 20;             // all of the first half, 4 of the second
  vote.sync.ballot.b32 %r3, %p2, %r2;
  st.global.u32 [%rd1], %r3;
  vote.sync.all.pred %p3, %p2, %r2;
  selp.b32 %r4, 1, 0, %p3;
  st.global.u32 [%rd1+4], %r4;
  setp.lt.u32 %p4, %r1, 3;
  vote.sync.any.pred %p5, %p4, %r2;
  selp.b32 %r5, 1, 0, %p5;
  st.global.u32 [%rd1+8], %r5;
  vote.sync.uni.pred %p6, %p2, %r2;
  selp.b32 %r6, 1, 0, %p6;
  st.global.u32 [%rd1+12], %r6;
  ret;
}
`), "votes");
  const out = s.alloc(32 * 16);
  assert.equal(s.launch(f, 1, 32, [["u64", out]]), 0);
  const got = [...s.dtoh(Uint32Array, out, 128)];
  assert.deepEqual(got, Array.from({ length: 32 }, (_, lane) => lane < 16 ? [0xffff, 1, 1, 1] : [0xf0000, 0, 0, 0]).flat());
});

// ---------------------------------------------------------------- 0022

it("0022", "counts of each warp: threads that work, wait or are switched off, and the memory pieces and lines they touch", async () => {
  const s = await newSim();
  const f = s.fn(s.load(header + `
.visible .entry counted(.param .u64 a_param, .param .u64 o_param)
{
  .reg .b64 %rd<12>;
  .reg .b32 %r<8>;
  .reg .pred %p<4>;
  ld.param.u64 %rd1, [a_param];
  cvta.to.global.u64 %rd1, %rd1;
  ld.param.u64 %rd2, [o_param];
  cvta.to.global.u64 %rd2, %rd2;
  mov.u32 %r1, %tid.x;
  mul.wide.u32 %rd3, %r1, 4;
  add.s64 %rd4, %rd1, %rd3;
  ld.global.u32 %r2, [%rd4];
  mul.wide.u32 %rd5, %r1, 128;
  add.s64 %rd6, %rd1, %rd5;
  ld.global.u32 %r3, [%rd6];
  setp.lt.u32 %p1, %r1, 5;
  add.s64 %rd7, %rd2, %rd3;
  @%p1 st.global.u32 [%rd7], %r3;
  @!%p1 bra skip;
  st.global.u32 [%rd7+128], %r2;
skip:
  ret;
}
`), "counted");
  const a = s.alloc(32 * 128), o = s.alloc(256);
  s.htod(a, new Uint32Array(32 * 32).map((_, k) => k));
  const take = () => JSON.parse(s.m.UTF8ToString(s.call("gpgpusim_counts_take")));
  const args = [["u64", a], ["u64", o]];

  // Off by default: nothing is counted.
  assert.equal(s.launch(f, 1, 32, args), 0);
  assert.deepEqual(take(), []);

  assert.equal(s.call("gpgpusim_counts_mode", 1), 0);
  assert.equal(s.launch(f, 2, 32, args), 0);
  const launches = take();
  assert.equal(launches.length, 1);
  assert.match(launches[0].kernel, /counted/);
  const row = (start, nth = 0) => launches[0].instructions.filter(r => r.ptx.trim().startsWith(start))[nth];
  const pick = r => [r.steps, r.active, r.idle, r.off, r.pieces, r.lines, r.space];
  // Two warps, one in each block. Neighbouring 4-byte values: 4 pieces of 32 bytes in one line of 128.
  assert.deepEqual(pick(row("ld.global.u32 %r2")), [2, 64, 0, 0, 8, 2, "global"]);
  // 128 bytes apart: each thread its own piece and line.
  assert.deepEqual(pick(row("ld.global.u32 %r3")), [2, 64, 0, 0, 64, 64, "global"]);
  // A guard switches 27 threads off; a branch leaves 27 threads waiting.
  assert.deepEqual(pick(row("@%p1 st.global")), [2, 10, 0, 54, 2, 2, "global"]);
  assert.deepEqual(pick(row("st.global.u32 [%rd7+128]")), [2, 10, 54, 0, 2, 2, "global"]);
  assert.deepEqual(pick(row("mov.u32")), [2, 64, 0, 0, 0, 0, ""]);
  assert.ok(row("mov.u32").ptxLine > 0);
  assert.deepEqual(launches[0].warps.map(w => w.warp), [0, 1]);
  // take() empties the counts; mode 0 ends counting.
  assert.deepEqual(take(), []);
  assert.equal(s.call("gpgpusim_counts_mode", 0), 0);
  assert.equal(s.launch(f, 1, 32, args), 0);
  assert.deepEqual(take(), []);
  // Counting changes no result.
  assert.deepEqual([...s.dtoh(Uint32Array, o, 64)].slice(0, 5), [0, 32, 64, 96, 128]);
  assert.deepEqual([...s.dtoh(Uint32Array, o, 64)].slice(32, 37), [0, 1, 2, 3, 4]);
});

// ---------------------------------------------------------------- 0023

it("0023", "the record of a timed launch: blocks on SMs, what each warp did in each cycle, and the caches", async () => {
  // A chain of n dependent float multiply-adds in each thread; with load,
  // then one read that waits for memory, and a barrier.
  const chain = (n, load = true) => header + `
.visible .entry chain(.param .u64 o_param)
{
  .reg .b64 %rd<4>;
  .reg .b32 %r<4>;
  .reg .f32 %f<2>;
  ld.param.u64 %rd1, [o_param];
  cvta.to.global.u64 %rd1, %rd1;
  mov.u32 %r1, %tid.x;
  cvt.rn.f32.u32 %f1, %r1;
${"  fma.rn.f32 %f1, %f1, 0f3F800347, 0f3F000000;\n".repeat(n)}  cvt.rzi.u32.f32 %r1, %f1;
` + (load ? `  mul.wide.u32 %rd2, %r1, 0;
  add.s64 %rd3, %rd1, %rd2;
  ld.global.u32 %r2, [%rd3];
  add.u32 %r2, %r2, %r1;
  bar.sync 0;
  st.global.u32 [%rd3+4], %r2;
` : `  st.global.u32 [%rd1], %r1;
`) + `  ret;
}
`;
  const timed = async (n, grid, block, load) => {
    const s = await newSim();
    const o = s.alloc(4096);
    s.ok("gpgpusim_timing_mode", 1, 0);
    assert.equal(s.launch(s.fn(s.load(chain(n, load)), "chain"), grid, block, [["u64", o]]), 0);
    const r = JSON.parse(s.m.UTF8ToString(s.call("gpgpusim_timing_take")));
    assert.equal(r.length, 1);
    return r[0];
  };
  // One warp, each in a fresh simulator: each dependent step takes 8 cycles
  // in this model GPU (the trial's hand count).
  const short = await timed(16, 1, 32, false), longer = await timed(80, 1, 32, false);
  assert.equal(longer.cycles - short.cycles, 64 * 8);
  const long = await timed(80, 1, 32, true);
  // Each of its instructions issued in a cycle of its own.
  const [w] = long.warps;
  assert.deepEqual([w.block, w.warp], [0, 0]);
  assert.equal(w.issued, long.threadInstructions / 32);
  assert.ok(w.value >= 80 * 7, `value ${w.value}`);   // waiting for the step before
  assert.ok(w.memory > 100, `memory ${w.memory}`);    // waiting for the load
  assert.deepEqual(long.blocks, [[0, w.sm, long.blocks[0][2], long.blocks[0][3]]]);
  assert.ok(long.blocks[0][3] > long.blocks[0][2]);
  // A warp's numbers cover its block from start to end: after its last
  // instruction it is "finishing" until the block's store is done.
  const span = (r, x) => { const b = r.blocks.find((b) => b[0] === x.block); return b[3] - b[2]; };
  const sum = (x) => x.issued + x.value + x.memory + x.turn + x.unit + x.barrier + x.instruction + x.finishing;
  assert.ok(w.finishing > 0);
  assert.equal(sum(w), span(long, w) + 1);  // both the first and the last cycle
  // The timeline: one letter for each cycle of the warp, on the SM of the
  // launch's first block.
  const [line] = long.timeline;
  assert.deepEqual([line.block, line.warp, line.sm], [0, 0, w.sm]);
  assert.match(line.steps, /^[.IVMTUBFE]+$/);
  assert.equal([...line.steps].filter((c) => c === "I").length, w.issued);
  // One read and one write of 4 bytes: two L1 accesses, and the read misses.
  const l1 = long.caches.l1.reduce((a, c) => a + c.accesses, 0);
  const l1Misses = long.caches.l1.reduce((a, c) => a + c.misses, 0);
  assert.deepEqual([l1, l1Misses], [2, 1]);
  assert.ok(long.caches.l2.accesses >= 1);

  // 8 blocks of 1,024 threads on 2 SMs: 2 fit on each at once, so the last
  // four start when the first finish. Warps of block 0 wait at the barrier.
  const many = await timed(16, 8, 1024, true);
  assert.equal(many.blockCount, 8);
  assert.equal(many.blocksPerSM, 2);
  assert.deepEqual(many.blocks.map((b) => b[0]).sort((a, b) => a - b), [0, 1, 2, 3, 4, 5, 6, 7]);
  const starts = many.blocks.map((b) => b[2]).sort((a, b) => a - b);
  const firstEnd = Math.min(...many.blocks.map((b) => b[3]));
  assert.ok(starts[3] < firstEnd && starts[4] >= firstEnd, JSON.stringify(many.blocks));
  assert.equal(many.warps.length, 256);
  assert.ok(many.warps.some((x) => x.barrier > 0));
  assert.ok(many.warps.every((x) => x.issued === many.warps[0].issued));
  assert.equal(many.timeline.length, 16);
  for (const x of many.warps) assert.equal(sum(x), span(many, x) + 1, JSON.stringify(x));
  for (const c of [...many.caches.l1, many.caches.l2])
    assert.equal(c.hits + c.misses + c.onTheWay, c.accesses);

  // The L2 keeps lines from launch to launch; switching timing on empties it.
  const s = await newSim();
  const o = s.alloc(4096);
  const f2 = s.fn(s.load(chain(1)), "chain");
  const l2 = () => {
    assert.equal(s.launch(f2, 1, 32, [["u64", o]]), 0);
    return JSON.parse(s.m.UTF8ToString(s.call("gpgpusim_timing_take")))[0].caches.l2.misses;
  };
  s.ok("gpgpusim_timing_mode", 1, 0);
  const first = l2();
  assert.ok(first > 0);
  assert.equal(l2(), 0);
  s.ok("gpgpusim_timing_mode", 1, 0);
  assert.equal(l2(), first);
  // Blocks go to the SMs in turn, from launch to launch: the timeline follows
  // the first block, so each one-block launch has one.
  for (const r of [0, 1].map(() => { assert.equal(s.launch(f2, 1, 32, [["u64", o]]), 0);
    return JSON.parse(s.m.UTF8ToString(s.call("gpgpusim_timing_take")))[0]; }))
    assert.deepEqual([r.timeline.length, r.timeline[0].sm], [1, r.blocks[0][1]]);
  // Functional again: nothing more in the record.
  s.ok("gpgpusim_timing_mode", 0, 0);
  assert.equal(s.launch(s.fn(s.load(chain(1)), "chain"), 1, 32, [["u64", o]]), 0);
  assert.equal(s.m.UTF8ToString(s.call("gpgpusim_timing_take")), "[]");

  // A warp that waits for its atomics waits for memory.
  {
    const s = await newSim();
    const o = s.alloc(4096);
    const f = s.fn(s.load(header + `
.visible .entry adds(.param .u64 o_param)
{
  .reg .pred %p<2>;
  .reg .b64 %rd<2>;
  .reg .b32 %r<4>;
  ld.param.u64 %rd1, [o_param];
  cvta.to.global.u64 %rd1, %rd1;
  mov.u32 %r1, 0;
LOOP:
  atom.global.add.u32 %r2, [%rd1], 1;
  add.u32 %r1, %r1, 1;
  setp.lt.u32 %p1, %r1, 20;
  @%p1 bra LOOP;
  ret;
}
`), "adds");
    s.ok("gpgpusim_timing_mode", 1, 0);
    assert.equal(s.launch(f, 1, 128, [["u64", o]]), 0);
    const [r] = JSON.parse(s.m.UTF8ToString(s.call("gpgpusim_timing_take")));
    for (const x of r.warps) assert.ok(x.memory > x.unit + x.turn, JSON.stringify(x));
  }

  // Dynamic shared memory counts in the model as in blocksPerSM: with 47 KB
  // for each block, 3 fit on an SM, so blocks 7 and 8 wait for one to end.
  {
    const s = await newSim();
    const o = s.alloc(4096);
    const f = s.fn(s.load(chain(4)), "chain");
    s.ok("gpgpusim_timing_mode", 1, 0);
    assert.equal(s.launch(f, 8, 64, [["u64", o]], {shared: 47 * 1024}), 0);
    const [r] = JSON.parse(s.m.UTF8ToString(s.call("gpgpusim_timing_take")));
    assert.equal(r.blocksPerSM, 3);
    const starts = r.blocks.map((b) => b[2]).sort((a, b) => a - b);
    const firstEnd = Math.min(...r.blocks.map((b) => b[3]));
    assert.ok(starts[5] < firstEnd && starts[6] >= firstEnd, JSON.stringify(r.blocks));
  }

  // A long name (Numba's are often 200 characters and more) keeps the record whole.
  {
    const s = await newSim();
    const o = s.alloc(4096);
    const name = "_ZN8__main__" + "x".repeat(290);
    const f = s.fn(s.load(chain(1).replace(".entry chain(", `.entry ${name}(`)), name);
    s.ok("gpgpusim_timing_mode", 1, 0);
    assert.equal(s.launch(f, 1, 32, [["u64", o]]), 0);
    const [r] = JSON.parse(s.m.UTF8ToString(s.call("gpgpusim_timing_take")));
    assert.deepEqual([r.kernel, r.finished, r.stopped], [name, true, false]);
  }
});

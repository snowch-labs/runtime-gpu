// SPDX-License-Identifier: MIT
// Trial 2: runs every check and prints one JSON line for each run.
//   GPGPUSIM_ARTIFACTS=DIR node tests/timing-trial/run.mjs [SECTION...]
import { readFileSync } from "node:fs";
import { newSim, numbaArray } from "./sim.mjs";
import { chain, reads, matmul } from "./kernels.mjs";
import { modelConfig } from "./model-gpu.mjs";

const config = modelConfig();
const only = process.argv.slice(2);
const want = (s) => !only.length || only.includes(s);
const rows = [];
const say = (row) => { rows.push(row); console.log(JSON.stringify(row)); };
const mb = (b) => Math.round(b / 2 ** 20);

// One fresh simulator for each run, as a page does for a changed program.
async function run({ ptx, grid, block, args, timing = 1, limit = 5_000_000 }) {
  const s = (await newSim({ config })).start();
  const f = s.entry(ptx);
  const a = args(s);
  s.timing(timing, limit);
  const t0 = performance.now();
  const r = s.launch(f, grid, block, a.params);
  const ms = performance.now() - t0;
  const report = timing ? s.timingTake()[0] : null;
  return { r, ms: Math.round(ms), heapMB: mb(s.heapBytes()), rssMB: mb(process.memoryUsage().rss), report, result: a.result() };
}
const same = (x, y) => x.length === y.length && x.every((v, i) => Object.is(v, y[i]));

// A: a dependent chain of 64 multiply-adds; 1 to 32 warps in one block (one SM).
const chainArgs = (n) => (s) => { const d = s.alloc(n * 4); return { params: [["u64", d]], result: () => s.get(Float32Array, d, n) }; };
if (want("chain")) for (const warps of [1, 2, 4, 8, 12, 16, 32]) {
  const n = warps * 32, base = await run({ ptx: chain(64), grid: 1, block: n, args: chainArgs(n), timing: 0 });
  const t = await run({ ptx: chain(64), grid: 1, block: n, args: chainArgs(n) });
  say({ check: "chain", warps, cycles: t.report.cycles, ms: t.ms, sameResult: same(base.result, t.result), r: t.r });
}

// B: reads by one warp. stride 1: neighbours; stride 32: one line per thread.
const readArgs = (n) => (s) => {
  const a = s.put(Float32Array.from({ length: 64 * 1024 }, (_, i) => (i % 97) / 4)), o = s.alloc(n * 4);
  return { params: [["u64", a], ["u64", o]], result: () => s.get(Float32Array, o, n) };
};
if (want("reads")) for (const [name, ptx] of [
  ["once, neighbours", reads(1, 1)], ["twice, same address", reads(2, 1, 0)],
  ["twice, a line 16 KB away", reads(2, 1, 4096)], ["once, stride 32", reads(1, 32)]]) {
  const base = await run({ ptx, grid: 1, block: 32, args: readArgs(32), timing: 0 });
  const t = await run({ ptx, grid: 1, block: 32, args: readArgs(32) });
  say({ check: "reads", name, cycles: t.report.cycles, sameResult: same(base.result, t.result), r: t.r });
}

// C: blocks of 1,024 threads wait for a place: at most 2 fit on an SM (2,048 threads).
if (want("blocks")) for (const grid of [1, 2, 4, 8]) {
  const n = grid * 1024, t = await run({ ptx: chain(64), grid, block: 1024, args: chainArgs(n) });
  say({ check: "blocks", grid, cycles: t.report.cycles, ms: t.ms, r: t.r });
}

// D: determinism: the same run twice, each in a fresh simulator.
if (want("again")) for (const [name, ptx, block] of [["chain 8 warps", chain(64), 256], ["matmul 32", matmul(32), [32, 32]]]) {
  const args = name.startsWith("chain") ? chainArgs(256) : mmArgs(32);
  const x = await run({ ptx, grid: 1, block, args }), y = await run({ ptx, grid: 1, block, args });
  say({ check: "again", name, cycles: [x.report.cycles, y.report.cycles], sameResult: same(x.result, y.result) });
}

// E: limits: 1,024 threads of heavier kernels. Time and memory.
function mmArgs(n) {
  return (s) => {
    const a = s.put(Float32Array.from({ length: n * n }, (_, i) => (i % 7) - 3));
    const b = s.put(Float32Array.from({ length: n * n }, (_, i) => (i % 5) - 2)), o = s.alloc(n * n * 4);
    return { params: [["u64", a], ["u64", b], ["u64", o]], result: () => s.get(Float32Array, o, n * n) };
  };
}
if (want("limits")) {
  // A lesson kernel as Numba compiled it: the PTX of "double" from the course's
  // ready-made kernels, in a file named by NUMBA_DOUBLE_PTX (left out without it).
  const double = process.env.NUMBA_DOUBLE_PTX ? readFileSync(process.env.NUMBA_DOUBLE_PTX, "utf8") : null;
  const dArgs = (n) => (s) => { const d = s.put(Int32Array.from({ length: n }, (_, i) => i - 7)); return { params: numbaArray(d, n, 4), result: () => s.get(Int32Array, d, n) }; };
  for (const [name, ptx, grid, block, args] of [
    ["lesson kernel 'double' (Numba), 1 x 1,024", double, 1, 1024, dArgs(1024)],
    ["matmul 32 x 32, 1 x (32, 32)", matmul(32), 1, [32, 32], mmArgs(32)],
    ["matmul 32 x 32, 4 x (32, 8)", matmul(32), 4, [32, 8], mmArgs(32)],
    ["chain of 512, 1 x 1,024", chain(512), 1, 1024, chainArgs(1024)],
    ["matmul 64 x 64, 4 x (64, 16): 4,096 threads", matmul(64), 4, [64, 16], mmArgs(64)],
  ]) {
    if (!ptx) continue;
    const base = await run({ ptx, grid, block, args, timing: 0 });
    const t = await run({ ptx, grid, block, args });
    say({ check: "limits", name, cycles: t.report.cycles, instructions: t.report.instructions, ms: t.ms, functionalMs: base.ms, heapMB: t.heapMB, rssMB: t.rssMB, sameResult: same(base.result, t.result), r: t.r });
  }
}

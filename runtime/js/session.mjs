// SPDX-License-Identifier: MIT
// Runs programs, and gives Numba the PTX of each kernel. It does not know the browser:
// worker.mjs gives it Python and the compiler, and the tests give it others.
//
// Numba asks for PTX in the middle of a program and cannot wait. The compiler is slow to load
// and lives in a worker of its own, so its answer comes later. So when a kernel has no PTX yet,
// the program is stopped there and its output is dropped. The kernel is compiled, and the
// program starts again from its first line. The learner sees the last start only.
import { readyEntry, readyPtx } from "./ready-ptx.mjs";

// How many kernels one run may add. A program that makes new ones for ever ends with a message.
export const MAX_NEW_KERNELS = 200;

export function checkReady(entries) {
  if (entries === undefined) return {};
  if (!entries || typeof entries !== "object" || Array.isArray(entries) ||
      Object.values(entries).some(ptx => typeof ptx !== "string")) {
    throw Error("ready must be the entries that a run with entries: true gave.");
  }
  return entries;
}

// getCompiler() gives compile(ir), which answers with PTX or with a promise of it.
export function session({ getCompiler, now = () => performance.now() }) {
  const ready = {}, made = {}, failed = {};
  let wanted, used, direct;
  // The function that Numba calls for each kernel.
  const ptxFor = ir => {
    const given = readyPtx(ready, ir), here = given ?? readyPtx(made, ir);
    if (here !== undefined) {
      used[given === undefined ? "compiled" : "ready"]++;
      used.entries.set(...readyEntry(ir, here));
      return here;
    }
    const old = readyPtx(failed, ir);
    if (old !== undefined) throw Error(old);
    if (direct) {                       // the compiler is in this worker and answers at once
      const ptx = direct(ir);
      used.compiled++;
      used.entries.set(...readyEntry(ir, ptx));
      return ptx;
    }
    wanted = ir;
    throw Error("This kernel has no PTX yet.");
  };
  return {
    ptxFor,
    // Entries that a course made when it was built.
    add(entries) { Object.assign(ready, checkReady(entries)); },
    // From now on compile(ir) answers at once, so no program starts twice.
    useDirect(compile) { direct = compile; },
    // attempt() runs the program once and gives its result.
    async run(attempt) {
      let compilerMs = 0;
      for (let starts = 1; ; starts++) {
        wanted = undefined;
        used = { ready: 0, compiled: 0, entries: new Map() };
        let result, error;
        try { result = attempt(); } catch (e) { error = e; }
        // A program can catch the error. So "wanted" decides, not the result.
        if (wanted === undefined || error?.fatal) {
          if (error) throw error;
          return { result, kernels: { ready: used.ready, compiled: used.compiled, starts, compilerMs: Math.round(compilerMs) },
            entries: Object.fromEntries(used.entries) };
        }
        if (starts > MAX_NEW_KERNELS) throw Error(`This program needs more than ${MAX_NEW_KERNELS} different kernels. That is too many for the browser.`);
        const ir = wanted, begin = now();
        const compile = await getCompiler();
        // Loading can have brought a compiler that answers at once.
        if (!direct) {
          try {
            const [key, ptx] = readyEntry(ir, await compile(ir));
            made[key] = ptx;
          } catch (e) {
            if (e?.compiler) throw e;     // the compiler itself is gone, so the kernel is not to blame
            failed[readyEntry(ir, "")[0]] = String(e?.message ?? e);
          }
        }
        compilerMs += now() - begin;
      }
    },
  };
}

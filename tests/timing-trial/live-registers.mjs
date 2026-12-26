// SPDX-License-Identifier: MIT
// Trial 2: a prototype of the register count by liveness (assessment,
// section 14). For each .entry: split the PTX into basic blocks, work
// backwards from uses to definitions until nothing changes, and take the
// largest number of values alive at one time. A 64-bit value counts as 2;
// predicates are counted apart. It does not claim NVIDIA's real allocation.
//   node live-registers.mjs FILE.ptx...
import { readFileSync } from "node:fs";

const NO_DEST = /^(st|bra|ret|exit|bar|barrier|membar|fence|red|call|trap|brkpt|prefetch|cp\.async\.wait|nanosleep)\b/;

export function liveRegisters(ptx) {
  const out = [];
  for (const m of ptx.matchAll(/\.entry\s+([^\s(]+)\s*\([^)]*\)\s*\{([\s\S]*?)\n\}/g)) {
    const [, name, body] = m;
    const width = new Map();  // register prefix -> 1, 2 or "p"
    const lines = body.split("\n").map((l) => l.replace(/\/\/.*$/, "").trim()).filter(Boolean);
    const insts = [], labels = new Map();
    for (const line of lines) {
      if (line.startsWith(".reg")) {
        for (const d of line.matchAll(/\.reg\s+\.(\w+)\s+%(\w+?)(?:<\d+>)?\s*;/g)) width.set(d[2], d[1] === "pred" ? "p" : /64$/.test(d[1]) ? 2 : 1);
        continue;
      }
      if (line.startsWith(".") || line.startsWith("{") || line.startsWith("}")) continue;
      for (const stmt of line.split(";").map((x) => x.trim()).filter(Boolean)) {
        const l = /^(\$?[\w$]+):\s*(.*)$/.exec(stmt);
        let s = stmt;
        if (l) { labels.set(l[1], insts.length); s = l[2]; if (!s) continue; }
        let guard = null;
        const g = /^@!?(%\w+)\s+(.*)$/.exec(s);
        if (g) { guard = g[1]; s = g[2]; }
        const op = s.split(/\s+/)[0];
        const rest = s.slice(op.length);
        const regs = [...rest.matchAll(/%[A-Za-z_]\w*/g)].map((x) => x[0]).filter((r) => width.has(regPrefix(r)));
        let defs = [];
        if (!NO_DEST.test(op) && regs.length) {
          const first = rest.trim();
          const vec = /^\{([^}]*)\}/.exec(first);
          if (vec) defs = [...vec[1].matchAll(/%\w+/g)].map((x) => x[0]);
          else {
            const pair = /^(%\w+)\s*\|\s*(%\w+)/.exec(first);   // setp ... %p|%q
            defs = pair ? [pair[1], pair[2]] : [regs[0]];
          }
        }
        const uses = new Set(regs);
        // a register that is only written here is not read (unless it is also an input)
        for (const d of defs) if (regs.filter((r) => r === d).length === 1) uses.delete(d);
        if (guard) uses.add(guard);
        const target = op.startsWith("bra") ? (/([\w$]+)\s*$/.exec(rest) || [])[1] : null;
        insts.push({ op, defs, uses: [...uses], guard, target, ends: op.startsWith("bra") || op === "ret" || op === "exit" });
      }
    }
    function regPrefix(r) { return r.slice(1).replace(/\d+$/, ""); }
    const weight = (set) => {
      let gp = 0, pred = 0;
      for (const r of set) { const w = width.get(regPrefix(r)); if (w === "p") pred++; else gp += w; }
      return { gp, pred };
    };
    // successors of each instruction
    const succ = insts.map((ins, i) => {
      const s = [];
      if (ins.target && labels.has(ins.target)) s.push(labels.get(ins.target));
      if (!(ins.ends && !ins.guard) && i + 1 < insts.length) s.push(i + 1);
      if (ins.op.startsWith("bra") && ins.guard && i + 1 < insts.length && !s.includes(i + 1)) s.push(i + 1);
      return s;
    });
    const liveIn = insts.map(() => new Set());
    for (let changed = true; changed;) {
      changed = false;
      for (let i = insts.length - 1; i >= 0; i--) {
        const outSet = new Set();
        for (const j of succ[i]) for (const r of liveIn[j]) outSet.add(r);
        const inSet = new Set(outSet);
        for (const d of insts[i].defs) inSet.delete(d);
        for (const u of insts[i].uses) inSet.add(u);
        if (inSet.size !== liveIn[i].size) { liveIn[i] = inSet; changed = true; }
      }
    }
    let gp = 0, pred = 0;
    insts.forEach((ins, i) => {
      const at = new Set();
      for (const j of succ[i]) for (const r of liveIn[j]) at.add(r);
      for (const d of ins.defs) at.add(d);       // a value written here is alive here
      for (const r of liveIn[i]) at.add(r);
      const w = weight(at); gp = Math.max(gp, w.gp); pred = Math.max(pred, w.pred);
    });
    let declared = 0;
    for (const d of body.matchAll(/\.reg\s+\.(\w+)\s+%\w+?(?:<(\d+)>)?\s*;/g)) if (d[1] !== "pred") declared += d[2] ? +d[2] : 1;
    out.push({ name, instructions: insts.length, calls: insts.some((x) => x.op.startsWith("call")), declared, live: gp, livePredicates: pred });
  }
  return out;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  for (const file of process.argv.slice(2)) for (const r of liveRegisters(readFileSync(file, "utf8")))
    console.log(JSON.stringify({ file: file.split("/").pop(), ...r, name: undefined }));
}

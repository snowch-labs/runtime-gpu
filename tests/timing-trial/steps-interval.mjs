// SPDX-License-Identifier: MIT
// Trial 2: see RESULT.md.
import { newSim } from "./sim.mjs";
import { chain } from "./kernels.mjs";
import { modelConfig } from "./model-gpu.mjs";
for (const [label, extra] of [["initiation 2 (served)", {}], ["initiation 1", { "-ptx_opcode_initiation_fp": "1,1,1,1,4" }], ["initiation 4", { "-ptx_opcode_initiation_fp": "4,4,4,4,4" }]]) {
  const config = modelConfig(extra), out = [];
  for (const warps of [4, 8, 16, 20, 24, 32]) {
    const c = [];
    for (const len of [64, 128]) {
      const s = (await newSim({ config })).start(); const f = s.entry(chain(len)); const d = s.alloc(warps * 128);
      s.timing(1, 0); s.launch(f, 1, warps * 32, [["u64", d]]); c.push(s.timingTake()[0].cycles);
    }
    out.push(`${warps / 4}/sched:${(c[1] - c[0]) / 64}`);
  }
  console.log(label, out.join("  "));
}

// SPDX-License-Identifier: MIT
// Trial 2: see RESULT.md.
import { newSim } from "./sim.mjs";
import { chain } from "./kernels.mjs";
import { modelConfig } from "./model-gpu.mjs";
const config = modelConfig();
for (const declared of [0, 40, 100]) {
  const ptx = chain(16).replace(".reg .f32 %f<4>;", `.reg .f32 %f<4>;\n  ${declared ? `.reg .b32 %x<${declared}>;` : ""}`);
  for (const timing of [0, 1]) {
    const s = (await newSim({ config })).start(); const f = s.entry(ptx); const d = s.alloc(4096);
    s.timing(timing, 200000); const r = s.launch(f, 1, 1024, [["u64", d]]);
    console.log(`declared +${declared}: ${timing ? "timing" : "functional"} r=${r}`, timing ? JSON.stringify(s.timingTake()[0] ?? null).replace(/"kernel":"\w+",/, "") : "", s.chatter.filter(l => /CTA\/core|limited by|error/i.test(l)).join(" | "));
  }
}

// SPDX-License-Identifier: MIT
// Trial 2: see RESULT.md.
import { newSim } from "./sim.mjs";
import { chain } from "./kernels.mjs";
import { modelConfig } from "./model-gpu.mjs";
const config = modelConfig();
for (const warps of [1, 2, 4, 5, 8, 9, 16, 17, 24, 32]) {
  const c = [];
  for (const len of [0, 64, 128]) {
    const s = (await newSim({ config })).start(); const f = s.entry(chain(len)); const d = s.alloc(warps * 128);
    s.timing(1, 0); s.launch(f, 1, warps * 32, [["u64", d]]); c.push(s.timingTake()[0].cycles);
  }
  console.log(`warps ${warps} (${Math.ceil(warps / 4)} per scheduler): cycles ${c.join(" / ")}; per step ${(c[2] - c[1]) / 64}`);
}

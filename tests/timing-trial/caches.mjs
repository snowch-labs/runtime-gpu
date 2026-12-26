// SPDX-License-Identifier: MIT
// Trial 2: see RESULT.md.
import { newSim } from "./sim.mjs";
import { reads } from "./kernels.mjs";
import { modelConfig } from "./model-gpu.mjs";
const config = modelConfig();
for (const [name, ptx] of [["once", reads(1, 1)], ["twice, same address", reads(2, 1, 0)], ["twice, line 16 KB away", reads(2, 1, 4096)], ["once, stride 32", reads(1, 32)]]) {
  const s = (await newSim({ config, env: { GPU_TIMING_STATS: "1" } })).start(); const f = s.entry(ptx);
  const a = s.put(new Float32Array(65536)), o = s.alloc(128);
  s.timing(1, 0); s.launch(f, 1, 32, [["u64", a], ["u64", o]]);
  const st = s.chatter.slice(s.chatter.indexOf("TIMING-STATS-BEGIN"));
  const pick = (re) => (st.find((l) => re.test(l)) || "").trim();
  console.log(name, "|", s.timingTake()[0].cycles, "cycles |", pick(/L1D_total_cache_accesses/), "|", pick(/L1D_total_cache_misses/), "|", pick(/L2_total_cache_accesses/), "|", pick(/L2_total_cache_misses/));
}

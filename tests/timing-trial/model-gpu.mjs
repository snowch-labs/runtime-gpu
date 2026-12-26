// SPDX-License-Identifier: MIT
// The trial's small model GPU: the served configuration (2 SMs, 2 memory
// channels) with the changes below. Each change is listed with its reason.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { dir } from "./sim.mjs";

export const changes = {
  "-gpgpu_kernel_launch_latency": ["0", "5,000 cycles of waiting before each kernel would hide what the kernel does"],
  "-gpgpu_runtime_stat": ["1000000000", "statistics printed only every 10^9 cycles, not every 500 (0 divides by zero)"],
  "-gpgpu_memlatency_stat": ["0", "no latency histograms"],
  "-enable_ptx_file_line_stats": ["0", "no statistics file"],
  "-gpgpu_cache:dl2": ["S:32:128:8,L:B:m:L:X,A:192:4,32:0,32", "a small L2: 32 KB in each of the 8 parts, 256 KB in all"],
};

export function modelConfig(extra = {}) {
  const all = { ...Object.fromEntries(Object.entries(changes).map(([k, [v]]) => [k, v])), ...extra };
  const seen = new Set();
  const lines = readFileSync(resolve(dir, "gpgpusim.config"), "utf8").split("\n").map((line) => {
    const key = line.trim().split(/\s+/)[0];
    if (key in all) { seen.add(key); return `${key} ${all[key]}`; }
    return line;
  });
  for (const key of Object.keys(all)) if (!seen.has(key)) lines.push(`${key} ${all[key]}`);
  return lines.join("\n");
}

// SPDX-License-Identifier: MIT
// Successful launches only. With cycles: true each launch also has the cycles of the model GPU.
export const launchReportVersion = 1;

export function normalizeDimensions(value) {
  const parts = Array.isArray(value) ? value : [value];
  if (!parts.length || parts.length > 3 || parts.some(n => !Number.isSafeInteger(n) || n < 1 || n > 1 << 20))
    throw new Error('Use up to three positive launch dimensions.');
  return [...parts, 1, 1].slice(0, 3);
}

export function launchRecord(ordinal, kernel, grid, block) {
  grid = normalizeDimensions(grid);
  block = normalizeDimensions(block);
  const totalThreads = [...grid, ...block].reduce((n, part) => n * part, 1);
  if (!Number.isSafeInteger(ordinal) || ordinal < 1 || typeof kernel !== 'string' || !kernel ||
      !Number.isSafeInteger(totalThreads)) throw new Error('Invalid launch observation.');
  return {ordinal, kernel, grid, block, totalThreads};
}

export function snapshotLaunches(launches) {
  return {version:launchReportVersion, launches:launches.map(r=>launchRecord(r.ordinal,r.kernel,r.grid,r.block))};
}

// The counts of one launch, from a run with counts: true (INTERFACE.md, "Counts").
// They are counts in the simulated GPU, never times. Gives a copy, or null.
export const countKeys = Object.freeze(['warpSteps', 'active', 'idle', 'off', 'requests', 'cacheLines']);
const count = n => Number.isSafeInteger(n) && n >= 0;
const countRow = row => row && typeof row === 'object' && countKeys.every(k => count(row[k]));
export function validateCounts(counts) {
  if (counts?.version !== 1 || !Array.isArray(counts.lines) || !Array.isArray(counts.warps) || !countRow(counts.other)) return null;
  let last = 0;
  for (const row of counts.lines) {
    if (!countRow(row) || !Number.isSafeInteger(row.line) || row.line <= last) return null;
    last = row.line;
  }
  for (const warp of counts.warps) {
    if (!count(warp?.warp) || !warp.lines || typeof warp.lines !== 'object' || Array.isArray(warp.lines)) return null;
    for (const [line, values] of Object.entries(warp.lines))
      if (!/^[1-9]\d*$/.test(line) || !Array.isArray(values) || values.length !== countKeys.length || !values.every(count)) return null;
  }
  const pick = row => Object.fromEntries(countKeys.map(k => [k, row[k]]));
  return {version:1, lines:counts.lines.map(row=>({line:row.line, ...pick(row)})), other:pick(counts.other),
    warps:counts.warps.map(w=>({warp:w.warp, lines:Object.fromEntries(Object.entries(w.lines).map(([l,v])=>[l,[...v]]))}))};
}

// The cycles of one launch, from a run with cycles: true (INTERFACE.md, "Cycles").
// They are cycles of this model GPU, not times of a real GPU. Gives a copy, or null.
export const warpStates = Object.freeze(['issued', 'value', 'memory', 'turn', 'unit', 'barrier', 'instruction', 'finishing']);
const cacheKeys = ['accesses', 'hits', 'misses', 'onTheWay'];
const cacheRow = c => c && typeof c === 'object' && cacheKeys.every(k => count(c[k])) &&
  c.hits + c.misses + c.onTheWay === c.accesses;
export function validateCycles(cycles) {
  if (cycles?.version !== 1) return null;
  const top = ['cycles', 'threadInstructions', 'registers', 'blocksPerSM', 'sms', 'blockCount'];
  if (!top.every(k => count(cycles[k])) || !Array.isArray(cycles.blocks) || !Array.isArray(cycles.warps) ||
      !Array.isArray(cycles.timeline) || !Array.isArray(cycles.caches?.l1) || !cacheRow(cycles.caches?.l2)) return null;
  for (const b of cycles.blocks)
    if (!b || !['block', 'sm', 'start', 'end'].every(k => count(b[k])) || b.sm >= cycles.sms || b.end < b.start ||
        b.end > cycles.cycles) return null;
  for (const w of cycles.warps) {
    if (!w || !['block', 'warp', 'sm', ...warpStates].every(k => count(w[k])) || w.sm >= cycles.sms) return null;
    // A warp's numbers add up to the cycles of its block, both ends included.
    const b = cycles.blocks.find(b => b.block === w.block);
    if (b && warpStates.reduce((n, k) => n + w[k], 0) !== b.end - b.start + 1) return null;
  }
  for (const t of cycles.timeline)
    if (!t || !count(t.block) || !count(t.warp) || !count(t.sm) || t.sm >= cycles.sms || typeof t.steps !== 'string' ||
        !/^[.IVMTUBFE]*$/.test(t.steps)) return null;
  if (cycles.caches.l1.length !== cycles.sms || !cycles.caches.l1.every(cacheRow)) return null;
  const pickCache = c => Object.fromEntries(cacheKeys.map(k => [k, c[k]]));
  return {version:1, ...Object.fromEntries(top.map(k => [k, cycles[k]])),
    blocks:cycles.blocks.map(b=>({block:b.block, sm:b.sm, start:b.start, end:b.end})),
    warps:cycles.warps.map(w=>Object.fromEntries(['block', 'warp', 'sm', ...warpStates].map(k => [k, w[k]]))),
    timeline:cycles.timeline.map(t=>({block:t.block, warp:t.warp, sm:t.sm, steps:t.steps})),
    caches:{l1:cycles.caches.l1.map(pickCache), l2:pickCache(cycles.caches.l2)}};
}

// Treat missing, malformed, legacy or mismatched records as unavailable rather than
// interpreting them as zero launches. Copy arrays at each ownership boundary.
export function validateLaunchReport(report, count) {
  if (report?.version !== launchReportVersion || !Array.isArray(report.launches) ||
      (count !== undefined && count !== report.launches.length)) return null;
  try {
    const launches = report.launches.map((r,i)=>{
      if (r.ordinal !== i+1 || !Array.isArray(r.grid) || r.grid.length !== 3 ||
          !Array.isArray(r.block) || r.block.length !== 3) throw new Error('Invalid dimensions or order');
      const copy = launchRecord(r.ordinal,r.kernel,r.grid,r.block);
      if (copy.totalThreads !== r.totalThreads) throw new Error('Invalid total');
      // Counts that do not pass are left out; the launch itself still counts.
      const counts = r.counts === undefined ? null : validateCounts(r.counts);
      const cycles = r.cycles === undefined ? null : validateCycles(r.cycles);
      return {...copy, ...(counts ? {counts} : {}), ...(cycles ? {cycles} : {})};
    });
    return {version:launchReportVersion, launches};
  } catch { return null; }
}

export function bindLaunchReport(reply, runId) {
  if (!runId || reply.runId !== runId || reply.error || reply.programError || reply.cancelled ||
      !Number.isSafeInteger(reply.launched) || reply.launched < 0) return null;
  const report = validateLaunchReport(reply.launchReport,reply.launched);
  return report ? {...report,runId} : null;
}

export function observationState({busy,failure,cancelled,result},source,caseId) {
  if (busy) return {state:'pending'};
  if (failure) return {state:'failed'};
  if (cancelled) return {state:'cancelled'};
  if (!result) return {state:'empty'};
  if (result.source !== source || result.caseId !== caseId) return {state:'stale'};
  if (result.error) return {state:'failed'};
  if (!result.runId || result.runId !== result.launchReport?.runId) return {state:'unavailable'};
  const report = validateLaunchReport(result.launchReport);
  return report ? {state:report.launches.length?'observed':'zero',launches:report.launches} : {state:'unavailable'};
}

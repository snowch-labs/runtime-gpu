// SPDX-License-Identifier: MIT
// Successful functional launches only. There are no scheduling or timing fields.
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
      return counts ? {...copy, counts} : copy;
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

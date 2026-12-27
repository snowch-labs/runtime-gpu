// SPDX-License-Identifier: MIT
// Extracted from the Python course tests/launch-observation.test.mjs (first
// test, unchanged). The second test drives that course's Lesson 2 page and
// stays in the course.
import assert from 'node:assert/strict';
import {test} from 'node:test';
import {normalizeDimensions,launchRecord,snapshotLaunches,validateLaunchReport,validateCounts,validateCycles,bindLaunchReport,observationState} from '../runtime/js/launch-observation.mjs';

test('dimensions, schema, safe counts, identity, snapshots and terminal states',()=>{
  assert.deepEqual(normalizeDimensions(2),[2,1,1]);
  assert.deepEqual(normalizeDimensions([2,3]),[2,3,1]);
  assert.deepEqual(normalizeDimensions([2,3,4]),[2,3,4]);
  for(const value of [[],[0],[1.2],[1,2,3,4],['2'],[Infinity],[-1],[2**20+1]])assert.throws(()=>normalizeDimensions(value));
  assert.throws(()=>launchRecord(1,'k',[4096,4096,4096],[4096,4096,4096]));
  const grid=[2],r=launchRecord(1,'k',grid,[2]); grid[0]=9;
  assert.deepEqual(r,{ordinal:1,kernel:'k',grid:[2,1,1],block:[2,1,1],totalThreads:4});
  const report=snapshotLaunches([r,launchRecord(2,'other',[1],[4])]);r.grid[0]=9;
  assert.equal(report.launches[0].grid[0],2);
  const reply={runId:'run-1',launched:2,launchReport:report};
  const bound=bindLaunchReport(reply,'run-1');assert.equal(bound.runId,'run-1');
  report.launches[0].grid[0]=9;assert.equal(bound.launches[0].grid[0],2);
  assert.equal(bindLaunchReport(reply,'run-2'),null);
  assert.equal(bindLaunchReport(reply,'run-1'),null);
  const good={...reply,launchReport:bound};
  for(const extra of [{error:'failure'},{programError:true},{cancelled:true},{launched:1}])assert.equal(bindLaunchReport({...good,...extra},'run-1'),null);
  assert.equal(validateLaunchReport({...bound,version:2}),null);
  assert.equal(validateLaunchReport({...bound,launches:[{...bound.launches[0],ordinal:2}]}),null);
  assert.equal(validateLaunchReport({...bound,launches:[{...bound.launches[0],grid:[2]}]}),null);
  const result={source:'a',caseId:'three',runId:'run-1',launchReport:bound};
  const state=(more={},source='a',caseId='three')=>observationState({result,...more},source,caseId).state;
  assert.equal(state(),'observed');assert.equal(state({},'b'),'stale');assert.equal(state({},'a','old'),'stale');
  for(const [props,expected] of [[{busy:true},'pending'],[{failure:true},'failed'],[{cancelled:true},'cancelled'],[{result:null},'empty'],[{result:{...result,error:true}},'failed'],[{result:{...result,runId:'other'}},'unavailable'],[{result:{source:'a',caseId:'three'}},'unavailable'],[{result:{...result,launchReport:{version:1,runId:'run-1',launches:[]}}},'zero']])assert.equal(state(props),expected);
});


test('counts of a launch: kept when well formed, left out when not',()=>{
  // From a run of copy_column, a kernel that reads one column of a 32 x 32 array (patch 0022).
  const counts={"version":1,"lines":[{"line":12,"warpSteps":5,"active":160,"idle":0,"off":0,"requests":0,"cacheLines":0},{"line":14,"warpSteps":7,"active":224,"idle":0,"off":0,"requests":0,"cacheLines":0},{"line":15,"warpSteps":7,"active":224,"idle":0,"off":0,"requests":36,"cacheLines":33}],"other":{"warpSteps":0,"active":0,"idle":0,"off":0,"requests":0,"cacheLines":0},"warps":[{"warp":0,"lines":{"12":[5,160,0,0,0,0],"14":[7,224,0,0,0,0],"15":[7,224,0,0,36,33]}}]};
  const launch={ordinal:1,kernel:'copy_column',grid:[1,1,1],block:[32,1,1],totalThreads:32};
  const report=validateLaunchReport({version:1,launches:[{...launch,counts}]});
  assert.deepEqual(report.launches[0].counts,counts);
  counts.lines[0].active=0;assert.notEqual(report.launches[0].counts.lines[0].active,0);
  assert.deepEqual(validateCounts(counts).lines.map(r=>r.line),[12,14,15]);
  for(const bad of [{...counts,version:2},{...counts,lines:[counts.lines[1],counts.lines[0]]},{...counts,lines:[{...counts.lines[0],idle:-1}]},
    {...counts,other:{}},{...counts,warps:[{warp:0,lines:{x:[0,0,0,0,0,0]}}]},{...counts,warps:[{warp:0,lines:{'3':[1,2]}}]}]) {
    assert.equal(validateCounts(bad),null);
    assert.deepEqual(validateLaunchReport({version:1,launches:[{...launch,counts:bad}]}).launches[0],launch);
  }
  assert.deepEqual(validateLaunchReport({version:1,launches:[launch]}).launches[0],launch);
});

test('cycles of a launch: kept when well formed, left out when not',()=>{
  const launch={ordinal:1,kernel:'k',grid:[1,1,1],block:[32,1,1],totalThreads:32};
  const cache={accesses:2,hits:1,misses:1,onTheWay:0};
  const cycles={version:1,cycles:900,threadInstructions:2944,registers:6,blocksPerSM:2,sms:2,blockCount:1,
    blocks:[{block:0,sm:1,start:1,end:899}],
    warps:[{block:0,warp:0,sm:1,issued:92,value:589,memory:154,turn:0,unit:0,barrier:0,instruction:1,finishing:63}],
    timeline:[{block:0,warp:0,sm:1,steps:'.FIVVME'}],caches:{l1:[{accesses:0,hits:0,misses:0,onTheWay:0},cache],l2:cache}};
  assert.deepEqual(validateCycles(cycles),cycles);
  const report=validateLaunchReport({version:1,launches:[{...launch,cycles}]});
  assert.deepEqual(report.launches[0].cycles,cycles);
  cycles.blocks[0].sm=0;assert.equal(report.launches[0].cycles.blocks[0].sm,1);  // a copy
  cycles.blocks[0].sm=1;
  for(const bad of [{...cycles,version:2},{...cycles,cycles:-1},{...cycles,blocks:[{block:0,sm:2,start:1,end:2}]},
    {...cycles,blocks:[{block:0,sm:0,start:5,end:2}]},{...cycles,warps:[{block:0,warp:0,sm:0}]},
    {...cycles,warps:[{...cycles.warps[0],finishing:64}]},
    {...cycles,timeline:[{block:0,warp:0,sm:1,steps:'X'}]},{...cycles,timeline:[{block:0,warp:0,steps:'I'}]},
    {...cycles,timeline:[{block:0,warp:0,sm:2,steps:'I'}]},{...cycles,caches:{l1:[cache],l2:cache}},
    {...cycles,caches:{l1:[cache,cache],l2:{...cache,hits:2}}}]) {
    assert.equal(validateCycles(bad),null);
    assert.deepEqual(validateLaunchReport({version:1,launches:[{...launch,cycles:bad}]}).launches[0],launch);
  }
});

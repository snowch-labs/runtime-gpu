// SPDX-License-Identifier: MIT
// Extracted from the Python course tests/launch-observation.test.mjs (first
// test, unchanged). The second test drives that course's Lesson 2 page and
// stays in the course.
import assert from 'node:assert/strict';
import {test} from 'node:test';
import {normalizeDimensions,launchRecord,snapshotLaunches,validateLaunchReport,bindLaunchReport,observationState} from '../runtime/js/launch-observation.mjs';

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


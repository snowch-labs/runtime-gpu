// Extracted from the Python course tests/execution-timeline.test.mjs (first
// test, unchanged), plus the processName option of chromeTrace().
import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {windowTrace,workerTrace,traceLimit,validateExecutionTrace,traceState,chromeTrace,defaultTraceProcessName} from '../src/execution-trace.mjs';
import {cudaPythonLab} from '../presets/the Python course.mjs';

test('bounded, ordered traces have actual measured intervals, identities and terminal status',async()=>{
  let time=1000000;const now=()=>time,main=windowTrace('one','three',now);
  const worker=workerTrace('one',main.originUs,r=>main.receive(r),now);
  time+=10;worker.mark('runtimeReuse');time+=20;
  worker.span('compile',{compileId:1},()=>{time+=800;});
  time+=20;worker.mark('finish',{outcome:'ok'});time+=10;
  const trace=main.finish('completed',worker.summary());
  assert.equal(trace.complete,true);
  assert.deepEqual(trace.events.map(e=>[e.kind,e.ts,e.dur]),[['runtimeReuse',10,undefined],['compile',30,800],['finish',850,undefined]]);
  assert.equal(trace.elapsedUs,860);
  assert.equal(validateExecutionTrace(trace,'other','three'),null);
  assert.equal(validateExecutionTrace(trace,'one','other'),null);
  const corrupt=structuredClone(trace);corrupt.events[1].dur=-1;
  assert.equal(validateExecutionTrace(corrupt,'one','three'),null);
  const source='print(1)';
  assert.equal(traceState({result:{source,caseId:'three',runId:'one',executionTrace:trace}},source+'\n','three').state,'stale');
  assert.equal(traceState({result:{source,caseId:'three',runId:'one'}},source,'three').state,'unavailable');
  assert.equal(traceState({result:{source,caseId:'three',runId:'one',error:true,executionTrace:trace}},source,'three').state,'unavailable');
  const exported=await chromeTrace(trace,source);
  assert.equal(exported.metadata.sourceSha256,createHash('sha256').update(source).digest('hex'));
  assert.equal(exported.traceEvents.find(e=>e.name==='Compile kernel').dur,800);
  assert.equal(exported.traceEvents.find(e=>e.name==='Compile kernel').tid,2);
  assert.equal(exported.traceEvents.find(e=>e.name==='Run request').dur,860);
  assert.equal(JSON.stringify(exported).includes(source),false);
  const bounded=windowTrace('two','three',now),w=workerTrace('two',bounded.originUs,r=>bounded.receive(r),now);
  for(let n=0;n<traceLimit+2;n++){time++;w.mark('runtimeReuse');}
  const partial=bounded.finish('completed',w.summary());assert.equal(partial.events.length,traceLimit);assert.equal(partial.overflow,true);assert.equal(partial.complete,false);
  const failed=windowTrace('three','three',now),f=workerTrace('three',failed.originUs,r=>failed.receive(r),now);
  assert.throws(()=>f.span('compile',{compileId:1},()=>{time+=30;throw Error('failure');}));
  f.mark('finish',{outcome:'failed'});assert.equal(failed.finish('failed',f.summary()).complete,true);
  assert.equal(failed.finish('cancelled').complete,false);
  const wrong=windowTrace('four','three',now);wrong.receive({runId:'old',traceEvent:{seq:1,kind:'runtimeReuse',ts:0}});
  assert.equal(wrong.finish('cancelled').events.length,0);
});

test('chromeTrace names the process neutrally unless the lab passes its own name',async()=>{
  let time=0;const now=()=>time,main=windowTrace('one','case',now);
  const worker=workerTrace('one',main.originUs,r=>main.receive(r),now);
  time+=5;worker.mark('finish',{outcome:'ok'});
  const trace=main.finish('completed',worker.summary()),source='print(2)';
  const name=file=>file.traceEvents.find(e=>e.ph==='M'&&e.name==='process_name').args.name;
  assert.equal(defaultTraceProcessName,'GPU device simulator');
  assert.equal(name(await chromeTrace(trace,source)),'GPU device simulator');
  assert.equal(name(await chromeTrace(trace,source,{processName:'Another lab'})),'Another lab');
  // the Python course's preset reproduces that course's exported name.
  const course=await chromeTrace(trace,source,cudaPythonLab.chromeTrace);
  assert.equal(name(course),'CUDA Python Lab');
  const neutral=await chromeTrace(trace,source);
  assert.deepEqual(course.traceEvents.filter(e=>e.name!=='process_name'),neutral.traceEvents.filter(e=>e.name!=='process_name'));
  for(const processName of ['',7,null])await assert.rejects(chromeTrace(trace,source,{processName}),/processName must be a non-empty string/);
});

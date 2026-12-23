// SPDX-License-Identifier: MIT
// Browser monotonic-clock observations, not GPU timestamps or simulated cycles.
// A run has a window request interval and non-nested worker operations. Translate
// performance.timeOrigin + performance.now() to a common run-relative coordinate.
export const traceVersion = 1;
export const traceLimit = 80;
export const clockUs = () => Math.round(performance.timeOrigin * 1000 + performance.now() * 1000);
export const operations = Object.freeze({
  runtimeLoad: ['Load toolchain','Python, Numba, the PTX compiler and the simulator are initialised in the worker.','runtime'],
  runtimeReuse: ['Reuse toolchain','The already initialised Python, Numba and simulator are reused. This does not mean the kernel was cached.','runtime'],
  toDevice: ['Copy-to-device request','Python asks Numba to copy an array to the device. Numba allocates simulator memory and uploads the bytes next; not a physical DMA transfer.','request'],
  allocate: ['Device-array request','Python asks Numba for uninitialised device-array storage. Numba allocates simulator memory next.','request'],
  uploadRequest: ['Copy-to-device request','Python supplies new bytes for an existing device array. Numba uploads them to its simulator buffer next.','request'],
  readRequest: ['Copy-to-host request','Python asks for an array result. Numba downloads the simulator buffer next.','request'],
  compile: ['Compile kernel','Numba compiles the kernel to PTX in this run. Time measures the browser compiler call.','compiler'],
  compileReuse: ['Reuse compiled kernel','This exact kernel/signature was already compiled within this run. It is not a cross-run kernel cache.','compiler'],
  load: ['Load PTX','Numba loads the kernel\'s PTX into the simulator (cuModuleLoadData).','simulator'],
  allocateSim: ['Allocate simulator buffer','Numba allocates device memory in the simulator (cuMemAlloc).','simulator'],
  uploadSim: ['Upload simulator bytes','Numba copies bytes into simulator memory (cuMemcpyHtoD). Bytes are requested payload, not measured physical GPU traffic.','simulator'],
  launch: ['Execute simulator launch','Numba launches the kernel (cuLaunchKernel) and the functional simulator executes the grid. Elapsed browser time is not GPU kernel time.','simulator'],
  downloadSim: ['Download simulator bytes','Numba copies bytes out of simulator memory (cuMemcpyDtoH). Not physical DMA.','simulator'],
  finish: ['Worker finished','Python execution returned to the worker. The Console carries the actual result or error.','runtime'],
});
const spanKinds = new Set(['runtimeLoad','compile','load','allocateSim','uploadSim','launch','downloadSim']);
const byteKinds = new Set(['toDevice','allocate','uploadRequest','readRequest','allocateSim','uploadSim','downloadSim']);
const validInt = (v,min=0,max=Number.MAX_SAFE_INTEGER) => Number.isSafeInteger(v)&&v>=min&&v<=max;
const dimensions = d=>Array.isArray(d)&&d.length===3&&d.every(n=>validInt(n,1,1<<20));

function validateEvent(value,seq,previousEnd=-Infinity) {
  if (!value || !Object.hasOwn(operations,value.kind) || value.seq!==seq ||
      !validInt(value.ts,-1000,180_000_000) || value.ts<previousEnd) return null;
  const event={seq,kind:value.kind,ts:value.ts};
  if(spanKinds.has(value.kind)) {
    if(!validInt(value.dur,0,180_000_000)||!['ok','failed'].includes(value.outcome))return null;
    event.dur=value.dur;event.outcome=value.outcome;
  } else if(value.dur!==undefined)return null;
  if(byteKinds.has(value.kind)){
    if(!validInt(value.bytes,0,64*1024*1024)||!validInt(value.buffer,0,traceLimit*10000))return null;
    event.bytes=value.bytes;event.buffer=value.buffer;
  }
  if(['compile','compileReuse','load','launch'].includes(value.kind)){
    if(!validInt(value.compileId,1,traceLimit*10000))return null;
    event.compileId=value.compileId;
  }
  if(value.kind==='launch'){
    if(!validInt(value.launch,1,traceLimit*10000)||!dimensions(value.grid)||!dimensions(value.block))return null;
    event.launch=value.launch;event.grid=[...value.grid];event.block=[...value.block];
  }
  if(value.kind==='finish'){
    if(!['ok','failed'].includes(value.outcome))return null;
    event.outcome=value.outcome;
  }
  return event;
}

// Only completed calls are measured. A stopped worker may never send the last
// call's end; the window records cancellation without inventing its duration.
export function workerTrace(runId,originUs,send,now=clockUs){
  let count=0,overflow=false;
  const enabled=typeof runId==='string'&&validInt(originUs,1);
  function record(kind,ts,fields){
    if(!enabled)return;
    if(count>=traceLimit){if(!overflow){overflow=true;send({runId,traceOverflow:true});}return;}
    const event={seq:++count,kind,ts,...fields};
    send({runId,traceEvent:event});
  }
  return {
    mark(kind,fields={}){if(enabled)record(kind,now()-originUs,fields);},
    span(kind,fields,fn){
      if(!enabled)return fn();
      const start=now()-originUs;let outcome='failed';
      try{const result=fn();outcome='ok';return result;}
      finally{record(kind,start,{...fields,dur:Math.max(0,now()-originUs-start),outcome});}
    },
    // For callers that time a span themselves, such as the Python runtime.
    now(){return now()-originUs;},
    measured(kind,start,fields,outcome){
      if(enabled)record(kind,start,{...fields,dur:Math.max(0,now()-originUs-start),outcome});
    },
    async spanAsync(kind,fn){
      if(!enabled)return fn();
      const start=now()-originUs;let outcome='failed';
      try{const result=await fn();outcome='ok';return result;}
      finally{record(kind,start,{dur:Math.max(0,now()-originUs-start),outcome});}
    },
    summary(){return enabled?{count,overflow}:undefined;}
  };
}

export function windowTrace(runId,caseId,now=clockUs){
  const originUs=now(),events=[];let overflow=false,invalid=false;
  return {
    originUs,
    receive(reply){
      if(reply.runId!==runId)return;
      if(reply.traceOverflow)overflow=true;
      if(reply.traceEvent){
        const last=events.at(-1);
        const event=events.length<traceLimit&&validateEvent(reply.traceEvent,events.length+1,last?last.ts+(last.dur??0):-Infinity);
        if(event)events.push(event);else invalid=true;
      }
    },
    finish(status,summary){
      const elapsedUs=Math.max(0,now()-originUs);
      const complete=Boolean(!invalid&&!overflow&&summary?.count===events.length&&!summary.overflow&&events.at(-1)?.kind==='finish'&&events.at(-1)?.outcome===(status==='completed'?'ok':'failed')&&status!=='cancelled');
      return {version:traceVersion,runId,caseId,clock:'performance-time-origin-relative-us',elapsedUs,status,complete,overflow:overflow||Boolean(summary?.overflow),events:[...events]};
    }
  };
}

export function validateExecutionTrace(value,runId,caseId){
  if(value?.version!==traceVersion||value.runId!==runId||value.caseId!==caseId||
    value.clock!=='performance-time-origin-relative-us'||!validInt(value.elapsedUs,0,180_000_000)||
    !['completed','failed','cancelled'].includes(value.status)||typeof value.complete!=='boolean'||
    typeof value.overflow!=='boolean'||!Array.isArray(value.events)||value.events.length>traceLimit)return null;
  let last=-Infinity;const events=[];
  for(const e of value.events){
    const event=validateEvent(e,events.length+1,last);
    if(!event)return null;
    last=event.ts+(event.dur??0);events.push(event);
  }
  // Cross-realm time origins may be rounded; no inference of overlap.
  if(last>value.elapsedUs+1000 || (value.complete&&(value.overflow||value.status==='cancelled'||events.at(-1)?.kind!=='finish'||events.at(-1)?.outcome!==(value.status==='completed'?'ok':'failed'))))return null;
  return {...value,events};
}

// Page side: the trace to show for the current editor state. `busy`, `result`
// and `attempt` are the page's run state; a result belongs to `source` and
// `caseId` only if it was run from exactly them.
export function traceState({busy,result,attempt},source,caseId){
  if(busy)return {state:'pending'};
  const latest=attempt??result;
  if(!latest)return {state:'empty'};
  if(latest.source!==source||latest.caseId!==caseId)return {state:'stale'};
  const trace=validateExecutionTrace(latest.executionTrace,latest.runId,caseId);
  if(!trace||(trace.status!=='cancelled'&&Boolean(latest.error)!==(trace.status==='failed')))return {state:'unavailable'};
  return {state:trace.status,trace,source};
}

// Page side: a validated trace as Chrome trace-event JSON (chrome://tracing,
// Perfetto). The program text is identified by its SHA-256, not included.
// processName labels the process row; courses pass their own product name.
export const defaultTraceProcessName='GPU device simulator';
export async function chromeTrace(trace,source,{processName=defaultTraceProcessName}={}){
  if(typeof processName!=='string'||!processName)throw new Error('processName must be a non-empty string.');
  const checked=validateExecutionTrace(trace,trace.runId,trace.caseId);
  if(!checked)throw new Error('Trace is unavailable.');
  const sha256=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(source))),b=>b.toString(16).padStart(2,'0')).join('');
  const meta={version:traceVersion,runId:checked.runId,caseId:checked.caseId,sourceSha256:sha256,status:checked.status,complete:checked.complete,overflow:checked.overflow,clock:checked.clock,provenance:'Browser monotonic clock; worker functional simulator calls. Not GPU timestamps, physical DMA or simulated cycles.'};
  const traceEvents=[
    {ph:'M',name:'process_name',pid:1,tid:0,args:{name:processName}},
    {ph:'M',name:'thread_name',pid:1,tid:1,args:{name:'Browser window'}},
    {ph:'M',name:'thread_name',pid:1,tid:2,args:{name:'Python / functional simulator worker'}},
    {ph:'X',name:'Run request',cat:'window',pid:1,tid:1,ts:0,dur:checked.elapsedUs,args:meta},
    {ph:'i',s:'t',name:'Run '+checked.status,cat:'window',pid:1,tid:1,ts:checked.elapsedUs,args:{runId:checked.runId,complete:checked.complete}},
    ...checked.events.map(e=>{
      const {seq,kind,ts,dur,...args}=e;
      const [name,,cat]=operations[kind];
      return {name,cat,pid:1,tid:2,ts, ...(dur===undefined?{ph:'i',s:'t'}:{ph:'X',dur}),args:{seq,kind,runId:checked.runId,...args}};
    })
  ];
  return {traceEvents,displayTimeUnit:'ms',metadata:meta};
}

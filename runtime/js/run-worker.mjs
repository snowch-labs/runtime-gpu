import { loadPyodide } from "./runtime/pyodide.mjs";
import { workerTrace } from "./execution-trace.mjs";
import { createPeerTransport, defaultTransport, transportProfiles } from "./peer-transport.mjs";
import { fetchAsset, loadToolchain } from "./wasm-compiler.mjs";
import { deviceConfig } from "./device-config.mjs";

let pythonRuntime, activePython, cpuRuntime, numbaRuntime, activeNumba;
let boundInventory, boundConfig;
function getPython(){return pythonRuntime ??= loadPyodide({indexURL:new URL("./runtime/",import.meta.url).href}).then(p=>activePython=p).catch(e=>{pythonRuntime=undefined;throw e;});}
function memoryBytes() {
  if (!activePython) return null;
  const buffers = [activePython._module?.HEAPU8?.buffer];
  if(activeNumba)buffers.push(activeNumba.compile.memoryBuffer());
  if (buffers.some(buffer => !buffer)) return null;
  return [...new Set(buffers)].reduce((bytes, buffer) => bytes + buffer.byteLength, 0);
}
const status = stage => postMessage({stage, phase: stage.startsWith('Loading Python') ? 'starting' : stage.startsWith('Running') ? 'running' : 'compiling', wasmBytes:memoryBytes()});
// Python with Numba's CUDA target on GPGPU-Sim's driver API (numba-runtime.py).
function initialiseNumba(config){
  return getPython().then(python=>loadToolchain(python,config));
}
const runtimeFailure=error=>{const failure=new Error(String(error.message??error));failure.runtimeLoad=true;return failure;};
async function initialiseCPU(){
  const [python,host]=await Promise.all([getPython(),fetchAsset("./cpu-runner.py").then(r=>r.text())]);
  return {python,execute:python.runPython(host+"\nrun_cpu_program")};
}
self.onmessage = async ({data:{type,source,filename,runId,traceOriginUs,mode,transportProfile,visibleDevices,driverVersion,transportLinks,deviceUuids,deviceConfig:requestedConfig}}) => {
  const execution=workerTrace(type==="prepare"?undefined:runId,traceOriginUs,reply=>postMessage(reply));
  try {
    if(mode==="python"){
      status(cpuRuntime?"Preparing the Python program…":"Loading Python…");
      const cpu=await (cpuRuntime??=initialiseCPU().catch(error=>{cpuRuntime=undefined;const failure=new Error(String(error.message??error));failure.runtimeLoad=true;throw failure;}));
      if(type==="prepare"){postMessage({prepared:true,wasmBytes:memoryBytes()});return;}
      status("Running Python on the CPU…");
      const result=JSON.parse(cpu.execute(source,filename));
      cpu.python.runPython('import gc\ngc.collect()');
      postMessage({...result,runId,launched:false,programError:Boolean(result.error),wasmBytes:memoryBytes()});
      return;
    }
    const multi=mode==="multi-cuda", profile=transportProfile??defaultTransport;
    if(multi&&!Object.hasOwn(transportProfiles,profile))throw Error("Unknown transport model.");
    if(driverVersion!==undefined && ![11080,12020].includes(driverVersion)){
      throw Error("Unknown simulated driver capability.");
    }
    if(transportLinks!==undefined && (!multi || !transportLinks ||
      typeof transportLinks!=="object" || Array.isArray(transportLinks))){
      throw Error("Expected directed links for a two-device run.");
    }
    const transport=multi?createPeerTransport(transportLinks===undefined
      ? transportProfiles[profile] : {links:transportLinks}):undefined;
    if(visibleDevices!==undefined && (!Array.isArray(visibleDevices) ||
      visibleDevices.some(device=>device!==0 && device!==1) ||
      new Set(visibleDevices).size!==visibleDevices.length)){
      throw Error("Select distinct simulated device indices 0 and 1.");
    }
    const visible = visibleDevices ?? (multi ? [0, 1] : [0]);
    if (deviceUuids !== undefined && (!Array.isArray(deviceUuids) ||
        deviceUuids.length < 1 || deviceUuids.length > 2 ||
        deviceUuids.some(id => typeof id !== "string" || !/^GPU-[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}$/i.test(id)) ||
        new Set(deviceUuids.map(id => id.toLowerCase())).size !== deviceUuids.length ||
        visible.some(slot => slot >= deviceUuids.length))) {
      throw Error("Supply distinct GPU UUIDs for every visible simulator slot.");
    }
    const inventory = JSON.stringify(deviceUuids?.map(id => id.toLowerCase()) ?? []);
    // The lab's wording and module names (device-config.mjs) are part of the
    // loaded toolchain: a worker keeps the configuration it loaded first.
    const config = deviceConfig(requestedConfig);
    const configKey = JSON.stringify(config);
    if (boundConfig !== undefined && boundConfig !== configKey) {
      throw Error("Start a fresh worker to change the device configuration.");
    }
    boundConfig = configKey;
    status(numbaRuntime?"Preparing the CUDA program…":"Loading Python, Numba, and GPGPU-Sim…");
    if(numbaRuntime){execution.mark("runtimeReuse");activeNumba=await numbaRuntime;}
    else activeNumba=await execution.spanAsync("runtimeLoad",()=>numbaRuntime??=initialiseNumba(config).catch(error=>{numbaRuntime=undefined;boundConfig=undefined;throw runtimeFailure(error);}));
    if(type==="prepare"){postMessage({prepared:true,wasmBytes:memoryBytes()});return;}
    status("Running the program with Numba on GPGPU-Sim…");
    const events={now:()=>execution.now(),mark:(kind,fields)=>execution.mark(kind,JSON.parse(fields)),
      span:(kind,start,fields,outcome)=>execution.measured(kind,start,JSON.parse(fields),outcome)};
    // Two-device programs run on two simulated GPUs; the transport models their peer links.
    let result;
    if (boundInventory !== undefined && boundInventory !== inventory) {
      throw Error("Start a fresh worker to change the simulated GPU identities.");
    }
    boundInventory = inventory;
    try{result=JSON.parse(activeNumba.run(source,filename,events,transport,JSON.stringify(visibleDevices)??null,driverVersion??null,inventory));}
    catch(error){
      // The simulator aborted, which ends the Python runtime. Load a fresh one next run.
      numbaRuntime=undefined;activeNumba=undefined;pythonRuntime=undefined;activePython=undefined;cpuRuntime=undefined;
      throw new Error("GPGPU-Sim stopped while running this program. The next run starts a fresh simulator.\n"+String(error.message??error).slice(-1500));
    }
    activePython.runPython('import gc\ngc.collect()');
    execution.mark("finish",{outcome:result.error?"failed":"ok"});
    const {launchReport,deviceLaunches,...rest}=result;
    const reports=result.error?{}:{launchReport,...(multi?{deviceReport:{launches:deviceLaunches,independentMemory:true},transportReport:{profile,...transport.report()}}:{})};
    postMessage({...rest,runId,traceSummary:execution.summary(),...reports,programError:Boolean(result.error),wasmBytes:memoryBytes()});
  } catch(error) {
    execution.mark("finish",{outcome:"failed"});
    postMessage({error:error.message,runId,traceSummary:execution.summary(),runtimeLoad:Boolean(error.runtimeLoad),wasmBytes:memoryBytes()});
  }
};

// SPDX-License-Identifier: MIT
// Runs Python, Numba and the simulator away from the page, so the page stays quick.
// runtime/tools/pages.mjs puts this file and everything it imports into one file.
//
// The same file also runs as a second worker inside the first one, for the compiler. The
// compiler needs most of the memory, and only the end of a worker gives memory back.
import { loadPyodide } from "./pyodide.mjs";
import { loadBackend } from "./wasm-compiler.mjs";
import { session } from "./session.mjs";
import { deviceConfig } from "./device-config.mjs";
import { workerTrace } from "./execution-trace.mjs";
import { createPeerTransport, defaultTransport, transportProfiles } from "./peer-transport.mjs";
import { download, isScript, network } from "./download.mjs";

// The files of a start, without the compiler.
export const FIRST = {
  glue: "pyodide.asm.js", engine: "pyodide.asm.wasm", lock: "pyodide-lock.json", stdlib: "python_stdlib.zip",
  numpy: "numpy-2.0.2-cp312-cp312-pyodide_2024_0_wasm32.whl", numba: "numba-0.68.1-cp312-cp312-pyodide_2024_0_wasm32.whl",
  llvmlite: "llvmlite.zip", numbaCode: "numba-runtime.py", cpuCode: "cpu-runner.py", timelineCode: "timeline.py",
  simulator: "simulated-gpu.so", settings: "gpgpusim.config",
};
export const COMPILER = ["nvptx.wasm", "libm-nvptx.json"];
// The requests a page may make. INTERFACE.md describes them.
export const REQUESTS = ["start", "run", "prepare"];
// The compiler's worker ends when nothing needed it for this long.
const IDLE_MS = 60000;

const base = new URL("./", import.meta.url).href;
const post = (message, transfer) => postMessage(message, transfer);
const now = () => performance.now();
const text = bytes => new TextDecoder().decode(bytes);
const hex = buffer => Array.from(new Uint8Array(buffer), b => b.toString(16).padStart(2, "0")).join("");

// Whether an error says that the memory is full. Browsers and Emscripten word it differently.
export const noMemory = error => /out of memory|could not allocate|allocation failed|cannot enlarge memory|\boom\b/i.test(String(error?.message ?? error));

// What a page learns of a failure: the text, and for some a code.
export function failure(error) {
  const reply = { error: String(error?.message ?? error).slice(-4500) };
  if (error?.network) return { ...reply, code: "network", path: String(error.url).slice(base.length), ...(error.wrong && { wrong: true }) };
  // Without the compiler everything else still works.
  if (error?.compiler) return { ...reply, code: "compiler", memory: noMemory(error) };
  if (noMemory(error)) return { ...reply, code: "memory" };
  if (error instanceof WebAssembly.RuntimeError || error?.fatal) return { ...reply, code: "crash" };
  return reply;
}

// Fetch files whole, each with time limits and new tries, and check each one. rows holds the
// size and SHA-256 of every file by name. Without it, only a web page in place of a file is noticed.
const late = network(event => post({ event: "network", ...event }));
async function fetchAll(names, rows, onBytes) {
  const sizes = {};
  return Promise.all(names.map(async name => {
    const row = rows?.[name];
    const { buffer } = await download(base + name, {
      onState: late(name),
      onProgress: size => { sizes[name] = size; onBytes?.(Object.values(sizes).reduce((a, b) => a + b, 0)); },
      check: async bytes => row && globalThis.crypto?.subtle
        ? bytes.byteLength === row.size && hex(await crypto.subtle.digest("SHA-256", bytes)) === row.sha256
        : isScript(bytes),
    });
    return new Uint8Array(buffer);
  }));
}

let python, runProgram, runCpu, config, rows, runs, times;
let compile, inner, idle, boundInventory, early = true;
const memoryBytes = () => (python?._module?.HEAPU8?.length ?? 0) + (compile?.memoryBuffer()?.byteLength ?? 0);

async function start(data, part) {
  config = deviceConfig(data.config);
  rows = data.files ?? null;
  early = data.compiler !== "late";
  runs = session({ getCompiler });
  runs.add(data.ready);
  times = {};
  const timed = async (name, work) => { const begin = now(), value = await work(); times[name] = Math.round(now() - begin); return value; };
  const names = Object.values(FIRST), total = names.reduce((sum, name) => sum + (rows?.[name]?.size ?? 0), 0);
  const bytes = await timed("load", () => fetchAll(names, rows, size => total && part(0.6 * Math.min(1, size / total))));
  const file = Object.fromEntries(Object.keys(FIRST).map((key, i) => [key, bytes[i]]));
  // Pyodide asks for these three by their addresses. It gets the bytes that were checked.
  const have = new Map([["engine", "application/wasm"], ["lock", "application/json"], ["stdlib", "application/zip"]]
    .map(([key, type]) => [base + FIRST[key], new Response(file[key], { headers: { "content-type": type } })]));
  const realFetch = globalThis.fetch;
  globalThis.fetch = (url, ...rest) => {
    const key = String(url?.url ?? url), response = have.get(key);
    have.delete(key);
    return response ? Promise.resolve(response) : realFetch(url, ...rest);
  };
  try {
    python = await timed("python", () => loadPyodide({ indexURL: base, stdLibURL: base + FIRST.stdlib, stdout() {}, stderr() {} }));
  } finally { globalThis.fetch = realFetch; }
  part(0.75);
  const site = { extractDir: "/lib/python3.12/site-packages" }, { FS } = python;
  await timed("numpy", async () => {
    await python.unpackArchive(file.numpy.buffer, "whl", site);
    python.runPython("import numpy");
  });
  part(0.8);
  const scope = python.globals.get("dict")();
  await timed("numba", async () => {
    await python.unpackArchive(file.numba.buffer, "whl", site);
    FS.writeFile("/llvmlite.zip", file.llvmlite);
    FS.mkdirTree("/usr/lib"); FS.mkdirTree("/sim");
    FS.writeFile("/usr/lib/simulated-gpu.so", file.simulator);
    FS.writeFile("/sim/gpgpusim.config", file.settings);
    FS.writeFile(site.extractDir + "/runtime_timeline.py", file.timelineCode);
    python.runPython('import sys\nsys.path.insert(0, "/llvmlite.zip")');
    python.runPython(text(file.numbaCode), { globals: scope, filename: "numba-runtime.py" });
  });
  part(0.95);
  const missed = JSON.parse(await timed("simulator", () =>
    scope.get("install")(runs.ptxFor, JSON.stringify(config.moduleAliases), JSON.stringify(config.docs))));
  // A name in docs that does not resolve leaves that description as it was. The runtime goes on.
  for (const { name, reason } of missed) console.warn(`docs: ${name} was not set: ${reason}`);
  runProgram = scope.get("run_program");
  runCpu = python.runPython(text(file.cpuCode) + "\nrun_cpu_program");
  return { ...times, memory: memoryBytes(), ...(missed.length ? { docsNotSet: missed } : {}) };
}

// ---- The compiler ----

// The page keeps a mark while the compiler starts. When the browser closes the page for lack
// of memory, the mark is still there at the next visit. So wait until the page has set it.
let marked;
const mark = () => new Promise(done => { marked = done; post({ event: "compiler", state: "starts" }); });
const loadCompiler = async files => {
  const [wasm, math] = await fetchAll(COMPILER, files);
  return loadBackend(await WebAssembly.compile(wasm), JSON.parse(text(math)), config.unavailableDeviceFunctionAdvice);
};

// Gives compile(ir). In a worker of its own if the browser can do that.
async function getCompiler() {
  clearTimeout(idle);
  inner ??= (async () => {
    await mark();
    const begin = now();
    let how = "worker";
    try {
      try { return await ownWorker(); } catch (error) {
        if (error?.network || noMemory(error)) throw error;
        how = "same";
        compile = await loadCompiler(rows);
        runs.useDirect(compile);
        return { compile };
      }
    } finally {
      post({ event: "compiler", state: "ready", ms: Math.round(now() - begin), how });
    }
  })().catch(error => { inner = undefined; throw Object.assign(error, { compiler: true }); });
  const { compile: ask, end } = await inner;
  if (end) idle = setTimeout(endCompiler, IDLE_MS);
  return ask;
}
const endCompiler = async () => { clearTimeout(idle); (await inner?.catch(() => {}))?.end?.(); };

async function ownWorker() {
  const worker = new Worker(import.meta.url, { type: "module", name: "compiler" });
  const waiting = [];
  let gone;
  const end = error => {
    gone = error ?? Error("The compiler has ended.");
    worker.terminate();
    inner = undefined;
    for (const { no } of waiting.splice(0)) no(Object.assign(gone, { compiler: true }));
  };
  const ask = message => new Promise((yes, no) => {
    if (gone) return no(Object.assign(gone, { compiler: true }));
    waiting.push({ yes, no });
    worker.postMessage(message);
  });
  worker.onmessage = ({ data }) => {
    if (data.event) return data.event === "network" ? post(data) : undefined;
    const { yes, no } = waiting.shift();
    if (data.error === undefined) return yes(data.ptx);
    const error = Object.assign(Error(data.error), data.code === "network" ? { network: true, url: base + data.path, wrong: data.wrong } : {});
    // A kernel that LLVM refuses is the program's fault. Anything else ends this worker.
    if (data.code) { end(error); no(Object.assign(error, { compiler: true })); } else no(error);
  };
  worker.onerror = event => { event.preventDefault?.(); end(Error(event.message || "The compiler's worker did not start.")); };
  await ask({ compiler: { files: rows, config } });
  return { compile: ir => ask({ ir }), end: () => end() };
}

// ---- Programs ----

function checkRun(data) {
  const { mode = "cuda", transportProfile = defaultTransport, transportLinks, driverVersion, visibleDevices, deviceUuids } = data;
  if (typeof data.source !== "string") throw Error("run needs source, the text of a program.");
  if (!["cuda", "multi-cuda", "python"].includes(mode)) throw Error("Unknown mode.");
  const multi = mode === "multi-cuda";
  if (multi && !Object.hasOwn(transportProfiles, transportProfile)) throw Error("Unknown transport model.");
  if (driverVersion !== undefined && ![11080, 12020].includes(driverVersion)) throw Error("Unknown simulated driver capability.");
  if (transportLinks !== undefined && (!multi || !transportLinks || typeof transportLinks !== "object" || Array.isArray(transportLinks))) {
    throw Error("Expected directed links for a two-device run.");
  }
  if (visibleDevices !== undefined && (!Array.isArray(visibleDevices) || visibleDevices.some(device => device !== 0 && device !== 1) ||
      new Set(visibleDevices).size !== visibleDevices.length)) {
    throw Error("Select distinct simulated device indices 0 and 1.");
  }
  const visible = visibleDevices ?? (multi ? [0, 1] : [0]);
  if (deviceUuids !== undefined && (!Array.isArray(deviceUuids) || deviceUuids.length < 1 || deviceUuids.length > 2 ||
      deviceUuids.some(id => typeof id !== "string" || !/^GPU-[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}$/i.test(id)) ||
      new Set(deviceUuids.map(id => id.toLowerCase())).size !== deviceUuids.length || visible.some(slot => slot >= deviceUuids.length))) {
    throw Error("Supply distinct GPU UUIDs for every visible simulator slot.");
  }
  if (data.counts !== undefined && typeof data.counts !== "boolean") throw Error("counts is true or false.");
  if (data.cycles !== undefined && typeof data.cycles !== "boolean") throw Error("cycles is true or false.");
  if (data.cycles && data.counts) throw Error("Ask for counts or for cycles, not both.");
  if (data.cycles && multi) throw Error("Cycles are for one simulated GPU.");
  if (data.timeline !== undefined && typeof data.timeline !== "boolean") throw Error("timeline is true or false.");
  if (data.timeline && multi) throw Error("The timeline is for one simulated GPU.");
  const inventory = JSON.stringify(deviceUuids?.map(id => id.toLowerCase()) ?? []);
  if (mode !== "python") {
    if (boundInventory !== undefined && boundInventory !== inventory) throw Error("Stop and start the runtime to change the simulated GPU identities.");
    boundInventory = inventory;
  }
  return { mode, multi, transportProfile, transportLinks, inventory };
}

async function run(data) {
  const { mode, multi, transportProfile, transportLinks, inventory } = checkRun(data);
  const filename = data.filename ?? "main.py", begin = now();
  runs.add(data.ready);
  if (mode === "python") {
    const result = JSON.parse(runCpu(data.source, filename));
    python.runPython("import gc\ngc.collect()");
    return { ...result, launched: false, programError: Boolean(result.error), ms: Math.round(now() - begin), memory: memoryBytes() };
  }
  // Each start of the program has its own events. Only those of the last start are sent.
  let events, trace, transport;
  const attempt = () => {
    events = [];
    transport = multi ? createPeerTransport(transportLinks === undefined ? transportProfiles[transportProfile] : { links: transportLinks }) : undefined;
    const execution = trace = workerTrace(data.traceId, data.traceOriginUs, event => events.push(event));
    execution.mark("runtimeReuse");
    const watch = { now: () => execution.now(), mark: (kind, fields) => execution.mark(kind, JSON.parse(fields)),
      span: (kind, start, fields, outcome) => execution.measured(kind, start, JSON.parse(fields), outcome) };
    try {
      return JSON.parse(runProgram(data.source, filename, watch, transport, JSON.stringify(data.visibleDevices) ?? null, data.driverVersion ?? null, inventory,
        JSON.stringify({ counts: data.counts === true && !data.unseen, cycles: data.cycles === true && !data.unseen,
          timeline: data.timeline === true && !data.unseen })));
    } catch (error) {
      // The simulator gave up, and that ends Python too.
      throw Object.assign(Error("The simulator stopped while it ran this program.\n" + String(error?.message ?? error).slice(-1500)), { fatal: true });
    }
  };
  const { result, kernels, entries } = await runs.run(attempt);
  python.runPython("import gc\ngc.collect()");
  trace.mark("finish", { outcome: result.error ? "failed" : "ok" });
  if (!data.unseen) for (const event of events) post({ event: "trace", ...event });
  if (!early) await endCompiler();
  const { launchReport, deviceLaunches, cyclesStopped, ...rest } = result;
  // The model GPU still holds the blocks of a launch that was stopped: only a new start frees it.
  if (cyclesStopped) throw Object.assign(Error(cyclesStopped === "limit" ?
    "A kernel did not end within 500,000 cycles of the model GPU, the most that one launch may run when cycles " +
    "are counted. Start again with a kernel that does less work." :
    "The model GPU stopped a kernel before it ended. Start again."), { fatal: true });
  const reports = result.error ? {} : { launchReport, ...(multi ? {
    deviceReport: { launches: deviceLaunches, independentMemory: true },
    transportReport: { profile: transportProfile, ...transport.report() } } : {}) };
  return { ...rest, ...reports, traceSummary: trace.summary(), programError: Boolean(result.error), kernels,
    ...(data.entries ? { entries } : {}), ms: Math.round(now() - begin), memory: memoryBytes() };
}

// While the learner reads: run the lesson's program once, unseen, so that the first real run is
// quick. Then load the compiler, unless memory is short.
async function prepare(data) {
  let ran = false;
  if (data.source !== undefined) { await run({ ...data, unseen: true, entries: false }); ran = true; }
  if (early) await getCompiler();
  return { ran, compiler: early, memory: memoryBytes() };
}

export async function handle(name, data, part = () => {}) {
  if (!REQUESTS.includes(name)) throw Error(`There is no request "${name}".`);
  if (name === "start") return start(data, part);
  if (!runProgram) throw Error("Start the runtime first.");
  return name === "run" ? run(data) : prepare(data);
}

if (typeof WorkerGlobalScope !== "undefined" && self.name === "compiler") {
  let backend;
  onmessage = async ({ data }) => {
    try {
      if (data.compiler) { config = data.compiler.config; backend = await loadCompiler(data.compiler.files); post({ ptx: "" }); }
      else post({ ptx: backend(data.ir) });
    } catch (error) { post(failure(error)); }
  };
} else if (typeof WorkerGlobalScope !== "undefined") {
  let chain = Promise.resolve();
  onmessage = ({ data: { id, name, data } }) => {
    if (name === "marked") return marked?.();
    chain = chain.then(async () => {
      try { post({ id, reply: await handle(name, data ?? {}, part => post({ id, part })) }); }
      catch (error) { post({ id, ...failure(error) }); }
    });
  };
  post({ event: "ready" });
}

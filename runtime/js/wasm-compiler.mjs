import createNvptxCompiler from "./runtime/nvptx.mjs";
import { deviceConfig } from "./device-config.mjs";

const localPath = (name) => new URL(name, import.meta.url).href;
const numbaWheel = "./runtime/numba-0.68.1-cp312-cp312-pyodide_2024_0_wasm32.whl";

export async function fetchAsset(name) {
  const response = await fetch(localPath(name));
  if (!response.ok) throw new Error("Could not load " + name + " (HTTP " + response.status + ").");
  return response;
}

// Numba calls device math through libdevice names (__nv_sinf, ...). Append
// the implementations a kernel uses from the open-source library that
// recipes/libm builds: one IR snippet per symbol, plus what each one uses.
// `advice` (the lab's unavailableDeviceFunctionAdvice) ends the error for a
// function the library lacks.
export function linkDeviceMath(ir, library, advice = "") {
  ir = ir.replace(/@"(__nv_\w+)"/g, "@$1");
  const wanted = [...new Set(Array.from(ir.matchAll(/^declare [^@\n]*@(__nv_\w+)\(/gm), m => m[1]))];
  if (!wanted.length) return ir;
  const missing = wanted.find(name => !library[name]);
  if (missing) {
    throw new Error(`The device function ${missing.slice(5)} is not available in the browser.${advice ? " " + advice : ""}`);
  }
  const needed = new Set();
  const stack = [...wanted];
  while (stack.length) {
    const name = stack.pop();
    if (needed.has(name)) continue;
    needed.add(name);
    stack.push(...library[name].uses);
  }
  const declared = new Set(Array.from(ir.matchAll(/^declare [^@\n]*@"?([^"(]+)"?\(/gm), m => m[1]));
  const declares = new Set();
  for (const name of needed) {
    for (const line of library[name].declares) {
      if (!declared.has(line.match(/@([\w.]+)\(/)[1])) declares.add(line);
    }
  }
  // Named types (keys starting with %) first: LLVM checks a getelementptr's
  // type where it reads it.
  const snippets = [...needed].sort((a, b) => (b[0] === "%") - (a[0] === "%"))
    .map(name => library[name].ir);
  return ir.replace(/^declare [^@\n]*@__nv_\w+\(.*$/gm, "")
    + "\n" + [...declares].join("\n") + "\n\n" + snippets.join("\n\n") + "\n";
}

// `wasm` is the bytes of nvptx.wasm, or a WebAssembly.Module made while they came in.
export async function loadBackend(wasm, library, advice) {
  const diagnostics = [];
  const module = wasm instanceof WebAssembly.Module ? wasm : await WebAssembly.compile(wasm);
  let memory;
  const backend = await createNvptxCompiler({
    instantiateWasm(imports, receive) {
      const instance = new WebAssembly.Instance(module, imports);
      // Inspect declared memories only: Emscripten import proxies are not enumerable safely.
      memory = Object.values(instance.exports).find(value => value instanceof WebAssembly.Memory);
      for (const item of WebAssembly.Module.imports(module).filter(item => item.kind === "memory")) {
        memory ??= imports[item.module][item.name];
      }
      memory ??= Object.values(instance.exports).find(value => value instanceof WebAssembly.Memory);
      receive(instance, module);
      return instance.exports;
    },
    wasmBinary: new Uint8Array(8),   // not read: instantiateWasm below uses the module
    noInitialRun: true,
    printErr(line) {
      diagnostics.push(line);
      if (diagnostics.length > 5) diagnostics.shift();
    },
  });
  const compile = (ir) => {
    diagnostics.length = 0;
    backend.FS.writeFile("/kernel.ll", linkDeviceMath(ir, library, advice));
    try {
      if (backend.callMain(["/kernel.ll", "/kernel.ptx"])) {
        throw new Error("LLVM could not compile the kernel to PTX.\n" + diagnostics.join("\n"));
      }
      return backend.FS.readFile("/kernel.ptx", { encoding: "utf8" });
    } finally {
      for (const path of ["/kernel.ll", "/kernel.ptx"]) {
        if (backend.FS.analyzePath(path).exists) backend.FS.unlink(path);
      }
    }
  };
  compile.memoryBuffer = () => memory?.buffer;
  return compile;
}

// Python with numpy and Numba, GPGPU-Sim's CUDA driver API, the NVPTX backend
// and the device math library, configured by `labConfig` (device-config.mjs).
// Returns the program runner.
export async function loadToolchain(python, labConfig = {}) {
  const settings = deviceConfig(labConfig);
  const bytes = (name) => fetchAsset(name).then((response) => response.arrayBuffer());
  const [llvmlite, runtime, wasm, simulator, config, library] = await Promise.all([
    bytes("./runtime/llvmlite.zip"),
    fetchAsset("./numba-runtime.py").then((response) => response.text()),
    bytes("./runtime/nvptx.wasm"),
    bytes("./runtime/simulated-gpu.so"),
    bytes("./runtime/gpgpusim.config"),
    fetchAsset("./runtime/libm-nvptx.json").then((response) => response.json()),
    python.loadPackage(["numpy", localPath(numbaWheel)]),
  ]);
  python.FS.writeFile("/llvmlite.zip", new Uint8Array(llvmlite));
  python.FS.mkdirTree("/usr/lib");
  python.FS.mkdirTree("/sim");
  python.FS.writeFile("/usr/lib/simulated-gpu.so", new Uint8Array(simulator));
  python.FS.writeFile("/sim/gpgpusim.config", new Uint8Array(config));
  python.runPython('import sys\nsys.path.insert(0, "/llvmlite.zip")');
  const compile = await loadBackend(wasm, library, settings.unavailableDeviceFunctionAdvice);
  const scope = python.globals.get("dict")();
  python.runPython(runtime, { globals: scope, filename: "numba-runtime.py" });
  scope.get("install")(compile, JSON.stringify(settings.moduleAliases));
  return { run: scope.get("run_program"), compile };
}

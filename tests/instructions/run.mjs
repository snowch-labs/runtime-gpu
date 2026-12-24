// Runs a Python program on the model GPU in Node, without a browser.
//
//   node tests/instructions/run.mjs PARTS PROGRAM.py
//
// PARTS holds the served files of the runtime (pyodide.*, python_stdlib.zip,
// the NumPy and Numba wheels, llvmlite.zip, nvptx.wasm, libm-nvptx.json,
// simulated-gpu.so and gpgpusim.config) and nvptx.mjs. numba-runtime.py and
// wasm-compiler.mjs are those of this repository. The program also gets
// OPCODE and INSTRUCTION_FORM of numba-runtime.py. Exit code 1: it stopped
// with an error or printed a line that starts with WRONG.
import { cpSync, mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const [parts, program] = process.argv.slice(2).map((path) => resolve(path));
const runtime = fileURLToPath(new URL("../../runtime/", import.meta.url));
const read = (name) => readFileSync(join(parts, name));
globalThis.require = createRequire(import.meta.url);
globalThis.__dirname = parts;

// wasm-compiler.mjs imports its neighbours by the served layout.
const page = mkdtempSync(join(tmpdir(), "instructions-"));
process.on("exit", () => rmSync(page, { recursive: true, force: true }));
for (const name of ["wasm-compiler.mjs", "device-config.mjs"]) cpSync(join(runtime, "js", name), join(page, name));
cpSync(join(parts, "nvptx.mjs"), join(page, "nvptx.mjs"));

const { loadPyodide } = await import(pathToFileURL(join(parts, "pyodide.mjs")));
const py = await loadPyodide({ indexURL: parts + "/", stdout: () => {} });
for (const name of readdirSync(parts).filter((n) => /^(numpy|numba)-.*\.whl$/.test(n))) {
  await py.unpackArchive(new Uint8Array(read(name)).buffer, "whl", { extractDir: "/lib/python3.12/site-packages" });
}
for (const dir of ["/usr/lib", "/sim"]) py.FS.mkdirTree(dir);
py.FS.writeFile("/llvmlite.zip", read("llvmlite.zip"));
py.FS.writeFile("/usr/lib/simulated-gpu.so", read("simulated-gpu.so"));
py.FS.writeFile("/sim/gpgpusim.config", read("gpgpusim.config"));
py.runPython('import os, sys\nsys.path.insert(0, "/llvmlite.zip")\nos.environ["NUMBA_CUDA_DRIVER"] = "/usr/lib/simulated-gpu.so"');
const scope = py.globals.get("dict")();
py.runPython(readFileSync(join(runtime, "python/numba-runtime.py"), "utf8"), { globals: scope, filename: "numba-runtime.py" });
py.runPython('import ctypes\nctypes.CDLL("/usr/lib/simulated-gpu.so")');
py.runPython("import builtins\nbuiltins.OPCODE, builtins.INSTRUCTION_FORM = OPCODE, INSTRUCTION_FORM", { globals: scope });
const { loadBackend } = await import(pathToFileURL(join(page, "wasm-compiler.mjs")));
const compile = await loadBackend(new Uint8Array(read("nvptx.wasm")).buffer, JSON.parse(read("libm-nvptx.json")), "");
scope.get("install")((ir) => compile(ir), "{}");
const result = JSON.parse(scope.get("run_program")(readFileSync(program, "utf8"), "main.py"));
console.log((result.stdout ?? "").trimEnd());
if (result.error) console.log(result.error);
process.exitCode = result.error || /^WRONG/m.test(result.stdout ?? "") ? 1 : 0;

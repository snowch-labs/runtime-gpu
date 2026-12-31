// SPDX-License-Identifier: MIT
// pages.mjs BUILD NUMPY_WHEEL OUT: puts the built files together (called by pages.sh).
// tools/release/make.py adds the page's own files, which are in js/ and python/ as they are.
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync, readdirSync } from "node:fs";
import { createHash } from "node:crypto";
import { basename, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { unzipSync, zipSync } from "fflate";
import { precompile } from "./precompile.mjs";

const [, , BUILD, NUMPY, OUT] = process.argv.map(p => resolve(p));
const here = fileURLToPath(new URL(".", import.meta.url)), runtime = resolve(here, "..");
const js = join(runtime, "js"), py = join(runtime, "python"), pyodide = join(here, "node_modules/pyodide");
const sha256 = bytes => createHash("sha256").update(bytes).digest("hex");
rmSync(OUT, { recursive: true, force: true });
mkdirSync(OUT, { recursive: true });
const put = (name, bytes) => writeFileSync(join(OUT, name), bytes);

// 1. Pyodide. Its own files are served as npm has them, but for the start file (step 3) and
// the standard library (step 2).
for (const name of ["pyodide.asm.js", "pyodide.asm.wasm", "pyodide-lock.json"]) copyFileSync(join(pyodide, name), join(OUT, name));
const lock = JSON.parse(readFileSync(join(pyodide, "pyodide-lock.json"), "utf8"));
const numpy = readFileSync(NUMPY);
if (sha256(numpy) !== lock.packages.numpy.sha256) throw Error("Pyodide's list names another NumPy.");

// 2. The Python packages, compiled.
const wheels = join(BUILD, "python-packages/out"), numba = readdirSync(wheels).find(name => name.startsWith("numba-"));
// llvmlite's own files, and our module in place of its compiled part.
const llvmlite = zipSync({
  ...unzipSync(readFileSync(join(wheels, "llvmlite-ir.zip"))),
  "llvmlite/binding/__init__.py": readFileSync(join(py, "wasm-llvm-binding.py")),
}, { mtime: new Date(1980, 0, 1) });
const packed = await precompile(pyodide + "/", {
  "python_stdlib.zip": readFileSync(join(pyodide, "python_stdlib.zip")),
  [basename(NUMPY)]: numpy,
  [numba]: readFileSync(join(wheels, numba)),
  "llvmlite.zip": llvmlite,
});
for (const [name, bytes] of Object.entries(packed)) put(name, bytes);

// 3. The start file: our worker, Pyodide's start file and the compiler's, in one file.
const src = join(BUILD, "pages");
rmSync(src, { recursive: true, force: true });
mkdirSync(src, { recursive: true });
for (const name of readdirSync(js).filter(name => name.endsWith(".mjs"))) copyFileSync(join(js, name), join(src, name));
writeFileSync(join(src, "nvptx.mjs"), readFileSync(join(BUILD, "nvptx/out/nvptx.js"), "utf8") + "\nexport default createNvptxCompiler;\n");
// Pyodide asks another site for packages that it does not find. Here it must not.
const loader = readFileSync(join(pyodide, "pyodide.mjs"), "utf8"), other = "n.setCdnUrl(`https://cdn.jsdelivr.net/pyodide/v${d.version}/full/`)";
if (loader.split(other).length !== 2) throw Error("Pyodide's start file has changed. Look again for the address of its other site.");
writeFileSync(join(src, "pyodide.mjs"), loader.replace(other, "n.setCdnUrl(r.indexURL)"));
await build({
  absWorkingDir: src, entryPoints: ["worker.mjs"], outfile: join(OUT, "worker.mjs"), bundle: true, format: "esm",
  minifyWhitespace: true, minifySyntax: true, legalComments: "inline", logLevel: "error",
  // The file joins several works. Say which, with their licences, in the file itself, not only on the notices page.
  banner: { js: "/*! This file joins several works, each under its own licence, in the folder licences/ beside it: "
    + "our own code (MIT, MIT.txt); Pyodide's loader, pyodide.mjs, with one line changed (MPL-2.0, MPL-2.0.txt), "
    + "with ErrorStackParser and stackframe inside it (MIT, pyodide-javascript.txt); and the JavaScript that "
    + "Emscripten 4.0.20 wrote for the compiler (emscripten-4.0.20.txt). The notices page of this runtime lists "
    + "every part and its source. */" },
  external: ["node:*", "module", "fs", "path", "url", "vm", "crypto", "ws"],
});

// 4. The simulator, the compiler and the maths library.
for (const [part, names] of [["gpgpu-sim", ["simulated-gpu.so", "gpgpusim.config"]], ["nvptx", ["nvptx.wasm"]], ["libm", ["libm-nvptx.json"]]]) {
  for (const name of names) copyFileSync(join(BUILD, part, "out", name), join(OUT, name));
}
// 5. The simulator as a library for Linux, in a folder of its own. runtime-linux takes it from the release.
mkdirSync(join(OUT, "linux"));
for (const name of ["libsimulated-gpu.so", "gpgpusim.config", "gpu-host.o", "gpu.h", "gpucc"]) copyFileSync(join(BUILD, "gpgpu-sim-linux/out", name), join(OUT, "linux", name));
for (const {parentPath, name} of readdirSync(OUT, {recursive: true, withFileTypes: true}).filter(entry => entry.isFile())) {
  const bytes = readFileSync(join(parentPath, name));
  console.log(sha256(bytes), String(bytes.length).padStart(9), join(parentPath, name).slice(OUT.length + 1));
}

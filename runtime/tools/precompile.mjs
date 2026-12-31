// SPDX-License-Identifier: MIT
// Compiles the Python files of the packages, so that a browser does not have to.
//
//   precompile(PYODIDE_DIR, {name: bytes}) gives {name: bytes}
//
// Python itself does the work, in Pyodide, so the bytecode and the compression are the same on
// every machine. Each .py is replaced by a .pyc. These changes are made too, and the notices
// name them:
// - files that no program needs in a browser are left out: Numba's tests, its CUDA tests and its
//   compiler for extension modules (numba/tests/, numba/cuda/tests/, numba/pycc/), NumPy's f2py,
//   C and C++ files, Numba's CUDA C++ files (.cu) and C++ headers (.hpp), .pyi files, and compiled
//   test modules but _multiarray_tests, which numpy.testing uses. Numba's one .cu outside its tests,
//   numba/cuda/cpp_function_wrappers.cu, is for NVIDIA's linker, which the runtime does not use:
//   numba-runtime.py writes those functions itself;
// - numba/core/config.py gets MACHINE_BITS = 64. The simulated GPU has 64-bit addresses, and
//   Pyodide has 32-bit ones.
import { loadPyodide } from "pyodide";

const PACK = `
import zipfile, io, importlib._bootstrap_external as external

LEFT_OUT = ("numba/tests/", "numba/cuda/tests/", "numpy/f2py/", "numba/pycc/")
BITS = b"MACHINE_BITS = tuple.__itemsize__ * 8"
DATE = (2020, 1, 1, 0, 0, 0)

def entry(name, attributes):
    info = zipfile.ZipInfo(name, DATE)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = attributes
    return info

def pack(data, root):
    source, target, count = zipfile.ZipFile(io.BytesIO(data)), io.BytesIO(), 0
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as out:
        for item in source.infolist():
            name = item.filename
            if (name.startswith(LEFT_OUT) or name.endswith((".pyi", ".c", ".h", ".cpp"))
                    or name.startswith("numba/") and name.endswith((".cu", ".hpp"))
                    or ("_tests.cpython" in name and "_multiarray_tests" not in name)):
                continue
            body = source.read(item)
            if name == "numba/core/config.py":
                assert BITS in body
                body = body.replace(BITS, b"MACHINE_BITS = 64")
            if name.endswith(".py"):
                try:
                    code = compile(body, root + name, "exec", dont_inherit=True, optimize=0)
                except SyntaxError:    # a template or a test of errors: keep the text
                    pass
                else:
                    pyc = external._code_to_hash_pyc(code, b"\\0" * 8, False)
                    out.writestr(entry(name[:-3] + ".pyc", 0o644 << 16), pyc)
                    count += 1
                    continue
            out.writestr(entry(name, item.external_attr), body)
    return target.getvalue(), count
`;

export async function precompile(pyodideDir, files) {
  const python = await loadPyodide({ indexURL: pyodideDir });
  python.runPython(PACK);
  const out = {};
  for (const [name, bytes] of Object.entries(files)) {
    // Where the worker puts the files: the names in a learner's error messages.
    const root = { "python_stdlib.zip": "/lib/python312.zip/", "llvmlite.zip": "/llvmlite.zip/" }[name] ?? "/lib/python3.12/site-packages/";
    python.FS.writeFile("/in", bytes);
    python.globals.set("root", root);
    const count = python.runPython('data, count = pack(open("/in", "rb").read(), root)\nopen("/out", "wb").write(data)\ncount');
    out[name] = Buffer.from(python.FS.readFile("/out"));
    console.log(`${name}: ${bytes.length} -> ${out[name].length} bytes, ${count} modules compiled`);
  }
  return out;
}

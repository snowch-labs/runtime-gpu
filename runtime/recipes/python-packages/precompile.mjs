// Compile every .py of a wheel with the same Python (Pyodide) and put the bytecode beside it.
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
const R=process.argv[2];const {loadPyodide}=await import(R+'/pyodide.mjs');const py=await loadPyodide({indexURL:R+'/',stdLibURL:process.argv[3]+'/python_stdlib.zip'});

py.runPython(`
import zipfile, io, importlib._bootstrap_external as b, marshal
def pack(data, cache):
    src = zipfile.ZipFile(io.BytesIO(data)); out = io.BytesIO(); n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for i in src.infolist():
            f = i.filename
            if f.startswith(("numba/tests/", "numpy/f2py/", "numba/pycc/")) or f.endswith((".pyi", ".c", ".h", ".cpp")) or ("_tests.cpython" in f and "_multiarray_tests" not in f): continue
            body = src.read(i); info = zipfile.ZipInfo(i.filename, (2020, 1, 1, 0, 0, 0)); info.compress_type = zipfile.ZIP_DEFLATED; info.external_attr = i.external_attr
            if f == "numba/core/config.py":  # 64-bit pointers, as numba-runtime.py asks for
                assert b"MACHINE_BITS = tuple.__itemsize__ * 8" in body; body = body.replace(b"MACHINE_BITS = tuple.__itemsize__ * 8", b"MACHINE_BITS = 64")
            if not i.filename.endswith(".py"): z.writestr(info, body)
            else:
                try: code = compile(body, cache[1] + i.filename, "exec", dont_inherit=True, optimize=0)
                except SyntaxError: z.writestr(info, body); continue
                pyc = b._code_to_hash_pyc(code, b"\\0" * 8, False)
                d, _, f = i.filename.rpartition("/")
                name = (d + "/" if d else "") + ("__pycache__/" + f[:-3] + ".cpython-312.pyc" if cache[0] else f[:-3] + ".pyc")
                p = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0)); p.compress_type = zipfile.ZIP_DEFLATED; p.external_attr = 0o644 << 16
                z.writestr(p, pyc); n += 1
    return out.getvalue(), n
`);
const pack=py.globals.get('pack');
for(const [f,cache,root] of [['python_stdlib.zip',false,'/lib/python312.zip/'],['numpy-2.0.2-cp312-cp312-pyodide_2024_0_wasm32.whl',false,'/lib/python3.12/site-packages/'],['numba-0.68.1-cp312-cp312-pyodide_2024_0_wasm32.whl',false,'/lib/python3.12/site-packages/']]){
  const d=readFileSync(process.argv[3]+'/'+f);py.FS.writeFile('/in',d);
  const n=py.runPython(`o, n = pack(open("/in","rb").read(), (${cache?'True':'False'}, "${root}")); open("/out","wb").write(o); n`);
  const v=Buffer.from(py.FS.readFile('/out'));writeFileSync(process.argv[4]+'/'+f,v);console.log(f,d.length,'->',v.length,'modules',n);}

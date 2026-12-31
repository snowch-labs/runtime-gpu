// SPDX-License-Identifier: MIT
// Programs in the served runtime, through its frame, in headless Chromium: Numba's CUDA
// documentation, two GPUs, ready-made PTX, the trace, and what the README says is refused.
//
//   CHROMIUM=/usr/bin/google-chrome node tests/browser/programs.mjs SITE      (see check.mjs)
//
// The programs of the documentation come from two places:
// - numba/cuda/tests/doc_examples, the tested programs that examples.rst and other pages
//   include, run without a change from the Numba package with unittest;
// - the short pieces of docs/source/cuda and cuda-reference, made into whole programs in
//   tests/numba-docs. Each file names its page and any code that was added.
//
// ALL=1 also runs the slow ones, several minutes each.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import fs from 'node:fs';
import {fileURLToPath} from 'node:url';
import {validateExecutionTrace, windowTrace} from '../../runtime/js/execution-trace.mjs';
import {open, run} from './site.mjs';
import {validateCounts, validateCycles} from '../../runtime/js/launch-observation.mjs';

if (!process.argv[2]) throw Error('usage: programs.mjs SITE');
const all = process.env.ALL === '1';
const slow = new Set(['montecarlo', 'random_pi.py']);

// doc_examples modules, with the tests the browser cannot run.
const modules = {
  cg: {}, cpu_gpu_compat: {}, laplace: {}, matmul: {}, montecarlo: {}, reduction: {},
  sessionize: {}, ufunc: {}, vecadd: {},
  // cffi is not in the runtime, and test_ex_linking_cu compiles CUDA C with nvcc.
  ffi: { skipped: 2 },
  // test_random fills a 1.8 GB array; tests/numba-docs/random_3d_reduced.py runs it smaller.
};

// The runtime leaves out Numba's own tests and its CUDA tests. These programs need one helper module
// of the first and the doc_examples of the second. So the program brings them along, unchanged, from
// the package that runtime/build.sh built. That package must be the one the site under test was made
// from: CI builds both in one job. Locally, NUMBA_WHEEL or an old build/ folder could name another one.
const wheel = process.env.NUMBA_WHEEL ?? fileURLToPath(new URL('../../build/python-packages/out/numba-0.68.1-cp312-cp312-pyodide_2024_0_wasm32.whl', import.meta.url));
const unzip = name => execFileSync('unzip', ['-p', wheel, 'numba/' + name], {encoding: 'utf8'});
const unittestProgram = (name) => {
  const files = {};
  for (const file of ['tests/__init__.py', 'tests/support.py', 'cuda/tests/__init__.py', 'cuda/tests/doc_examples/__init__.py',
    `cuda/tests/doc_examples/test_${name}.py`]) files[file] = unzip(file);
  return `import importlib, os, sys, unittest, numba, numba.cuda
if '/tmp/numba' not in numba.__path__:
    numba.__path__.append('/tmp/numba')
    numba.cuda.__path__.append('/tmp/numba/cuda')
for file, text in ${JSON.stringify(files)}.items():
    os.makedirs(os.path.dirname('/tmp/numba/' + file), exist_ok=True)
    with open('/tmp/numba/' + file, 'w') as out: out.write(text)
importlib.invalidate_caches()   # a file new in a folder that an earlier run read
from numba.cuda.tests.doc_examples import test_${name} as module
suite = unittest.defaultTestLoader.loadTestsFromModule(module)
result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
for test, tb in result.errors + result.failures:
    print(tb)
print("RESULT", result.wasSuccessful(), result.testsRun, len(result.skipped))
`;
};

const at = await open(process.argv[2]), {ask, raw, events} = at;
const start = async args => { await at.visit(); return ask('start', args); };
const cuda = (source, more) => ask('run', {source, mode: 'cuda', limit: all ? 1200000 : 300000, ...more});
async function good(source, more) {
  const reply = await cuda(source, more);
  assert.equal(reply.error, undefined, reply.error);
  return reply;
}
async function bad(source, message, more) {
  const reply = await cuda(source, more);
  assert.equal(reply.programError, true, JSON.stringify(reply));
  assert.match(reply.error, message);
  return reply;
}
const kernel = (body, args = 'x', setup = '') => `import numpy as np
from numba import cuda
${setup}
@cuda.jit
def kernel(${args}):
    ${body.split('\n').join('\n    ')}
`;

const steps = {};
for (const [name, {skipped = 0}] of Object.entries(modules)) {
  if (slow.has(name) && !all) continue;
  steps[`documentation: doc_examples/test_${name}.py`] = async () => {
    const {stdout} = await good(unittestProgram(name));
    const [, ok, ran, skips] = stdout.match(/RESULT (\w+) (\d+) (\d+)/);
    assert.deepEqual([ok, Number(skips)], ['True', skipped], stdout.slice(-3000));
    assert.ok(Number(ran) >= 1);
  };
}
// Programs that the runtime refuses, with the reason. When an instruction is tested and allowed,
// take its line out: the program must then pass. The README's list of limits changes too.
const refused = {};
const folder = new URL('../numba-docs/', import.meta.url);
for (const file of fs.readdirSync(folder).filter(name => name.endsWith('.py')).sort()) {
  if (slow.has(file) && !all) continue;
  steps[`documentation: ${file}`] = async () => {
    if (refused[file]) return void await bad(fs.readFileSync(new URL(file, folder), 'utf8'), refused[file]);
    const {stdout} = await good(fs.readFileSync(new URL(file, folder), 'utf8'), {mode: file === 'device_management.py' ? 'multi-cuda' : 'cuda'});
    if (file === 'kernel_print.py') assert.equal(stdout, '7 3.500000 text 0\n7 3.500000 text 1\n');
    else if (file === 'memory_dynshared.py') assert.match(stdout, /^3\.140000\n1078523331\n3\.140000\n1\n/m);
    else assert.match(stdout, /PASS\n$/);
  };
}

Object.assign(steps, {
  // 256 guard bytes follow each array, so an array takes that much more of the 64 MiB.
  async 'two GPUs: list, order and memory'() {
    await start();
    const inspect = `from numba import cuda
import json
print(json.dumps([cuda.is_available(), [(gpu.id, gpu.uuid) for gpu in cuda.gpus]]))
`;
    const inventory = async visible => JSON.parse((await good(inspect, {mode: 'multi-cuda', visibleDevices: visible})).stdout);
    const [available, devices] = await inventory();
    assert.equal(available, true);
    assert.deepEqual(devices.map(([ordinal]) => ordinal), [0, 1]);
    assert.notEqual(devices[0][1], devices[1][1]);
    assert.deepEqual(await inventory([1]), [true, [[0, devices[1][1]]]]);
    assert.deepEqual(await inventory([]), [false, []]);
    const reply = await raw('run', {source: inspect, mode: 'multi-cuda', visibleDevices: [1, 1]});
    assert.match(reply.error ?? reply.result.error, /distinct simulated device indices/);
    assert.deepEqual(await inventory([1, 0]), [true, [[0, devices[1][1]], [1, devices[0][1]]]]);
    const memory = await good(`import gc
import numpy as np
from numba import cuda
MiB = 1024 * 1024
with cuda.gpus[0]:
    ctx = cuda.current_context()
    assert ctx.get_memory_info() == (64 * MiB, 64 * MiB)
    a = cuda.device_array(50 * MiB, dtype=np.uint8)
    b = cuda.device_array(257, dtype=np.uint8)
    assert ctx.get_memory_info() == (14 * MiB - 1024, 64 * MiB)
with cuda.gpus[1]:
    other = cuda.current_context()
    assert other.get_memory_info() == (64 * MiB, 64 * MiB)
    c = cuda.device_array(50 * MiB, dtype=np.uint8)
    assert other.get_memory_info() == (14 * MiB - 256, 64 * MiB)
with cuda.gpus[0]:
    del a, b
    gc.collect()
    ctx.memory_manager.deallocations.clear()
    assert ctx.get_memory_info() == (64 * MiB, 64 * MiB)
    whole = cuda.device_array(64 * MiB - 256, dtype=np.uint8)
    assert ctx.get_memory_info() == (0, 64 * MiB)
    try:
        cuda.device_array(1, dtype=np.uint8)
    except cuda.cudadrv.driver.CudaAPIError as error:
        assert error.code == cuda.cudadrv.enums.CUDA_ERROR_OUT_OF_MEMORY
    else:
        raise AssertionError("Allocation exceeded the selected device's budget")
print("PASS")
`, {mode: 'multi-cuda', visibleDevices: [1, 0]});
    assert.equal(memory.stdout, 'PASS\n');
    assert.deepEqual(await inventory(), [true, devices]);
  },
  async 'two GPUs: names that the page gives'() {
    await start();
    const ids = ['GPU-d07db649-52bc-49bb-9231-000000000108', 'GPU-d07db649-52bc-49bb-9231-000000000205'];
    const source = "from numba import cuda\nprint(','.join(gpu.uuid for gpu in cuda.gpus))";
    const named = async (visibleDevices, deviceUuids) => { const reply = await raw('run', {source, mode: 'multi-cuda', visibleDevices, deviceUuids}); return reply.ok ? reply.result : reply; };
    for (const wrong of [[ids[0], ids[0]], ['GPU-invalid'], [ids[0]]]) assert.match((await named([1], wrong)).error, /distinct GPU UUIDs/);
    for (const visible of [[1, 0], [0], [], [1]]) {
      const reply = await named(visible, ids);
      assert.equal(reply.error, undefined);
      assert.equal(reply.stdout.trim(), visible.map(slot => ids[slot]).join(','));
    }
    assert.match((await named([0], ids.toReversed())).error, /Stop and start the runtime/);
  },
  async 'two GPUs: copies between them, and nothing left from the run before'() {
    await start();
    const source = n => `import numpy as np
from numba import cuda
cuda.select_device(0)
sent = cuda.to_device(np.arange(${n}, dtype=np.int32))
source_context = cuda.current_context()
cuda.select_device(1)
received = cuda.device_array(${n}, dtype=np.int32)
target = cuda.current_context()
assert target.can_access_peer(0)
target.enable_peer_access(source_context.handle)
received.copy_to_device(sent)
assert (received.copy_to_host() == np.arange(${n})).all()
try:
    target.enable_peer_access(source_context.handle)
except cuda.cudadrv.driver.CudaAPIError as error:
    assert error.code == cuda.cudadrv.enums.CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
else:
    raise AssertionError("Enabling peer access twice in one run must fail")
print("PASS")
`;
    // The same worker runs the program three times, as a learner's edits do.
    for (const n of [4000, 2000, 2000]) {
      const reply = await good(source(n), {mode: 'multi-cuda'});
      assert.equal(reply.stdout, 'PASS\n');
      assert.ok(reply.transportReport.links.some(link => link.bytes === 4 * n), JSON.stringify(reply.transportReport));
    }
  },
  async 'ready-made PTX: the first run needs no compiler'() {
    await start();
    const source = kernel('x[0] = x[0] * 2 + 1') + 'x = cuda.to_device(np.array([20.5]))\nkernel[1, 1](x)\nprint(x.copy_to_host()[0])\n';
    const made = await good(source, {entries: true});
    assert.equal(made.stdout, '42.0\n');
    assert.deepEqual([made.kernels.ready, made.kernels.compiled, Object.keys(made.entries).length], [0, 1, 1]);
    await start({ready: made.entries, compiler: 'late'});
    const reply = await good(source);
    assert.deepEqual([reply.stdout, reply.kernels.ready, reply.kernels.compiled], ['42.0\n', 1, 0]);
    assert.deepEqual((await events()).filter(e => e.event === 'compiler'), []);
    // A changed program compiles here, and the result is the changed program's.
    const changed = await good(source.replace('+ 1', '+ 3'));
    assert.deepEqual([changed.stdout, changed.kernels.compiled, changed.kernels.starts], ['44.0\n', 1, 2]);
  },
  async 'the trace belongs to its run'() {
    await start();
    const source = kernel('x[0] += 1') + 'x = cuda.to_device(np.zeros(1))\nkernel[1, 1](x)\nkernel[1, 1](x)\nprint(x.copy_to_host()[0])\n';
    // As a course's page does: it measures the whole run and puts the worker's parts in.
    const clock = () => at.page.evaluate(() => Math.round((performance.timeOrigin + performance.now()) * 1000));
    let time = await clock();
    const whole = windowTrace('one', 'program', () => time);
    const reply = await good(source, {traceId: 'one', traceOriginUs: whole.originUs});
    for (const {event, ...part} of await events()) if (event === 'trace') whole.receive(part);
    time = await clock();
    const trace = whole.finish('completed', reply.traceSummary);
    assert.deepEqual([trace.complete, trace.overflow], [true, false]);
    assert.ok(validateExecutionTrace(trace, 'one', 'program'));
    assert.deepEqual(trace.events.filter(e => e.kind === 'launch').map(e => [e.grid, e.block]), [[[1, 1, 1], [1, 1, 1]], [[1, 1, 1], [1, 1, 1]]]);
    assert.equal(trace.events.at(-1).kind, 'finish');
  },
  async 'counts of each line, only when asked for'() {
    await start();
    const source = `import numpy as np
from numba import cuda

@cuda.jit
def two_ways(a, c, d):
    i = cuda.grid(1)
    if i < 8:
        c[i] = a[i] * 2
    else:
        d[i] = a[i] + 1

a = cuda.to_device(np.arange(32, dtype=np.float32))
c = cuda.to_device(np.zeros(32, np.float32))
d = cuda.to_device(np.zeros(32, np.float32))
two_ways[1, 32](a, c, d)
print(c.copy_to_host()[:3], d.copy_to_host()[8:10])
`;
    const plain = await good(source);
    assert.equal(plain.launchReport.launches[0].counts, undefined);
    const counted = await good(source, {counts: true});
    assert.equal(counted.stdout, plain.stdout);
    const counts = validateCounts(counted.launchReport.launches[0].counts);
    assert.ok(counts, JSON.stringify(counted.launchReport));
    const line = n => counts.lines.find(row => row.line === n);
    // 8 threads take the first branch while 24 wait, and the other way round.
    assert.equal(line(8).idle / line(8).warpSteps, 24);
    assert.equal(line(10).idle / line(10).warpSteps, 8);
    assert.deepEqual(counts.warps.map(w => w.warp), [0]);
    await assert.rejects(ask('run', {source, counts: 'yes'}));
  },
  async 'cycles of each launch in the model GPU, only when asked for'() {
    await start();
    const source = `import numpy as np
from numba import cuda

# Five arrays give the kernel a long name in the PTX (more than 250 characters).
@cuda.jit
def scale(a, b, c, d, out):
    i = cuda.grid(1)
    if i < a.size:
        out[i] = a[i] * 2 + b[0] + c[0] + d[0]

a = cuda.to_device(np.arange(4096, dtype=np.float32))
z = cuda.to_device(np.zeros(1, dtype=np.float32))
out = cuda.device_array_like(a)
scale[4, 1024](a, z, z, z, out)
scale[4, 1024](a, z, z, z, out)
print(out.copy_to_host()[:3], out.copy_to_host()[-1])
`;
    const plain = await good(source);
    assert.equal(plain.launchReport.launches[0].cycles, undefined);
    const timed = await good(source, {cycles: true});
    assert.equal(timed.stdout, plain.stdout);
    const [first, second] = timed.launchReport.launches.map(l => validateCycles(l.cycles));
    assert.ok(first && second, JSON.stringify(timed.launchReport).slice(0, 2000));
    assert.equal(first.blockCount, 4);
    assert.equal(first.sms, 2);
    assert.ok(first.blocksPerSM >= 2, String(first.blocksPerSM));
    assert.equal(first.warps.length, 64);
    assert.ok(first.cycles > 0 && first.threadInstructions > 4096);
    // Each warp's numbers cover its block, and the timeline follows the first block.
    const states = w => ['issued', 'value', 'memory', 'turn', 'unit', 'barrier', 'instruction', 'finishing'].reduce((n, k) => n + w[k], 0);
    for (const w of first.warps) {
      const b = first.blocks.find(b => b.block === w.block);
      assert.equal(states(w), b.end - b.start + 1, JSON.stringify(w));
    }
    assert.ok(first.timeline.length > 0 && first.timeline[0].sm === first.blocks[0].sm);
    // The second launch finds in the L2 what the first read and wrote.
    assert.ok(first.caches.l2.misses > 0);
    assert.ok(second.caches.l2.hits > first.caches.l2.hits);
    assert.ok(second.cycles < first.cycles, `${first.cycles} ${second.cycles}`);
    // A new run starts with empty caches.
    const again = await good(source, {cycles: true});
    assert.equal(validateCycles(again.launchReport.launches[0].cycles).caches.l2.hits, first.caches.l2.hits);
    assert.equal((await good(source)).launchReport.launches[0].cycles, undefined);
    await assert.rejects(ask('run', {source, cycles: 'yes'}));
    await assert.rejects(ask('run', {source, cycles: true, counts: true}), /counts or for cycles/);
    await assert.rejects(ask('run', {source, mode: 'multi-cuda', cycles: true}), /one simulated GPU/);
    // A launch past 500,000 cycles ends the runtime; a new start works.
    const spin = `from numba import cuda
import numpy as np

@cuda.jit
def spin(x):
    v = x[0]
    for k in range(1000000):
        v = v * 0.5 + 1.0
    x[0] = v

x = cuda.to_device(np.zeros(1, np.float32))
spin[1, 1](x)
`;
    const stopped = await raw('run', {source: spin, mode: 'cuda', cycles: true, limit: 300000});
    assert.equal(stopped.code, 'crash', JSON.stringify(stopped));
    assert.match(stopped.error, /did not end within 500,000 cycles/);
    await start();
    assert.equal((await good(source, {cycles: true})).stdout, plain.stdout);
  },
  async 'the names and the advice that a page chose'() {
    const alias = `import numba
try:
    import numba_cuda_mlir
    from numba_cuda_mlir import cuda
    print("aliased", numba_cuda_mlir is numba, cuda is numba.cuda)
except ModuleNotFoundError as error:
    print("not found", error.name)
`;
    // recipes/libm has no j0f.
    const missing = kernel('x[0] = libdevice.j0f(x[0])', 'x', 'from numba.cuda import libdevice') + 'x = cuda.to_device(np.ones(1, np.float32))\nkernel[1, 1](x)\n';
    await start();
    assert.equal((await good(alias)).stdout, 'not found numba_cuda_mlir\n');
    await bad(missing, /The device function j0f is not available in the browser\.\s*$/);
    await start({config: {unavailableDeviceFunctionAdvice: 'Run it on a real GPU.', moduleAliases: {numba_cuda_mlir: 'numba', 'numba_cuda_mlir.types': 'numba.types'}}});
    assert.equal((await good(alias)).stdout, 'aliased True True\n');
    await bad(missing, /j0f is not available in the browser\. Run it on a real GPU\.\s*$/);
    await at.visit();
    assert.match((await raw('start', {config: {moduleAliases: {mine: 'numpy'}}})).error, /cannot alias mine to numpy/);
  },
  async 'a page\'s own words in help(), before Numba\'s'() {
    // One object of each kind: a function, an intrinsic, a stub class, a function in a class, a device function.
    const names = ['numba.cuda.jit', 'numba.cuda.grid', 'numba.cuda.atomic.add', 'numba.cuda.cudadrv.driver.Event.record',
      'numba.cuda.shfl_down_sync'];
    const docs = Object.fromEntries(names.map(name => [name, `Our words for ${name}.`]));
    const source = 'from numba import cuda\n' + ['cuda.jit', 'cuda.grid', 'cuda.atomic.add', 'cuda.event().record',
      'cuda.shfl_down_sync'].map(name => `help(${name})\n`).join('');
    // A second name of an object that has its words is not set: its text would stand under the object's own.
    const shown = await start({config: {docs: {...docs, 'numba.cuda.nothere': 'Not set.', 'numba.cuda.decorators.jit': 'Not set.',
      // A bound method (a class method) takes them through its function; a name outside numba has its own heading.
      'numba.cuda.cudadrv.dummyarray.Array.from_desc': 'Our words for from_desc.', 'json.dumps': 'Our words for dumps.'}}});
    assert.deepEqual(shown.docsNotSet.map(({name}) => name), ['numba.cuda.nothere', 'numba.cuda.decorators.jit']);
    assert.equal(shown.docsNotSet[1].reason, 'same object as numba.cuda.jit');
    const {stdout} = await good(source);
    for (const name of names) assert.match(stdout, new RegExp(`Our words for ${name.replaceAll('.', '\\.')}\\.\\n( \\|)?\\n( \\|  |    )Numba's own description:\\n`));
    assert.match(stdout, /Numba's own description:\n    JIT compile a Python function for CUDA GPUs\./);
    assert.doesNotMatch(stdout, /Not set/);
    const more = (await good('import json\nfrom numba.cuda.cudadrv.dummyarray import Array\nhelp(Array.from_desc)\nhelp(json.dumps)\n')).stdout;
    assert.match(more, /Our words for from_desc\./);
    assert.match(more, /Our words for dumps\.\n\n    Its own description:\n/);
    // The same in every run, and gone after a start without them.
    assert.equal((await good(source)).stdout, stdout);
    const plain = await start();
    assert.equal(plain.docsNotSet, undefined);
    assert.doesNotMatch((await good(source)).stdout, /Our words|Numba's own description/);
    // A class method named by two paths is one function: the second name is not set. A name through an alias
    // of numba gets the heading of the object's module, Numba's, not of the name.
    const again = await start({config: {moduleAliases: {course_numba: 'numba'}, docs: {
      'numba.cuda.cudadrv.dummyarray.Array.from_desc': 'Our words for from_desc.',
      'numba.cuda.cudadrv.devicearray.dummyarray.Array.from_desc': 'Not set.', 'course_numba.cuda.stream': 'Our words for stream.'}}});
    assert.deepEqual(again.docsNotSet, [{name: 'numba.cuda.cudadrv.devicearray.dummyarray.Array.from_desc',
      reason: 'same object as numba.cuda.cudadrv.dummyarray.Array.from_desc'}]);
    const aliased = (await good('from numba import cuda\nfrom numba.cuda.cudadrv.dummyarray import Array\nhelp(Array.from_desc)\nhelp(cuda.stream)\n')).stdout;
    assert.doesNotMatch(aliased, /Not set/);
    assert.match(aliased, /Our words for stream\.\n\n    Numba's own description:\n/);
    await at.visit();
    assert.match((await raw('start', {config: {docs: {'numba.cuda.jit': ''}}})).error, /docs: the text for numba\.cuda\.jit/);
  },
  async 'copies, the modelled timeline and the simulated disk'() {
    await start({config: {moduleAliases: {course: 'gpu_model'}}});
    const work = 'import numpy as np\nfrom numba import cuda\nfrom course import model, read_into_gpu\n\n' +
      '@cuda.jit\ndef work(a):\n    i = cuda.grid(1)\n    if i < a.size:\n        a[i] += 1\n\n';
    // Copies are counted on every run; the runtime's own are not.
    const many = work + 'parts = [cuda.to_device(np.ones(1024, np.float32)) for _ in range(100)]\nwork[4, 256](parts[0])\n' +
      'print(parts[0].copy_to_host()[:2])\nmodel.vary("copy_cost_us", 0, 50, steps=6)\n';
    const plain = await good(many);
    assert.deepEqual(plain.copyReport.links, [{from: 'cpu', to: 0, copies: 100, bytes: 409600, pageable: 100},
      {from: 0, to: 'cpu', copies: 1, bytes: 4096, pageable: 1}]);
    assert.equal(plain.timelineReport, undefined);
    // vary: one run, and each microsecond more on each copy adds one per copy.
    const varied = (await good(many, {timeline: true})).timelineReport;
    assert.equal(varied.ops.length, 102);
    const totals = varied.vary.values.map(v => v.totalUs);
    for (let k = 1; k < totals.length; k++) assert.ok(Math.abs(totals[k] - totals[k - 1] - 10 * 101) < 1e-6, totals.join());
    await assert.rejects(ask('run', {source: many, mode: 'cuda', timeline: 'yes'}), /true or false/);
    await assert.rejects(ask('run', {source: many, mode: 'multi-cuda', timeline: true}), /one simulated GPU/);
    // Pinned memory in two streams: copies and kernels overlap, and nothing is pageable.
    const streams = work + 'ss = [cuda.stream(), cuda.stream()]\nhost = [cuda.pinned_array(1 << 18, np.float32) for _ in range(4)]\n' +
      'for k, h in enumerate(host):\n    h[:] = 1\n    d = cuda.to_device(h, stream=ss[k % 2])\n    work[1024, 256, ss[k % 2]](d)\n' +
      '    d.copy_to_host(h, stream=ss[k % 2])\ncuda.synchronize()\nprint(host[3][:2])\n';
    const overlapped = await good(streams, {timeline: true});
    assert.equal(overlapped.stdout, '[2. 2.]\n');
    assert.ok(overlapped.copyReport.links.every(l => l.pageable === 0), JSON.stringify(overlapped.copyReport));
    const ops = overlapped.timelineReport.ops;
    const kernel = ops.find(o => o.kind === 'kernel'), copy = ops.find(o => o.kind === 'copy' && o.stream === 2);
    assert.ok(copy.startUs < kernel.endUs && copy.endUs > kernel.startUs, 'a copy of stream 2 runs while stream 1 computes');
    assert.deepEqual([...new Set(ops.map(o => o.stream))].sort(), [1, 2]);
    // A missing wait fails the run, whatever the numbers, and still reports; with the wait it passes.
    const race = wait => work + 'copy, compute = cuda.stream(), cuda.stream()\nh = cuda.pinned_array(1024, np.float32)\nh[:] = 1\n' +
      'd = cuda.to_device(h, stream=copy)\n' + (wait ? 'e = cuda.event()\ne.record(copy)\ne.wait(compute)\n' : '') +
      'work[4, 256, compute](d)\ncuda.synchronize()\nprint(d.copy_to_host()[:2])\n';
    const raced = await cuda(race(false), {timeline: true});
    assert.match(raced.error, /^MissingWait: main\.py, lines 14 and 15: a copy to the GPU in stream 1 and the kernel work in stream 2/);
    assert.deepEqual(raced.timelineReport.missingWaits, [{lines: [14, 15]}]);
    assert.equal(raced.stdout, '[2. 2.]\n');
    assert.equal((await good(race(true), {timeline: true})).timelineReport.missingWaits, undefined);
    // A read from the disk into a pinned buffer that a copy in a stream may still read is a missing wait too.
    // From pageable memory the copy goes through the driver's buffer, so the same program is right.
    const refill = (wait, host) => work + "np.ones(1024, np.float32).tofile('/disk/one.bin')\ns = cuda.stream()\n" +
      `h = ${host}\nh[:] = 2\nd = cuda.to_device(h, stream=s)\n` + (wait ? 's.synchronize()\n' : '') +
      "with open('/disk/one.bin', 'rb') as f:\n    f.readinto(h)\ncuda.synchronize()\nprint(d.copy_to_host()[:2])\n";
    const refilled = await cuda(refill(false, 'cuda.pinned_array(1024, np.float32)'), {timeline: true});
    assert.match(refilled.error, /^MissingWait: main\.py, lines 15 and 17: a copy to the GPU in stream 1 and a read from the disk into a pinned buffer/);
    assert.equal(refilled.stdout, '[2. 2.]\n');
    assert.equal((await good(refill(true, 'cuda.pinned_array(1024, np.float32)'), {timeline: true})).timelineReport.missingWaits, undefined);
    assert.equal((await good(refill(false, 'np.zeros(1024, np.float32)'), {timeline: true})).timelineReport.missingWaits, undefined);
    // prepare() and events: the elapsed time is the model's.
    const timed = await good('import numpy as np\nfrom numba import cuda\nfrom course import model\nmodel.cpu_us_per_mb = 1000\n' +
      'a, b = cuda.event(), cuda.event()\na.record()\nmodel.prepare(np.ones(1 << 18, np.float32))\nb.record()\nb.synchronize()\n' +
      'print(round(cuda.event_elapsed_time(a, b), 3))\n', {timeline: true});
    assert.equal(timed.stdout, '1.0\n');
    // The settings go back at the start of each run, and a wrong one fails with a reason.
    assert.match((await cuda('from course import model\nmodel.copy_cost_us = -3\n')).error, /ModelError: model\.copy_cost_us must be 0 or more\./);
    assert.equal((await good('from course import model\nprint(model.copy_cost_us, model.direct_path)\n')).stdout, '10.0 False\n');
    // The disk: through the CPU, read_into_gpu off gives the same reports; on, no copy and no CPU stage.
    const disk = how => work + (how === 'on' ? 'model.direct_path = True\n' : '') +
      "np.arange(1 << 20, dtype=np.float32).tofile('/disk/data.bin')\n" + (how === 'plain' ?
        "with open('/disk/data.bin', 'rb') as f:\n    d = cuda.to_device(np.frombuffer(f.read(), np.float32))\n" :
        "d = cuda.device_array(1 << 20, np.float32)\nread_into_gpu('/disk/data.bin', d)\n") +
      'work[4096, 256](d)\nprint(d.copy_to_host()[:3])\n';
    const runs = {};
    for (const how of ['plain', 'off', 'on']) runs[how] = await good(disk(how), {timeline: true});
    for (const r of Object.values(runs)) assert.equal(r.stdout, '[1. 2. 3.]\n');
    const toGpu = r => r.copyReport.links.filter(l => l.from === 'cpu');
    assert.deepEqual(toGpu(runs.plain), [{from: 'cpu', to: 0, copies: 1, bytes: 4194304, pageable: 1}]);
    assert.deepEqual(toGpu(runs.off), toGpu(runs.plain));
    assert.deepEqual(toGpu(runs.on), []);
    assert.deepEqual(runs.plain.diskReport.reads.map(r => [r.file, r.bytes, r.route]), [['data.bin', 4194304, 'cpu']]);
    assert.deepEqual(runs.off.diskReport.reads.map(r => r.route), ['cpu']);
    assert.deepEqual(runs.on.diskReport.reads.map(r => r.route), ['direct']);
    assert.equal(runs.off.timelineReport.totalUs, runs.plain.timelineReport.totalUs);
    const busy = (r, e) => r.timelineReport.engines.find(x => x.engine === e).busyUs;
    assert.ok(busy(runs.plain, 'cpu') > busy(runs.on, 'cpu') && busy(runs.on, 'to the GPU') === 0);
    assert.ok(runs.on.timelineReport.totalUs < runs.plain.timelineReport.totalUs);
    // A run gives all its GPU memory back: an array kept to the end of each run once piled up in the 64 MiB.
    const free = 'from numba import cuda\nprint(cuda.current_context().get_memory_info()[0])\n';
    const before = (await good(free)).stdout;
    // A kernel's function holds the program's globals, and Numba keeps the kernel.
    const kept = `from numba import cuda
import numpy as np
@cuda.jit
def one(a):
    a[0] = 1
kept = cuda.to_device(np.ones(1 << 20, np.float32))
one[1, 1](kept)
`;
    for (let k = 0; k < 3; k++) await good(kept);
    assert.equal((await good(free)).stdout, before);
    // The disk is empty at the start of the next run.
    assert.equal((await good('import os\nprint(os.listdir("/disk"))\n')).stdout, '[]\n');
    // Pieces of one array in two streams are separate; the legacy default stream is stream 0.
    const halves = work + 'ss = [cuda.stream(), cuda.stream()]\nh = cuda.pinned_array(1 << 16, np.float32)\nh[:] = 1\n' +
      'd = cuda.device_array(1 << 16, np.float32)\nhalf = 1 << 15\nfor k in range(2):\n    p = slice(k * half, (k + 1) * half)\n' +
      '    d[p].copy_to_device(h[p], stream=ss[k])\n    work[128, 256, ss[k]](d[p])\n    d[p].copy_to_host(h[p], stream=ss[k])\n' +
      'cuda.synchronize()\nprint(h.sum())\n';
    const halved = await good(halves, {timeline: true});
    assert.equal(halved.stdout, '131072.0\n');
    assert.equal(halved.timelineReport.missingWaits, undefined);
    const legacy = await good(work + 'h = cuda.pinned_array(1024, np.float32)\nh[:] = 1\nd = cuda.to_device(h, stream=cuda.legacy_default_stream())\n' +
      'work[4, 256, cuda.stream()](d)\ncuda.synchronize()\n', {timeline: true});
    assert.deepEqual(legacy.timelineReport.ops.map(o => o.stream), [0, 1]);
    // A wrong setting and a missing wait together: the setting's error, and the runtime keeps going.
    const both = await cuda(race(false).replace("model, read_into_gpu", "model, read_into_gpu\nmodel.kernel_us = 'cycles'"), {timeline: true});
    assert.match(both.error, /ModelError: model\.kernel_us is 'cycles', but this run has no cycles/);
    // A file of the disk: a bytes path, text, and a loop over its lines are counted in bytes.
    const lines = await good("open('/disk/t.txt', 'w').write('ab\\ncd\\n')\nprint(len(list(open(b'/disk/t.txt'))))\n" +
      "f = open('/disk/t.txt')\nprint(next(f), end='')\n");
    assert.equal(lines.stdout, '2\nab\n');
    assert.deepEqual(lines.diskReport.reads.map(r => r.bytes), [3, 3, 3]);
  },
  async 'managed memory: one array for the CPU and the GPU, and its pages on the timeline'() {
    await start({config: {moduleAliases: {course: 'gpu_model'}}});
    const managed = (steps, read) => `import numpy as np
from numba import cuda

@cuda.jit
def twice(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] *= 2

` + `a = cuda.managed_array(1 << 18, np.float32)\na[:] = 1\nfor step in range(${steps}):\n` +
      `    twice[1024, 256](a)\n    cuda.synchronize()\n${read}print(a[0], a[-1], cuda.get_current_device().MANAGED_MEMORY)\n`;
    // The CPU sees what the kernel wrote, and the kernel what the CPU wrote, with no copy in the program.
    const plain = await good(managed(3, '    a[0] = 5\n'));
    assert.equal(plain.stdout, '5.0 8.0 1\n');
    assert.deepEqual(plain.copyReport.links, []);
    // On the timeline: 1 MB is 16 pages of 64 KB, which move in before each kernel and out after each wait.
    const timed = await good(managed(2, ''), {timeline: true});
    assert.equal(timed.stdout, '4.0 4.0 1\n');
    const moves = timed.timelineReport.ops.map(o => [o.kind, o.direction, o.pages, o.bytes, o.line]);
    assert.deepEqual(moves, [['migrate', 'in', 16, 1 << 20, 13], ['kernel', undefined, undefined, undefined, 13],
      ['migrate', 'out', 16, 1 << 20, 14], ['migrate', 'in', 16, 1 << 20, 13], ['kernel', undefined, undefined, undefined, 13],
      ['migrate', 'out', 16, 1 << 20, 14]]);
    assert.equal(timed.timelineReport.model.fault_us, 20);
    // Pages on the GPU stay there for the next kernel, until the CPU changes one: that page comes back first.
    const read = `import numpy as np
from numba import cuda

@cuda.jit
def copy(a, b):
    i = cuda.grid(1)
    if i < a.size:
        b[i] = a[i]

` + 'a = cuda.managed_array(1 << 18, np.float32)\nb = cuda.device_array(1 << 18, np.float32)\n' +
      'a[:] = 1\ncopy[1024, 256](a, b)\ncopy[1024, 256](a, b)\ncuda.synchronize()\na[0] = 5\ncopy[1024, 256](a, b)\n' +
      'cuda.synchronize()\nprint(b.copy_to_host()[:2])\n';
    const kept = await good(read, {timeline: true});
    assert.equal(kept.stdout, '[5. 1.]\n');
    assert.deepEqual(kept.timelineReport.ops.filter(o => o.kind !== 'copy').map(o => [o.kind, o.direction, o.pages, o.line]),
      [['migrate', 'in', 16, 13], ['kernel', undefined, undefined, 13], ['kernel', undefined, undefined, 14],
        ['migrate', 'out', 1, 17], ['migrate', 'in', 1, 17], ['kernel', undefined, undefined, 17]]);
    // A wait for one stream brings back only the pages of the kernels in that stream.
    const two = `import numpy as np
from numba import cuda

@cuda.jit
def twice(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] *= 2

a = cuda.managed_array(1 << 18, np.float32)
b = cuda.managed_array(1 << 18, np.float32)
a[:] = 1
b[:] = 1
s1, s2 = cuda.stream(), cuda.stream()
twice[1024, 256, s1](a)
twice[1024, 256, s2](b)
s1.synchronize()
s2.synchronize()
print(a[0], b[0])
`;
    const lineOf = (source, text) => source.split('\n').findIndex(l => l.includes(text)) + 1;
    const split = await good(two, {timeline: true});
    assert.equal(split.stdout, '2.0 2.0\n');
    assert.deepEqual(split.timelineReport.ops.filter(o => o.kind === 'migrate' && o.direction === 'out').map(o => [o.pages, o.line]),
      [[16, lineOf(two, 's1.synchronize')], [16, lineOf(two, 's2.synchronize')]]);
    // A page that kernels in two streams wrote moves back only once the CPU has waited for both.
    // Here the CPU waits first for the stream of the kernel that wrote last.
    const both = two.replace('twice[1024, 256, s2](b)', 'twice[1024, 256, s2](a)')
      .replace('s1.synchronize()\ns2.synchronize()', 's2.synchronize()\ns1.synchronize()');
    assert.notEqual(both, two.replace('twice[1024, 256, s2](b)', 'twice[1024, 256, s2](a)'));
    const shared = await good(both, {timeline: true});
    assert.equal(shared.stdout, '4.0 1.0\n');
    assert.deepEqual(shared.timelineReport.ops.filter(o => o.kind === 'migrate' && o.direction === 'out').map(o => [o.pages, o.line]),
      [[16, lineOf(both, 's1.synchronize')]]);
    // Managed memory has 64 MiB of its own, taken at the first managed array, so later arrays fit however much
    // memory the CPU has taken since. Before, each array went wherever the heap had room, and above 504 MiB
    // the simulator does not take an address as GPU memory. Each array takes 256 bytes more than its size, so a
    // fourth of 16 MiB does not fit.
    const arena = more => 'import numpy as np\nfrom numba import cuda\nkept = [cuda.managed_array(16 << 20, np.uint8)]\n' +
      `big = np.ones(440 << 20, np.uint8)\nkept += [cuda.managed_array(16 << 20, np.uint8) for k in range(${more})]\n` +
      'print(len(kept), all(int(a.device_ctypes_pointer.value) + a.nbytes <= 0x1F880000 for a in kept))\n';
    assert.equal((await good(arena(2))).stdout, '3 True\n');
    await bad(arena(3), /OUT_OF_MEMORY/);
    // A read from the disk into managed memory that a kernel may still use is a missing wait.
    const into = wait => `import numpy as np
from numba import cuda

@cuda.jit
def twice(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] *= 2

np.ones(1 << 18, np.float32).tofile('/disk/m.bin')
a = cuda.managed_array(1 << 18, np.float32)
s = cuda.stream()
twice[1024, 256, s](a)
${wait ? 's.synchronize()\n' : ''}with open('/disk/m.bin', 'rb') as f:
    f.readinto(a)
cuda.synchronize()
print(a[0])
`;
    const early = await cuda(into(false), {timeline: true});
    assert.match(early.error, /^MissingWait: main\.py, lines 13 and 15: the kernel twice in stream 1 and a read from the disk into managed memory/);
    assert.equal((await good(into(true), {timeline: true})).stdout, '1.0\n');
    // The timing model, and a write past the end, as for any GPU array.
    assert.equal((await good(managed(1, ''), {cycles: true})).stdout, '2.0 2.0 1\n');
    await bad(kernel('x[8] = 1', 'x') + 'x = cuda.managed_array(8, np.uint8)\nkernel[1, 1](x)\ncuda.synchronize()\n', /past the end/i);
  },
  async 'limits: threads, memory and writes past the end'() {
    await start();
    const call = shape => kernel('pass', '') + `kernel[${shape}]()\nprint("ran")\n`;
    assert.equal((await good(call('1, 1024'))).stdout, 'ran\n');
    await bad(call('1, 1025'), /1,?024|INVALID/i);
    await bad(call('1025, 1024'), /1,?048,?576|INVALID|threads/i);
    await bad('from numba import cuda\nimport numpy as np\ncuda.device_array(65 * 1024 * 1024, dtype=np.uint8)\n', /memory/i);
    const past = offset => kernel('x[8 + shift] = 1', 'x, shift') + `x = cuda.to_device(np.zeros(8, dtype=np.uint8))\nkernel[1, 1](x, ${offset})\nx.copy_to_host()\nprint("ran")\n`;
    await bad(past(0), /past the end|outside|beyond/i);
    assert.equal((await good(past(100000))).stdout, 'ran\n');           // too far away: not noticed
    // A program that failed leaves nothing behind.
    assert.equal((await good(call('2, 4'))).stdout, 'ran\n');
  },
  async 'a program that makes new kernels for ever ends with a message'() {
    await start();
    const source = `from numba import cuda
import numpy as np
n = 0
while True:
    n += 1
    exec(f"def f(x):\\n    x[0] = {n}")
    kernel = cuda.jit(f)
    x = cuda.to_device(np.zeros(1))
    kernel[1, 1](x)
    if n == 5: print("five kernels"); break
`;
    const reply = await good(source);
    assert.deepEqual([reply.stdout, reply.kernels.starts], ['five kernels\n', 6]);
  },
});

await at.visit();
await ask('start');
await run(at, steps);

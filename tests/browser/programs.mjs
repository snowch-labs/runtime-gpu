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

// The runtime leaves out Numba's own tests, and these programs need one helper module of them.
// So the program brings that one along, from the package that runtime/build.sh built.
const wheel = process.env.NUMBA_WHEEL ?? fileURLToPath(new URL('../../build/python-packages/out/numba-0.68.1-cp312-cp312-pyodide_2024_0_wasm32.whl', import.meta.url));
const helper = name => JSON.stringify(execFileSync('unzip', ['-p', wheel, 'numba/tests/' + name], {encoding: 'utf8'}));
const unittestProgram = (name) => `import os, sys, unittest, numba
if '/tmp/numba' not in numba.__path__:
    os.makedirs('/tmp/numba/tests')
    for file, text in {'__init__.py': ${helper('__init__.py')}, 'support.py': ${helper('support.py')}}.items():
        with open('/tmp/numba/tests/' + file, 'w') as out: out.write(text)
    numba.__path__.append('/tmp/numba')
from numba.cuda.tests.doc_examples import test_${name} as module
suite = unittest.defaultTestLoader.loadTestsFromModule(module)
result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
for test, tb in result.errors + result.failures:
    print(tb)
print("RESULT", result.wasSuccessful(), result.testsRun, len(result.skipped))
`;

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

// Numba's CUDA documentation, run in the browser runtime (Numba on GPGPU-Sim).
//
// Two sources:
// - numba/cuda/tests/doc_examples, the tested programs that examples.rst and
//   other pages include, run unmodified from the Numba wheel with unittest;
// - the inline snippets of docs/source/cuda and cuda-reference, completed into
//   programs in tests/numba-docs (each file names its page and any glue).
//
// NUMBA_DOCS_ALL=1 also runs the slow ones (several minutes each).
import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";
import { test } from "node:test";
import { launchChromium, serveBuild } from "./browser-support.mjs";

const all = process.env.NUMBA_DOCS_ALL === "1";
const slow = new Set(["montecarlo", "random_pi.py"]);

// doc_examples modules, with the tests the browser cannot run.
const modules = {
  cg: {}, cpu_gpu_compat: {}, laplace: {}, matmul: {}, montecarlo: {}, reduction: {},
  sessionize: {}, ufunc: {}, vecadd: {},
  // cffi is not in the runtime, and test_ex_linking_cu compiles CUDA C with nvcc.
  ffi: { skipped: 2 },
  // test_random fills a 1.8 GB array; tests/numba-docs/random_3d_reduced.py runs it smaller.
};

const unittestProgram = (name) => `import sys, unittest
from numba.cuda.tests.doc_examples import test_${name} as module
suite = unittest.defaultTestLoader.loadTestsFromModule(module)
result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
for test, tb in result.errors + result.failures:
    print(tb)
print("RESULT", result.wasSuccessful(), result.testsRun, len(result.skipped))
`;

function runInSimulator(page, source, mode = "cuda", visibleDevices, deviceUuids) {
  return page.evaluate(({ source, mode, visibleDevices, deviceUuids }) => {
    window.docWorker ??= new Worker(new URL("./run-worker.mjs", location.href), { type: "module" });
    return new Promise((resolve) => {
      window.docWorker.onmessage = ({ data }) => {
        if (data.runId === 1 && ("stdout" in data || "error" in data)) resolve(data);
      };
      window.docWorker.postMessage({ type: "run", source, filename: "/program.py", runId: 1, traceOriginUs: 0, mode, visibleDevices, deviceUuids });
    });
  }, { source, mode, visibleDevices, deviceUuids });
}

test("Numba's CUDA documentation examples run on GPGPU-Sim", { timeout: all ? 1_800_000 : 600_000 }, async (t) => {
  const url = await serveBuild(t);
  const browser = await launchChromium(t);
  const page = await browser.newPage();
  await page.goto(url);
  const run = (source, mode) => runInSimulator(page, source, mode);

  for (const [name, { skipped = 0 }] of Object.entries(modules)) {
    if (slow.has(name) && !all) continue;
    await t.test(`doc_examples/test_${name}.py`, async () => {
      const result = await run(unittestProgram(name));
      assert.equal(result.error, undefined, result.error);
      const [, ok, ran, skips] = result.stdout.match(/RESULT (\w+) (\d+) (\d+)/);
      assert.equal(ok, "True", result.stdout.slice(-3000));
      assert.equal(Number(skips), skipped, result.stdout.slice(-3000));
      assert.ok(Number(ran) >= 1);
    });
  }

  const directory = new URL("./numba-docs/", import.meta.url);
  for (const file of (await readdir(directory)).filter((f) => f.endsWith(".py")).sort()) {
    if (slow.has(file) && !all) continue;
    await t.test(file, async () => {
      const source = await readFile(new URL(file, directory), "utf8");
      const result = await run(source, file === "device_management.py" ? "multi-cuda" : "cuda");
      assert.equal(result.error, undefined, result.error);
      if (file === "kernel_print.py") assert.equal(result.stdout, "7 3.500000 text 0\n7 3.500000 text 1\n");
      else if (file === "memory_dynshared.py") assert.match(result.stdout, /^3\.140000\n1078523331\n3\.140000\n1\n/m);
      else assert.match(result.stdout, /PASS\n$/);
    });
  }
});

test("device inventory, memory and visibility follow the simulated allocation", { timeout: 180000 }, async (t) => {
  const url = await serveBuild(t);
  const browser = await launchChromium(t);
  const page = await browser.newPage();
  await page.goto(url);
  const inspect = `from numba import cuda
import json
print(json.dumps([cuda.is_available(), [(gpu.id, gpu.uuid) for gpu in cuda.gpus]]))
`;
  async function inventory(visible) {
    const result = await runInSimulator(page, inspect, "multi-cuda", visible);
    assert.equal(result.error, undefined, result.error);
    return JSON.parse(result.stdout);
  }

  const [available, devices] = await inventory(undefined);
  assert.equal(available, true);
  assert.deepEqual(devices.map(([ordinal]) => ordinal), [0, 1]);
  assert.notEqual(devices[0][1], devices[1][1]);
  assert.deepEqual(await inventory([1]), [true, [[0, devices[1][1]]]]);
  assert.deepEqual(await inventory([]), [false, []]);
  const invalid = await runInSimulator(page, inspect, "multi-cuda", [1, 1]);
  assert.match(invalid.error, /distinct simulated device indices/);
  assert.deepEqual(await inventory([1, 0]), [true, [[0, devices[1][1]], [1, devices[0][1]]]]);

  const allocations = await runInSimulator(page, `import gc
import numpy as np
from numba import cuda
MiB = 1024 * 1024
with cuda.gpus[0]:
    ctx = cuda.current_context()
    assert ctx.get_memory_info() == (64 * MiB, 64 * MiB)
    a = cuda.device_array(50 * MiB, dtype=np.uint8)
    b = cuda.device_array(257, dtype=np.uint8)
    assert ctx.get_memory_info() == (14 * MiB - 512, 64 * MiB)
with cuda.gpus[1]:
    other = cuda.current_context()
    assert other.get_memory_info() == (64 * MiB, 64 * MiB)
    c = cuda.device_array(50 * MiB, dtype=np.uint8)
    assert other.get_memory_info() == (14 * MiB, 64 * MiB)
with cuda.gpus[0]:
    del a, b
    gc.collect()
    ctx.memory_manager.deallocations.clear()
    assert ctx.get_memory_info() == (64 * MiB, 64 * MiB)
    whole = cuda.device_array(64 * MiB, dtype=np.uint8)
    assert ctx.get_memory_info() == (0, 64 * MiB)
    try:
        cuda.device_array(1, dtype=np.uint8)
    except cuda.cudadrv.driver.CudaAPIError as error:
        assert error.code == cuda.cudadrv.enums.CUDA_ERROR_OUT_OF_MEMORY
    else:
        raise AssertionError("Allocation exceeded the selected device's budget")
print("PASS")
`, "multi-cuda", [1, 0]);
  assert.equal(allocations.error, undefined, allocations.error);
  assert.equal(allocations.stdout, "PASS\n");
  assert.deepEqual(await inventory(), [true, devices]);
});

test("a cluster worker keeps assigned UUIDs across changes in visible ordinals", async t => {
  const url = await serveBuild(t);
  const page = await (await launchChromium(t)).newPage();
  await page.goto(url);
  const ids = ["GPU-d07db649-52bc-49bb-9231-000000000108", "GPU-d07db649-52bc-49bb-9231-000000000205"];
  const source = "from numba import cuda\nprint(','.join(gpu.uuid for gpu in cuda.gpus))";
  const run = (visible, inventory) => runInSimulator(page, source, "multi-cuda", visible, inventory);
  for (const invalid of [[ids[0], ids[0]], ["GPU-invalid"], [ids[0]]]) {
    assert.match((await run([1], invalid)).error, /distinct GPU UUIDs/);
  }
  for (const visible of [[1, 0], [0], [], [1]]) {
    const result = await run(visible, ids);
    assert.equal(result.error, undefined);
    assert.equal(result.stdout.trim(), visible.map(slot => ids[slot]).join(","));
  }
  assert.match((await run([0], ids.toReversed())).error, /fresh worker/);
});

test("each run starts without the peer access an earlier run enabled", { timeout: 180000 }, async t => {
  const url = await serveBuild(t);
  const page = await (await launchChromium(t)).newPage();
  await page.goto(url);
  const source = (n) => `import numpy as np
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
    const result = await runInSimulator(page, source(n), "multi-cuda");
    assert.equal(result.error, undefined, result.error);
    assert.equal(result.stdout, "PASS\n");
  }
});

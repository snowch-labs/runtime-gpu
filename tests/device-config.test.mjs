// The lab-specific wording and module names of the GPU device
// (src/device-config.mjs): validation, the course-neutral defaults, and
// the Python course's preset reproducing that course's strings in the browser.
import assert from "node:assert/strict";
import { test } from "node:test";
import { defaultDeviceConfig, deviceConfig } from "../src/device-config.mjs";
import { cudaPythonLab } from "../presets/the Python course.mjs";
import { launchChromium, serveBuild } from "./browser-support.mjs";

test("device configuration: defaults, validation and the Python course preset", () => {
  assert.deepEqual(deviceConfig(), { unavailableDeviceFunctionAdvice: "", moduleAliases: {} });
  assert.deepEqual(deviceConfig({}), defaultDeviceConfig);
  const config = deviceConfig({ moduleAliases: { lab_cuda: "numba", "lab_cuda.types": "numba.types" } });
  assert.equal(config.unavailableDeviceFunctionAdvice, "");
  assert.ok(Object.isFrozen(config) && Object.isFrozen(config.moduleAliases));
  for (const bad of [null, [], "x", { advice: "x" }, { unavailableDeviceFunctionAdvice: 1 },
    { unavailableDeviceFunctionAdvice: "two\nlines" }, { unavailableDeviceFunctionAdvice: "x".repeat(201) },
    { moduleAliases: [] }, { moduleAliases: { lab: "numpy" } }, { moduleAliases: { "1lab": "numba" } },
    { moduleAliases: { numba: "numba" } }, { moduleAliases: { "numba.cuda": "numba" } }]) {
    assert.throws(() => deviceConfig(bad), undefined, JSON.stringify(bad));
  }
  assert.deepEqual(cudaPythonLab.deviceConfig, {
    unavailableDeviceFunctionAdvice: "Run it in the GPU notebook.",
    moduleAliases: { numba_cuda_mlir: "numba", "numba_cuda_mlir.types": "numba.types" },
  });
  assert.deepEqual(deviceConfig(cudaPythonLab.deviceConfig), cudaPythonLab.deviceConfig);
});

// j0f is a libdevice function that recipes/libm does not provide.
const aliasProgram = `import numba
try:
    import numba_cuda_mlir
    import numba_cuda_mlir.types
    from numba_cuda_mlir import cuda
    print("aliased", numba_cuda_mlir is numba, numba_cuda_mlir.types is numba.types, cuda is numba.cuda)
except ModuleNotFoundError as error:
    print("not found", error.name)
`;
const missingFunctionProgram = `import numpy as np
from numba import cuda
from numba.cuda import libdevice

@cuda.jit
def bessel(x):
    x[0] = libdevice.j0f(x[0])

x = cuda.to_device(np.ones(1, np.float32))
bessel[1, 1](x)
`;

function run(page, worker, source, config) {
  return page.evaluate(({ worker, source, config }) => {
    window.workers ??= {};
    const w = window.workers[worker] ??= new Worker(new URL("./run-worker.mjs", location.href), { type: "module" });
    window.runIds ??= 0;
    const runId = ++window.runIds;
    return new Promise((resolve) => {
      w.onmessage = ({ data }) => {
        if (data.runId === runId && ("stdout" in data || "error" in data)) resolve(data);
      };
      w.onerror = (event) => resolve({ workerError: event.message ?? "the worker did not load" });
      w.postMessage({ type: "run", source, filename: "/program.py", runId, traceOriginUs: 0, mode: "cuda",
        ...(config === undefined ? {} : { deviceConfig: config }) });
    });
  }, { worker, source, config });
}

test("course wording is configuration: neutral by default, the preset reproduces the Python course", { timeout: 600_000 }, async (t) => {
  const url = await serveBuild(t);
  const browser = await launchChromium(t);
  const page = await browser.newPage();
  await page.goto(url);
  // The compile error reaches the program as a Python exception; its last
  // line is the message.
  const lastLine = (result) => result.error?.trimEnd().split("\n").at(-1);

  await t.test("default configuration", async () => {
    const aliases = await run(page, "neutral", aliasProgram);
    assert.equal(aliases.error, undefined, aliases.error);
    assert.equal(aliases.stdout, "not found numba_cuda_mlir\n");
    const result = await run(page, "neutral", missingFunctionProgram);
    assert.equal(result.programError, true, JSON.stringify(result));
    assert.equal(lastLine(result), "JsException: Error: The device function j0f is not available in the browser.");
  });

  await t.test("the Python course preset", async () => {
    const aliases = await run(page, "course", aliasProgram, cudaPythonLab.deviceConfig);
    assert.equal(aliases.error, undefined, aliases.error);
    assert.equal(aliases.stdout, "aliased True True True\n");
    const result = await run(page, "course", missingFunctionProgram, cudaPythonLab.deviceConfig);
    assert.equal(result.programError, true, JSON.stringify(result));
    assert.equal(lastLine(result), "JsException: Error: The device function j0f is not available in the browser. Run it in the GPU notebook.");
  });

  await t.test("a worker keeps the configuration it loaded", async () => {
    const result = await run(page, "course", aliasProgram);
    assert.equal(result.error, "Start a fresh worker to change the device configuration.");
    const invalid = await run(page, "invalid", aliasProgram, { moduleAliases: { lab: "numpy" } });
    assert.match(invalid.error, /moduleAliases: cannot alias lab to numpy/);
  });
});

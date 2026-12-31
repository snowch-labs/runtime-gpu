// SPDX-License-Identifier: MIT
// The wording and module names that a page may choose (runtime/js/device-config.mjs).
// tests/browser/programs.mjs tries them in the browser.
import assert from "node:assert/strict";
import { test } from "node:test";
import { defaultDeviceConfig, deviceConfig } from "../runtime/js/device-config.mjs";

test("device configuration: defaults and validation", () => {
  assert.deepEqual(deviceConfig(), { unavailableDeviceFunctionAdvice: "", moduleAliases: {}, docs: {} });
  assert.deepEqual(deviceConfig({}), defaultDeviceConfig);
  const config = deviceConfig({ moduleAliases: { my_cuda: "numba", "my_cuda.types": "numba.types" } });
  assert.equal(config.unavailableDeviceFunctionAdvice, "");
  assert.ok(Object.isFrozen(config) && Object.isFrozen(config.moduleAliases));
  for (const bad of [null, [], "x", { advice: "x" }, { unavailableDeviceFunctionAdvice: 1 },
    { unavailableDeviceFunctionAdvice: "two\nlines" }, { unavailableDeviceFunctionAdvice: "x".repeat(201) },
    { moduleAliases: [] }, { moduleAliases: { mine: "numpy" } }, { moduleAliases: { "1lab": "numba" } },
    { moduleAliases: { numba: "numba" } }, { moduleAliases: { "numba.cuda": "numba" } },
    { moduleAliases: { gpu_model: "numba" } }, { moduleAliases: { gpu_model: "gpu_model" } },
    { docs: [] }, { docs: "x" }, { docs: { "numba.cuda.jit": 1 } }, { docs: { "numba.cuda.jit": " " } },
    { docs: { "numba.cuda.jit": "x".repeat(4001) } }, { docs: { "numba..jit": "x" } }, { docs: { "cuda.jit()": "x" } },
    { docs: Object.fromEntries(Array.from({ length: 501 }, (_, i) => [`m.f${i}`, "x"])) },
    { docs: { ["m." + "f".repeat(199)]: "x" } }]) {
    assert.throws(() => deviceConfig(bad), undefined, JSON.stringify(bad));
  }
  const course = { unavailableDeviceFunctionAdvice: "Run it on a real GPU.",
    moduleAliases: { numba_cuda_mlir: "numba", "numba_cuda_mlir.types": "numba.types" },
    docs: { "numba.cuda.jit": "Makes the function below it a kernel.\n\nA kernel returns nothing.",
      "numba.cuda.cudadrv.driver.Event.record": "Records the event." } };
  assert.deepEqual(deviceConfig(course), course);
  assert.ok(Object.isFrozen(deviceConfig(course).docs));
  // The limits themselves are allowed: 500 names, 4,000 characters of text, 200 of a name.
  const most = Object.fromEntries(Array.from({ length: 500 }, (_, i) => [`m.f${i}`, "x"]));
  assert.equal(Object.keys(deviceConfig({ docs: most }).docs).length, 500);
  const longest = { ["m." + "f".repeat(198)]: "x".repeat(4000) };
  assert.deepEqual(deviceConfig({ docs: longest }).docs, longest);
  // The settings of the modelled timeline may have a course's own name.
  assert.deepEqual(deviceConfig({ moduleAliases: { course: "gpu_model" } }).moduleAliases, { course: "gpu_model" });
});

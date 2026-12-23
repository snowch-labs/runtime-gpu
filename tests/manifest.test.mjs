// manifest.json must be exactly what scripts/manifest.mjs generates from the
// component, and its pins must agree with the recipes.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { generate } from "../scripts/manifest.mjs";

test("manifest.json is current and consistent with the recipes", async () => {
  const { text, problems } = await generate();
  assert.deepEqual(problems, []);
  const written = await readFile(new URL("../manifest.json", import.meta.url), "utf8");
  assert.ok(text === written, "manifest.json is not current: run node scripts/manifest.mjs and review the diff");
});

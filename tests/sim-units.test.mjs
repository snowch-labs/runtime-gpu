// SPDX-License-Identifier: MIT
// Unit checks of GPGPU-Sim patches 0001-0003, 0007, 0011-b, 0012 and 0013
// that call the simulator directly (tests/sim-units/units.cc): the code the
// driver does not reach, see docs/clean-room/patches-spec.md section 0.3.
//
//   node --test tests/sim-units.test.mjs
//
// They need the work folder of runtime/build.sh gpgpu-sim: the static
// libraries, the patched tree and the emsdk. GPGPUSIM_WORKDIR and EMSDK_DIR may
// name others. Without a build the tests are skipped, but not on a server (CI).
// Patch 0004 has no test here: it changes flags for the power model, and the
// power model is not in the source archive that this project builds from.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { appendFileSync, copyFileSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const work = resolve(process.env.GPGPUSIM_WORKDIR ?? join(root, "build/gpgpu-sim"));
const skip = !process.env.CI && !existsSync(join(work, "out")) && "run runtime/build.sh gpgpu-sim first";
const here = fileURLToPath(new URL("./sim-units/", import.meta.url));
const emsdk = process.env.EMSDK_DIR ?? join(root, "build/emsdk-3.1.58");
let scratch, units;

before(() => {
  if (skip) return;
  scratch = mkdtempSync(join(tmpdir(), "sim-units-"));
  if (process.env.GPGPUSIM_UNITS) return;   // the program built for Linux, by tests/linux/run.sh
  const built = spawnSync("bash", [join(here, "build.sh"), work, join(scratch, "bin")],
    { encoding: "utf8", env: { ...process.env, EMSDK_DIR: emsdk } });
  assert.equal(built.status, 0, built.stderr);
  units = join(scratch, "bin", "units.js");
});
after(() => { if (scratch) rmSync(scratch, { recursive: true, force: true }); });

// A module the simulator must not read: fed on stdin to the string loader.
const intruder = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry intruder()\n{\n ret;\n}\n";

function run(check, { config = [], stdin = "" } = {}) {
  const dir = mkdtempSync(join(scratch, `${check}-`));
  copyFileSync(join(work, "out", "gpgpusim.config"), join(dir, "gpgpusim.config"));
  for (const line of config) appendFileSync(join(dir, "gpgpusim.config"), `${line}\n`);
  const r = spawnSync(...(process.env.GPGPUSIM_UNITS ? [process.env.GPGPUSIM_UNITS, [check]] : [process.execPath, [units, check]]), { cwd: dir, input: stdin, encoding: "utf8", timeout: 120_000 });
  const report = (r.stdout ?? "").split("\n").filter((l) => /^(PASS|FAIL)/.test(l)).join("\n");
  assert.equal(r.signal, null, `${check} did not finish (hung?)`);
  assert.equal(r.status, 0, `${check}: ${report || (r.stderr ?? "").slice(-2000)}`);
  assert.match(r.stdout, new RegExp(`^PASS ${check}$`, "m"));
  return dir;
}

test("0001 synchronize runs queued stream work inline", { skip }, () => run("sync-stream"));
test("0002 string loader parses once, from a file, without stdin", { skip }, () => {
  const dir = run("load-string", { stdin: intruder });
  assert.ok(!existsSync(join(dir, "_7.ptx")));
});
test("0002 string loader keeps the file with -save_embedded_ptx", { skip }, () => {
  const dir = run("load-string-keep", { config: ["-save_embedded_ptx 1"], stdin: intruder });
  assert.ok(existsSync(join(dir, "_7.ptx")));
});
test("0003 push on stream 0 completes inline", { skip }, () => run("push-stream0"));
test("0007 simt_stack::run_pending_path", { skip }, () => run("simt-stack"));
test("0011 CmpOp compares only the .b16/.b32 bits", { skip }, () => run("cmpop"));
test("0012 arg_buffer_t copies are deep", { skip }, () => run("arg-buffer"));
test("0013 gpgpu_t::set_heap_base", { skip }, () => run("heap-base"));

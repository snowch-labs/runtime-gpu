// Unit checks of GPGPU-Sim patches 0001-0004, 0007, 0011-b, 0012 and 0013
// that call the simulator directly (tests/sim-units/units.cc) or configure
// its CMake files (tests/sim-units/accelwattch-flags.sh): the code the
// driver does not reach, see docs/clean-room/patches-spec.md section 0.3.
//
//   GPGPUSIM_WORKDIR=WORKDIR/gpgpu-sim node --test tests/sim-units.test.mjs
//
// GPGPUSIM_WORKDIR is where recipes/gpgpu-sim/build.sh built (it needs the
// static libraries, the patched tree and the emsdk, not only the outputs);
// EMSDK_DIR may name the emsdk. Without GPGPUSIM_WORKDIR the tests are
// skipped.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { appendFileSync, copyFileSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";

const work = process.env.GPGPUSIM_WORKDIR && resolve(process.env.GPGPUSIM_WORKDIR);
const skip = !work ? "set GPGPUSIM_WORKDIR to a recipes/gpgpu-sim/build.sh work directory" : false;
const here = fileURLToPath(new URL("./sim-units/", import.meta.url));
const emsdk = process.env.EMSDK_DIR ?? (work && join(work, "emsdk-3.1.58"));
let scratch, units;

before(() => {
  if (skip) return;
  scratch = mkdtempSync(join(tmpdir(), "sim-units-"));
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
  const r = spawnSync(process.execPath, [units, check], { cwd: dir, input: stdin, encoding: "utf8", timeout: 120_000 });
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

function sseCount(mode) {
  const script = join(here, "accelwattch-flags.sh");
  const cmd = mode === "emscripten"
    ? `source "${emsdk}/emsdk_env.sh" >/dev/null 2>&1 && bash "${script}" "${join(work, "gpgpu-sim")}" emscripten`
    : `bash "${script}" "${join(work, "gpgpu-sim")}" native`;
  const r = spawnSync("bash", ["-c", cmd], { encoding: "utf8" });
  assert.equal(r.status, 0, r.stderr);
  const [, commands, sse] = r.stdout.match(/commands: (\d+), with SSE options: (\d+)/).map(Number);
  assert.ok(commands > 0);
  return sse;
}
test("0004 no SSE options for AccelWattch under emcmake", { skip }, () => {
  assert.equal(sseCount("emscripten"), 0);
});
test("0004 native AccelWattch still gets SSE options", {
  skip: skip || (spawnSync("c++", ["--version"]).status !== 0 && "no host C++ compiler"),
}, () => {
  assert.ok(sseCount("native") > 0);
});

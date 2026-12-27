// SPDX-License-Identifier: MIT
// node --test tests/session.test.mjs: how a program runs while its kernels get their PTX. Needs no build.
import test from 'node:test';
import assert from 'node:assert/strict';
import {MAX_NEW_KERNELS, session} from '../runtime/js/session.mjs';
import {plainNames, readyEntry, readyPtx, steadyOrder} from '../runtime/js/ready-ptx.mjs';

// A program that launches these kernels, one after the other. It prints a line for each.
const program = (s, kernels, log = []) => () => {
  const out = [];
  for (const ir of kernels) { log.push(ir); out.push(s.ptxFor(ir)); }
  return out;
};
const compiler = (calls = []) => ({calls, getCompiler: async () => async ir => {
  calls.push(ir);
  if (ir.startsWith('bad')) throw Error('LLVM refuses ' + ir);
  return 'ptx of ' + ir;
}});

test('a program starts again for each new kernel, and the last start counts', async () => {
  const {calls, getCompiler} = compiler(), s = session({getCompiler}), log = [];
  const first = await s.run(program(s, ['a', 'b', 'a'], log));
  assert.deepEqual(first.result, ['ptx of a', 'ptx of b', 'ptx of a']);
  assert.deepEqual([first.kernels.starts, first.kernels.compiled, first.kernels.ready], [3, 3, 0]);
  assert.deepEqual([calls, log], [['a', 'b'], ['a', 'a', 'b', 'a', 'b', 'a']]);
  assert.deepEqual(first.entries, {a: 'ptx of a', b: 'ptx of b'});
  // The next program finds them.
  const next = await s.run(program(s, ['b']));
  assert.deepEqual([next.kernels.starts, calls.length], [1, 2]);
});

test('ready-made PTX needs no compiler, and belongs to its own kernel', async () => {
  const s = session({getCompiler: async () => assert.fail('no compiler is needed')});
  s.add({a: 'made before'});
  const {result, kernels} = await s.run(program(s, ['a']));
  assert.deepEqual([result, kernels.ready, kernels.compiled, kernels.starts], [['made before'], 1, 0, 1]);
  for (const bad of [null, [], 'text', {a: 1}]) assert.throws(() => s.add(bad), /ready must be/);
  s.add(undefined);
  assert.equal(session({}).ptxFor.length, 1);
});

test('a program that catches the error starts again all the same', async () => {
  const {getCompiler} = compiler(), s = session({getCompiler});
  const {result} = await s.run(() => { try { return s.ptxFor('a'); } catch { return 'caught'; } });
  assert.equal(result, 'ptx of a');
});

test('a kernel that the compiler refuses fails in the program, and is not compiled again', async () => {
  const {calls, getCompiler} = compiler(), s = session({getCompiler});
  await assert.rejects(s.run(program(s, ['bad'])), /LLVM refuses bad/);
  await assert.rejects(s.run(program(s, ['bad'])), /LLVM refuses bad/);
  assert.deepEqual(calls, ['bad']);
  assert.deepEqual((await s.run(program(s, ['good']))).result, ['ptx of good']);
});

test('a compiler that is gone is not the kernel\'s fault: the next run tries again', async () => {
  let works = false;
  const s = session({getCompiler: async () => async ir => { if (!works) throw Object.assign(Error('gone'), {compiler: true}); return 'ptx of ' + ir; }});
  await assert.rejects(s.run(program(s, ['a'])), {compiler: true});
  works = true;
  assert.deepEqual((await s.run(program(s, ['a']))).result, ['ptx of a']);
  const none = session({getCompiler: async () => { throw Object.assign(Error('no file'), {compiler: true, network: true}); }});
  await assert.rejects(none.run(program(none, ['a'])), {network: true});
});

test('a compiler in the same worker answers at once', async () => {
  const s = session({getCompiler: async () => { s.useDirect(ir => 'direct ' + ir); return () => assert.fail('not asked'); }});
  const {result, kernels} = await s.run(program(s, ['a', 'b']));
  assert.deepEqual([result, kernels.starts], [['direct a', 'direct b'], 2]);
});

test('a broken simulator ends the run, and endless new kernels end too', async () => {
  const {getCompiler} = compiler(), s = session({getCompiler});
  await assert.rejects(s.run(() => { try { s.ptxFor('a'); } catch { /* the program goes on */ } throw Object.assign(Error('gone'), {fatal: true}); }), {fatal: true});
  let n = 0;
  await assert.rejects(s.run(() => s.ptxFor('kernel ' + n++)), new RegExp(`more than ${MAX_NEW_KERNELS} different kernels`));
});

test('the numbers that Numba puts into names do not change the key', () => {
  const ir = n => `define void @_ZN8__main__1fB2v${n}B8c_abc() { @_cudapy_smem_${n} }`, ptx = n => `.entry _ZN8__main__1fB2v${n}B8c_abc { _cudapy_smem_${n} }`;
  assert.equal(plainNames(ir(1)).key, plainNames(ir(27)).key);
  const entries = Object.fromEntries([readyEntry(ir(1), ptx(1))]);
  assert.equal(readyPtx(entries, ir(27)), ptx(27));
  assert.equal(readyPtx(entries, ir(1).replace('void', 'i32')), undefined);
  assert.equal(readyPtx({}, 'constructor'), undefined, 'a name that every object has');
  assert.throws(() => readyEntry('nothing', ptx(3)), /not in the IR/);
});

test('the order in which Numba writes global variables does not change the key', () => {
  // As two fresh runtimes wrote the environments of min and max for one kernel: in either order,
  // with other numbers in the names.
  const env = (name, n) => `@"_ZN08NumbaEnv5numba7cpython8builtins6ol_${name}B2v${n}B8c_abcE" = common global i8* null`;
  const ir = (first, second) => ['define void @_ZN8__main__1fB2v1B8c_abc() {', '}', first, second, 'declare i32 @g()'].join('\n');
  const one = ir(env('min', 3), env('max', 4)), other = ir(env('max', 7), env('min', 6));
  assert.equal(plainNames(one).key, plainNames(other).key);
  const ptx = n => `.entry _ZN8__main__1fB2v1B8c_abc { ol_minB2v${n}B8c_abc ol_maxB2v${n + 1}B8c_abc }`;
  const entries = Object.fromEntries([readyEntry(one, ptx(3))]);
  assert.equal(readyPtx(entries, other), ptx(6), 'each name comes back as this runtime numbers it');
  assert.equal(steadyOrder(one).split('\n').slice(2, 4).join(), [env('max', 4), env('min', 3)].join(), 'only the run of globals is sorted');
  assert.equal(plainNames(ir(env('min', 3), env('min', 3).replace('min', 'mid'))).key === plainNames(one).key, false);
  // As in a kernel that calls cuda.shfl_down_sync and max: the globals with blank lines among them.
  const spaced = (first, second) => ['}', '', first, '', '', second, '!nvvmir.version = !{ !0 }'].join('\n');
  assert.equal(plainNames(spaced(env('min', 3), env('max', 4))).key, plainNames(['}', '', env('max', 9), env('min', 8), '', '', '!nvvmir.version = !{ !0 }'].join('\n')).key);
  assert.equal(steadyOrder('a\n\nb'), 'a\n\nb', 'blank lines without a global stay');
  const t0 = Date.now(), long = `a${'\n'.repeat(50000)}b`;
  assert.equal(steadyOrder(long), long);
  assert.ok(Date.now() - t0 < 1000, 'a long run of blank lines takes no long time');
});

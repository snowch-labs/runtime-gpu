// SPDX-License-Identifier: MIT
// node --test tests/session.test.mjs: how a program runs while its kernels get their PTX. Needs no build.
import test from 'node:test';
import assert from 'node:assert/strict';
import {MAX_NEW_KERNELS, session} from '../runtime/js/session.mjs';
import {plainNames, readyEntry, readyPtx} from '../runtime/js/ready-ptx.mjs';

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

// SPDX-License-Identifier: MIT
// What the programs of tests/linux/programs must print. browser.mjs runs them in Linux, in a browser.
import {readFileSync, readdirSync} from 'node:fs';
const folder = new URL('./programs/', import.meta.url);
export const files = Object.fromEntries(['', 'wrong/'].flatMap(sub => readdirSync(new URL(sub || '.', folder)).filter(n => /\.(cu|c|h)$/.test(n))
  .map(n => [n, readFileSync(new URL(sub + n, folder), 'utf8')])));

const past = (kernel, argument, count, type, index) => new RegExp(`^The kernel ${kernel} wrote past the end of the array that is argument ${argument}\\. ` +
  `The array has ${count[0]} values of type ${type}, so the last index is ${count[1]}\\. The kernel wrote at index ${index}\\. A real GPU usually gives no message here: ` +
  'the write can damage other data\\. Check the index before you write, for example with: if \\(i < n\\)\\n$');
const twelve = ['12,000', '11,999'], many = ['1,500', '1,499'];
const bytes = /^The kernel \w+ wrote past the end of the array( that is argument 1)?\. The array has 12,000 bytes\. A real GPU/;
const types = [past('bytes', 1, twelve, 'unsigned char', '12,002'), past('longs', 4, many, 'long long', '1,501'),
  past('doubles', 4, many, 'double', '1,500'), bytes, past('many', 2, ['3,000', '2,999'], 'unsigned int', '3,003'), bytes];
const failed = 'the kernel failed\n';

// build: what gpucc gets. run: what runs after that. out and err: a text is all of it, a pattern must match.
export const tests = [
  {build: 'add.cu -o add', run: './add', out: 'c[0] = 0, c[999] = 2997\n'},
  {build: 'four.cu -o four', run: './four', out: 'each: h[0] = 0, h[127] = 1270\nwithout atomicAdd: 1 of 256\nwith atomicAdd: 256 of 256\n' +
    'block sums: 2016 6112 ... 30688 (want 2016 6112 ... 30688)\n'},
  {build: '-Wall rows.cu plain.c -o rows', run: './rows', out: 'choose: 200 rows, total 600000100300, plain C agrees\n' +
    [[24875, 0, 995], [25025, 3, 998], [24925, 1, 996], [25075, 4, 999], [24975, 2, 997]].map(([sum, a, b], g) => `group ${g}: 200 rows, sum ${sum}, rows ${a} to ${b}\n`).join('') +
    'join: 18 pairs, 18 right\nnothing went wrong\n'},
  {build: 'words.cu -o words', run: './words', out: 'where: 48 of 48 right\nends int -5 26\nends unsigned 7 4.29497e+09\nends long long -5 26\n' +
    'ends unsigned long long 7 1.84467e+19\nsum int 5050\nsum unsigned 5050\nsum unsigned long long 5.00001e+09\nsum float 5050.5\nsum double 5050.25\n' +
    'exchange int 20\nexchange unsigned 20\nexchange unsigned long long 20\nexchange float 10.5\nproduct int 3.6288e+06\nproduct unsigned 3.6288e+06\n' +
    'product unsigned long long 1.30767e+12\nnothing went wrong\n'},
  // Clang's own message, and nothing about sm_70 or a CUDA version.
  {build: 'e1-compile.cu -o w', status: 1, err: /^e1-compile\.cu:6:48: error: expected ';' at end of declaration\n[^]*\n1 error generated\.\n$/},
  {build: 'e5-wrong-word.cu -o w', status: 1, err: /^e5-wrong-word\.cu:6:47: error: no member named 'w' in 'uint3'\n[^]*\n1 error generated\.\n$/},
  {build: 'e2-past-end.cu -o w', run: './w', status: 1, out: 'error: the kernel failed\n', err: past('add', 3, ['1,000', '999'], 'float', '1,000')},
  // The program's array is never filled, so it may print any numbers.
  {build: 'e3-copy-too-much.cu -o w', run: './w', out: /^c\[0\] = .*\n$/, err: 'cudaMemcpy: 4,004 bytes at this address are not inside one array from cudaMalloc.\n'},
  // Stopped from outside, as Stop in a course does. The next program runs.
  {build: 'e4-never-ends.cu -o w', run: 'timeout -s INT 8 ./w; echo "stopped $?"; ./add', out: 'stopped 124\nc[0] = 0, c[999] = 2997\n', err: ''},
  {build: 'past-end-types.cu -o w', run: 'for i in 0 1 2 3 4 5; do ./w $i; done', out: failed.repeat(6),
    err: {test: text => text.split(/(?<=\n)/).length === 6 && text.split(/(?<=\n)/).every((line, i) => types[i].test(line))}},
  {build: 'host-words.cu -o w', run: './w', out: '1 1 1 1\n', err: new RegExp([
    'good: 0, nothing went wrong', 'The launch of set asks for 2,000 x 1 x 1 threads in a block\\. A block can have 1 to 1,024 threads\\.', 'threads: 9, .*',
    'The launch of set asks for no block\\..*', 'blocks: 9, .*', 'cudaMemcpy: 16 bytes at this address are not inside one array from cudaMalloc\\.', 'wrong direction: 1, invalid value',
    'cudaMemcpy: a pointer to GPU memory is where this direction needs a pointer to CPU memory\\..*', 'two GPU pointers: 21, .*', 'cudaMemset: 16 bytes .*', 'memset: 1, invalid value',
    'cudaFree: this pointer is not the start of GPU memory from cudaMalloc\\.', 'free: 17, .*', 'cudaMalloc: the simulated GPU has no room for 1,099,511,627,776 bytes\\.', 'malloc: 2, .*',
    'nothing: 0, nothing went wrong', 'The kernel big needs more shared memory than a block has\\.', 'shared: 701, .*', 'cudaFree: .*', 'free twice: 17, .*'].map(line => line + '\\n').join('') .replace(/^/, '^') + '$')},
  {build: '-S add.cu', run: 'grep -c "entry _Z3addPKfS0_Pfi" add.ptx', out: '1\n'},
  {build: 'plain.c', status: 2, err: /^gpucc: give it a \.cu file/},
];
export function wrong(test, {status, out, err}) {
  const fits = (want, got) => want === undefined || (typeof want === 'string' ? want === got : want.test(got));
  if (status !== (test.status ?? 0)) return `status ${status}`;
  if (!fits(test.out ?? '', out)) return 'standard output';
  if (!fits(test.err ?? '', err)) return 'standard error';
}

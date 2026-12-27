// SPDX-License-Identifier: MIT
// PTX made when a lesson is published, so that its own program runs before the
// compiler has been loaded. The key is the kernel's LLVM IR. Numba numbers each
// function that it compiles in a session (v1, v2, ...) and each shared or local
// array (_cudapy_smem_1, ...), and writes the number into the names; plainNames
// takes these parts out of the key.
const VERSION = /B\d+v\d+(?=B\d+c)|_cudapy_\w+?mem_\d+/g;

// Numba writes some global variables of a module, such as the environments of the built-in min and
// max, in an order that changes from one fresh runtime to the next, with blank lines among them. In
// each run of lines that define global variables, blank lines included, the key keeps only the
// globals, in one order: sorted by their text without the numbers above, so that the order does
// not depend on those numbers either.
const GLOBAL = /^@\S+ = .*\bglobal\b/, BLANK = /^\s*$/;
export function steadyOrder(ir) {
  const lines = ir.split("\n"), out = [];
  for (let i = 0; i < lines.length;) {
    let end = i;
    while (end < lines.length && (GLOBAL.test(lines[end]) || BLANK.test(lines[end]))) end++;
    const run = lines.slice(i, end).filter(line => GLOBAL.test(line));
    // Lines with no global among them stay as they are, all at once, so a long run costs no more.
    if (!run.length) { out.push(...lines.slice(i, Math.max(end, i + 1))); i = Math.max(end, i + 1); continue; }
    i = end;
    const plain = line => line.replace(VERSION, "");
    out.push(...run.map((line, n) => [plain(line), n, line]).sort((a, b) => a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] - b[1]).map(entry => entry[2]));
  }
  return out.join("\n");
}

export function plainNames(ir) {
  const tags = [];
  const key = steadyOrder(ir).replace(VERSION, tag => {
    let index = tags.indexOf(tag);
    if (index < 0) index = tags.push(tag) - 1;
    return `_ready_name_${index}_`;
  });
  return { key, tags };
}

// The entry to publish for one kernel: [key, PTX].
export function readyEntry(ir, ptx) {
  const { key, tags } = plainNames(ir);
  return [key, ptx.replace(VERSION, tag => {
    const index = tags.indexOf(tag);
    if (index < 0) throw new Error("A name in the PTX is not in the IR: " + tag);
    return `_ready_name_${index}_`;
  })];
}

// The PTX for this kernel with this session's names, or undefined.
export function readyPtx(entries, ir) {
  const { key, tags } = plainNames(ir), ptx = Object.hasOwn(entries, key) ? entries[key] : undefined;
  return ptx?.replace(/_ready_name_(\d+)_/g, (_, index) => tags[index]);
}

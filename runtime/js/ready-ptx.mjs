// SPDX-License-Identifier: MIT
// PTX made when a lesson is published, so that its own program runs before the
// compiler has been loaded. The key is the kernel's LLVM IR. Numba numbers each
// function that it compiles in a session (v1, v2, ...) and each shared or local
// array (_cudapy_smem_1, ...), and writes the number into the names; plainNames
// takes these parts out of the key.
const VERSION = /B\d+v\d+(?=B\d+c)|_cudapy_\w+?mem_\d+/g;

export function plainNames(ir) {
  const tags = [];
  const key = ir.replace(VERSION, tag => {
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

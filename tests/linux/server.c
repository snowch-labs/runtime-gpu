// SPDX-License-Identifier: MIT
// Runs the functions of libsimulated-gpu.so for tests/linux/module.cjs: one line for each call.
//   server ARENA ARENA_BYTES TO_SERVER FROM_SERVER
// The arena, a file, stands for the memory of a WebAssembly module: the test and this program both
// map it, here at a fixed address below 4 GB. This program is linked without PIE and takes all its
// memory from the program break, so the library's handles are below 4 GB as well.
#include <dlfcn.h>
#include <fcntl.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define ARENA ((char *)0xA0000000)   // far above the program break, which starts at a random place in the first GB
typedef unsigned long word;
typedef word (*call)(word, word, word, word, word, word, word, word, word, word, word, word);
static FILE *in, *out;
static char line[4096];

static void next(void) { if (!fgets(line, sizeof line, in)) exit(0); }

// A function of the test, called by the library: ask the test, and wait for its answer.
static word ask(int which, word a, word b, word c) {
  fflush(stdout);
  fprintf(out, "B %d %lu %lu %lu\n", which, a, b, c); fflush(out);
  next();
  return strtoul(line + 2, 0, 10);
}
static word back0(word a, word b, word c) { return ask(0, a, b, c); }
static word back1(word a, word b, word c) { return ask(1, a, b, c); }
static word back2(word a, word b, word c) { return ask(2, a, b, c); }
static word back3(word a, word b, word c) { return ask(3, a, b, c); }

int main(int argc, char **argv) {
  if (argc != 5) return 2;
  mallopt(M_MMAP_MAX, 0); mallopt(M_ARENA_MAX, 1);
  int file = open(argv[1], O_RDWR);
  if (file < 0 || mmap(ARENA, strtoul(argv[2], 0, 10), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED_NOREPLACE, file, 0) != ARENA) return 3;
  if (!(in = fopen(argv[3], "r")) || !(out = fopen(argv[4], "w"))) return 4;
  setvbuf(stderr, 0, _IONBF, 0);
  for (;;) {
    next();
    char *name = strtok(line + 2, " \n"), *part;
    word a[12] = {0};
    for (int n = 0; n < 12 && (part = strtok(0, " \n")); n++) a[n] = strtoul(part, 0, 10);
    word r = 0;
    if (line[0] == 'C') {
      call f = (call)dlsym(RTLD_DEFAULT, name);
      if (!f) return 5;
      r = f(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11]);
    } else if (line[0] == 'F') {   // the address of the function that stands for the test's function
      word (*backs[])(word, word, word) = {back0, back1, back2, back3};
      r = (word)backs[a[0]];
    } else if (line[0] == 'M') {   // bytes from this program's own memory, in hexadecimal
      fprintf(out, "M ");
      for (word i = 0; i < a[1]; i++) fprintf(out, "%02x", ((unsigned char *)a[0])[i]);
      fprintf(out, "\n"); fflush(out);
      continue;
    } else if (line[0] == 'L') r = strlen((char *)a[0]);
    fflush(stdout);
    fprintf(out, "R %lu\n", r); fflush(out);
  }
}

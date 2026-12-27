// SPDX-License-Identifier: MIT-0
// C that a C++ compiler refuses (malloc without a cast): gpucc must give it to GCC, as C.
#include <stdlib.h>
#include "rows.h"
int plain_choose(const int *city, const long long *amount, int n, int wanted, int count, unsigned long long total) {
  int *found = malloc(n * sizeof *found), rows = 0;
  unsigned long long sum = 0;
  for (int i = 0; i < n; i++) if (city[i] == wanted) { found[rows++] = i; sum += amount[i]; }
  free(found);
  return rows == count && sum == total;
}

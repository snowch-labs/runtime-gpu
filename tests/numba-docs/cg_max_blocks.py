# cooperative_groups.rst: grid group, sync and max_cooperative_grid_blocks
import numpy as np
from numba import cuda, int32

sig = (int32[:,::1],)

@cuda.jit(sig)
def sequential_rows(M):
    col = cuda.grid(1)
    g = cuda.cg.this_grid()

    rows = M.shape[0]
    cols = M.shape[1]

    for row in range(1, rows):
        opposite = cols - col - 1
        # Each row's elements are one greater than the previous row
        M[row, col] = M[row - 1, opposite] + 1
        # Wait until all threads have written their column element,
        # and that the write is visible to all other threads
        g.sync()

A = np.zeros((32, 32), dtype=np.int32)                         # glue, smaller than the doc's 1024x1024
blockdim = 16
griddim = A.shape[1] // blockdim
sequential_rows[griddim, blockdim](A)
assert (A == np.arange(32)[:, None]).all()
overload = sequential_rows.overloads[(int32[:,::1],)]
max_blocks = overload.max_cooperative_grid_blocks(blockdim)
print(max_blocks)
print("PASS")

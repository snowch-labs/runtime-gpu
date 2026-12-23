# doc_examples/test_random.py (examples.rst "Random numbers"), at 1/1000 of the volume:
# the original fills a 701x900x719 float32 array (1.8 GB) from 2,097,152 RNG states.
from numba import cuda
from numba.cuda.random import (create_xoroshiro128p_states,
                               xoroshiro128p_uniform_float32)
import numpy as np

@cuda.jit
def random_3d(arr, rng_states):
    # Per-dimension thread indices and strides
    startx, starty, startz = cuda.grid(3)
    stridex, stridey, stridez = cuda.gridsize(3)

    # Linearized thread index
    tid = (startz * stridey * stridex) + (starty * stridex) + startx

    # Use strided loops over the array to assign a random value to each entry
    for i in range(startz, arr.shape[0], stridez):
        for j in range(starty, arr.shape[1], stridey):
            for k in range(startx, arr.shape[2], stridex):
                arr[i, j, k] = xoroshiro128p_uniform_float32(rng_states, tid)

X, Y, Z = 70, 90, 72            # docs: 701, 900, 719
bx, by, bz = 8, 8, 8
gx, gy, gz = 2, 2, 2            # docs: 16, 16, 16

nthreads = bx * by * bz * gx * gy * gz
rng_states = create_xoroshiro128p_states(nthreads, seed=1)
arr = cuda.device_array((X, Y, Z), dtype=np.float32)
random_3d[(gx, gy, gz), (bx, by, bz)](arr, rng_states)

host_arr = arr.copy_to_host()
print(np.mean(host_arr))
assert 0.49 < np.mean(host_arr) < 0.51
assert np.all(host_arr <= 1.0) and np.all(host_arr >= 0.0)
print("PASS")

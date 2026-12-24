# A write past the end of an array stops the program and names the array.
# run.mjs runs it.
import numpy as np
from numba import cuda
@cuda.jit
def fill(out, n):
    i = cuda.grid(1)
    if i < n: out[i] = i
@cuda.jit
def group(out, n):
    i = cuda.syncthreads_count(1); out[0] = i
@cuda.jit
def two2(out, x):
    i = cuda.grid(1); out[i] = x[i] * 2
def expect(what, call, text=None):
    try: call(); got = None
    except Exception as e: got = type(e).__name__ + ": " + str(e)
    print("right" if bool(got) == bool(text) and (not text or text in got) else "WRONG", what, "|", got)
a = cuda.device_array(10, np.float32); b = cuda.device_array(10, np.int64); c = cuda.device_array(7, np.int8)
expect("inside", lambda: fill[1, 64](a, 10)); expect("one past", lambda: fill[1, 64](a, 11), "index 10")
expect("band is repaired", lambda: fill[1, 64](a, 10)); expect("int64", lambda: fill[1, 64](b, 42), "index 10")
expect("int8", lambda: fill[1, 64](c, 8), "index 7"); expect("part", lambda: fill[1, 64](a[5:], 6), "that out is a part of")
@cuda.jit
def two(x, out):
    i = cuda.grid(1); out[i] = x[i] * 2
expect("no check of the index", lambda: two[2, 64](np.arange(100, dtype=np.float32), np.zeros(100, np.float32)), "array out")
@cuda.jit
def both(out, n):
    i = cuda.syncthreads_or(1); out[0] = i
@cuda.jit
def every(out, n):
    i = cuda.syncthreads_and(1); out[0] = i
expect("syncthreads_or", lambda: both[1, 4](a, 1), "cuda.syncthreads_or,"); expect("syncthreads_and", lambda: every[1, 4](a, 1), "cuda.syncthreads_and,")
expect("syncthreads_count", lambda: group[1, 4](a, 1), "syncthreads_count")
expect("same size, first", lambda: two2[2, 64](np.zeros(100, np.float32), np.arange(100, dtype=np.float32)), "array out")
def plain(out):
    i = cuda.grid(1); out[i // 16, i % 16] = 1
grid2 = cuda.jit(plain)
expect("two dimensions", lambda: grid2[1, 32](np.zeros((1, 16), np.int32)), "row by row")

@cuda.jit
def grey(out, value):
    i = cuda.grid(1); out[i] = value
@cuda.jit
def ramp(out):
    i = cuda.grid(1); out[i] = i
for t in (np.uint8, np.int16, np.float32):   # one number again and again: no byte value may hide it
    for value in range(0, 256, 5) if t is np.uint8 else (0, 1, -1, 205, -12851, 127):
        try: grey[1, 64](cuda.device_array(40, t), value); print("WRONG", t.__name__, value, "not noticed")
        except IndexError: pass
for n in range(1, 256, 9):   # a sequence, from every start
    try: ramp[4, 64](cuda.device_array(n, np.uint8)); print("WRONG sequence after", n, "not noticed")
    except IndexError: pass
print("right one number and sequences")

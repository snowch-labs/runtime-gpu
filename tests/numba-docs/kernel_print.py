# cudapysupported.rst: print() in a kernel (integers, floats, strings)
from numba import cuda

@cuda.jit
def f(x):
    print(x, 3.5, "text", cuda.threadIdx.x)

f[1, 2](7)
cuda.synchronize()

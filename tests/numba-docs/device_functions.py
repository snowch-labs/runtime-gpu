# device-functions.rst
import numpy as np
from numba import cuda

@cuda.jit(device=True)
def a_device_function(a, b):
    return a + b

@cuda.jit                                                    # glue: a kernel that calls it
def kernel(x, y, out):
    i = cuda.grid(1)
    if i < out.size:
        out[i] = a_device_function(x[i], y[i])

x = np.arange(10.0); out = np.zeros(10)
kernel[1, 32](x, x, out)
assert (out == 2 * x).all()
print("PASS")

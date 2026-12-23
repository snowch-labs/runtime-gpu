# ufunc.rst: CUDA ufuncs, a ufunc that calls a device function, and a gufunc
import math
from numba import vectorize, cuda
import numpy as np

@vectorize(['float32(float32, float32, float32)',
            'float64(float64, float64, float64)'],
           target='cuda')
def cu_discriminant(a, b, c):
    return math.sqrt(b ** 2 - 4 * a * c)

N = 10000
dtype = np.float32

# prepare the input
A = np.array(np.random.sample(N), dtype=dtype)
B = np.array(np.random.sample(N) + 10, dtype=dtype)
C = np.array(np.random.sample(N), dtype=dtype)

D = cu_discriminant(A, B, C)

print(D)  # print result
assert np.allclose(D, np.sqrt(B ** 2 - 4 * A * C), rtol=1e-6)

# define a device function
@cuda.jit('float32(float32, float32, float32)', device=True, inline=True)
def cu_device_fn(x, y, z):
    return x ** y / z

# define a ufunc that calls our device function
@vectorize(['float32(float32, float32, float32)'], target='cuda')
def cu_ufunc(x, y, z):
    return cu_device_fn(x, y, z)

r = cu_ufunc(A, np.float32(2) + A * 0, C + 1)               # glue: call it
assert np.allclose(r, A ** 2 / (C + 1), rtol=1e-5)

from numba import guvectorize

@guvectorize(['void(float32[:,:], float32[:,:], float32[:,:])'],
             '(m,n),(n,p)->(m,p)', target='cuda')
def matmulcore(A, B, C):
    m, n = A.shape                                            # glue: the doc elides the body
    n, p = B.shape
    for i in range(m):
        for j in range(p):
            C[i, j] = 0
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]

a = np.random.rand(4, 3, 5).astype(np.float32); b = np.random.rand(4, 5, 2).astype(np.float32)
assert np.allclose(matmulcore(a, b), a @ b, rtol=1e-5)
print("PASS")

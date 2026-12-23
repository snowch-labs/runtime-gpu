# ufunc.rst stream example; N reduced from 1e8 to 1e5 and chunksize from 1e6 to 1e4 to fit the browser
import math
from numba import vectorize, cuda
import numpy as np

# the ufunc kernel
def discriminant(a, b, c):
    return math.sqrt(b ** 2 - 4 * a * c)

cu_discriminant = vectorize(['float32(float32, float32, float32)',
                             'float64(float64, float64, float64)'],
                            target='cuda')(discriminant)

N = int(1e+5)
dtype = np.float32

# prepare the input
A = np.array(np.random.sample(N), dtype=dtype)
B = np.array(np.random.sample(N) + 10, dtype=dtype)
C = np.array(np.random.sample(N), dtype=dtype)
D = np.empty(A.shape, dtype=A.dtype)

# create a CUDA stream
stream = cuda.stream()

chunksize = 1e+4
chunkcount = N // chunksize

# partition NumPy arrays into chunks
# no copying is performed
sA = np.split(A, chunkcount)
sB = np.split(B, chunkcount)
sC = np.split(C, chunkcount)
sD = np.split(D, chunkcount)

device_ptrs = []

with stream.auto_synchronize():
    # every operation in this context with be launched asynchronously
    # by using the CUDA stream

    # for each chunk
    for a, b, c, d in zip(sA, sB, sC, sD):
        # transfer to device
        dA = cuda.to_device(a, stream)
        dB = cuda.to_device(b, stream)
        dC = cuda.to_device(c, stream)
        dD = cuda.to_device(d, stream, copy=False) # no copying
        # launch kernel
        cu_discriminant(dA, dB, dC, out=dD, stream=stream)
        # retrieve result
        dD.copy_to_host(d, stream)
        # store device pointers to prevent them from freeing before
        # the kernel is scheduled
        device_ptrs.extend([dA, dB, dC, dD])

# data is ready at this point inside D
assert np.allclose(D, np.sqrt(B ** 2 - 4 * A * C), rtol=1e-6)
print("PASS")

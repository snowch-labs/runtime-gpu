# cuda-reference/kernel.rst: the launch configuration forms and the index expressions
import numpy as np
from numba import cuda

@cuda.jit
def func(x, y, z):
    i = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x
    stride = cuda.blockDim.x * cuda.gridDim.x
    for j in range(i, z.size, stride):
        z[j] = x[j] + y[j]

x = np.arange(300.0); y = 2 * x; z = np.zeros_like(x)      # glue
griddim, blockdim, stream, sharedmem = 2, 64, cuda.stream(), 0
func[griddim, blockdim, stream, sharedmem](x, y, z)
configured = func[griddim, blockdim, stream, sharedmem]
configured(x, y, z)
stream.synchronize()
assert (z == 3 * x).all()
print("PASS")

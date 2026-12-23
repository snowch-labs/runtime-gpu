# cuda-reference/types.rst: vector types
import numpy as np
from numba import cuda, uint32
from numba.cuda import float32x2, float32x3, uint32x2, uint32x3, uint32x4

@cuda.jit
def kernel(out, uout):
    # In kernel
    f3 = float32x3(0.0, -1.0, 1.0)
    zero = uint32(0)
    u2 = uint32x2(1, 2)
    # Construct a 3-component vector with primitive type and a 2-component vector
    u3 = uint32x3(zero, u2)
    # Construct a 4-component vector with 2 2-component vectors
    u4 = uint32x4(u2, u2)
    v1 = float32x2(1.0, 1.0)
    v2 = float32x2(1.0, -1.0)
    dotprod = v1.x * v2.x + v1.y * v2.y
    out[0] = f3.x; out[1] = f3.y; out[2] = f3.z; out[3] = dotprod
    uout[0] = u3.x; uout[1] = u3.y; uout[2] = u3.z; uout[3] = u4.w

out = np.zeros(4, np.float32); uout = np.zeros(4, np.uint32)
kernel[1, 1](out, uout)
print(out, uout)
assert out.tolist() == [0, -1, 1, 0] and uout.tolist() == [0, 1, 2, 2]
print("PASS")

# memory.rst: dynamic shared memory (both examples verbatim, plus the launch form)
from numba import cuda
import numpy as np

@cuda.jit
def f():
   f32_arr = cuda.shared.array(0, dtype=np.float32)
   i32_arr = cuda.shared.array(0, dtype=np.int32)
   f32_arr[0] = 3.14
   print(f32_arr[0])
   print(i32_arr[0])

f[1, 1, 0, 4]()
cuda.synchronize()

@cuda.jit
def f_with_view():
   f32_arr = cuda.shared.array(0, dtype=np.float32)
   i32_arr = cuda.shared.array(0, dtype=np.int32)[1:] # 1 int32 = 4 bytes
   f32_arr[0] = 3.14
   i32_arr[0] = 1
   print(f32_arr[0])
   print(i32_arr[0])

f_with_view[1, 1, 0, 8]()
cuda.synchronize()

@cuda.jit
def kernel_func(x):
   dyn_arr = cuda.shared.array(0, dtype=np.float32)
   dyn_arr[cuda.threadIdx.x] = cuda.threadIdx.x               # glue body
   cuda.syncthreads()
   x[cuda.grid(1)] = dyn_arr[31 - cuda.threadIdx.x]

x = np.zeros(32 * 32, dtype=np.float32)
kernel_func[32, 32, 0, 128](x)
assert (x.reshape(32, 32) == np.arange(31, -1, -1)).all()
print("PASS")

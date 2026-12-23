# cuda_array_interface.rst: streams and events around a CAI array (no third-party library)
import numpy as np
from numba import cuda, int32, void

@cuda.jit(void(int32[::1]))   # docs write (void, int32[::1]), a typo that fails on real Numba too
def initialize_array(x):
    i = cuda.grid(1)
    if i < len(x):
        x[i] = i

array_stream = cuda.stream()
kernel_stream = cuda.stream()
N = 16384
x = cuda.device_array(N, stream=array_stream, dtype=np.int32)   # glue: the doc's int64 default would not match int32[::1]
nthreads = 256
nblocks = N // nthreads

initialize_array[nthreads, nblocks, kernel_stream](x)
# Create event
evt = cuda.event()
# Record the event after the kernel launch in kernel_stream
evt.record(kernel_stream)
# Wait for the event in array_stream
evt.wait(array_stream)
import numpy as np
assert (x.copy_to_host(stream=array_stream) == np.arange(N)).all()
print(x.__cuda_array_interface__["shape"], x.__cuda_array_interface__["typestr"])
print("PASS")

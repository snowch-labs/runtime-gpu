# Runs the four kernels from PTX in runtime-gpu, through Numba's own driver
# objects. PTX is set by the page before this text, as the variable PTX.
import ctypes
import numpy as np
from numba import cuda
from numba.cuda.cudadrv import driver as drv

ctx = cuda.current_context()
mod = ctx.create_module_ptx(PTX)
fn = lambda name: mod.get_function(name)

def launch(name, grid, block, *args, shared=0):
    vals = []
    for a in args:
        if hasattr(a, 'device_ctypes_pointer'):
            vals.append(ctypes.c_uint64(a.device_ctypes_pointer.value))
        elif isinstance(a, float):
            vals.append(ctypes.c_float(a))
        else:
            vals.append(ctypes.c_int32(a))
    drv.launch_kernel(fn(name).handle, grid, 1, 1, block, 1, 1, shared, 0, vals)
    cuda.synchronize()

ok = True
def check(label, got, want):
    global ok
    same = np.array_equal(np.asarray(got), np.asarray(want))
    ok = ok and same
    print(label, 'right' if same else 'WRONG', np.asarray(got).ravel()[:8].tolist())

# 1. One value from each thread: 4 blocks of 32.
out = cuda.device_array(128, np.int32)
launch('_Z4eachPi', 4, 32, out)
check('1 each', out.copy_to_host(), np.arange(128) * 10)

# 2. An array with a guard: 100 values, 4 blocks of 32 = 128 threads.
host = np.arange(100, dtype=np.float32)
a = cuda.to_device(np.concatenate([host, np.full(28, -1, np.float32)]))
launch('_Z5scalePfif', 4, 32, a, 100, 2.5)
got = a.copy_to_host()
check('2 guard', got[:100], host * 2.5)
check('2 untouched', got[100:], np.full(28, -1, np.float32))

# 3. A lost addition and its repair: 1 block of 256 threads.
t = cuda.to_device(np.zeros(1, np.int32))
launch('_Z10count_lostPi', 1, 256, t)
lost = int(t.copy_to_host()[0])
print('3 lost: 256 expected,', lost, 'found', '(lost, as taught)' if lost < 256 else '(NOT lost)')
t = cuda.to_device(np.zeros(1, np.int32))
launch('_Z12count_atomicPi', 1, 256, t)
check('3 atomic', t.copy_to_host(), [256])

# 4. Shared memory with a barrier: 8 blocks of 64.
src = np.arange(512, dtype=np.int32)
o = cuda.device_array(8, np.int32)
launch('_Z9block_sumPKiPi', 8, 64, cuda.to_device(src), o)
check('4 shared', o.copy_to_host(), src.reshape(8, 64).sum(axis=1))
print('ALL RIGHT' if ok and lost < 256 else 'NOT ALL RIGHT')

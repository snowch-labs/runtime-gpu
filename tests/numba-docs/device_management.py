# device-management.rst (run with two simulated GPUs)
from numba import cuda
cuda.select_device(0)
cuda.close()
cuda.select_device(1)  # assuming we have 2 GPUs
dev = cuda.current_context().device
# prints e.g. "GPU-e6489c45-5b68-3b03-bab7-0e7c8e809643"
print(dev.uuid)
print(dev.id, dev.name)
cuda.detect()
print("PASS")

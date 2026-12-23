# reduction.rst: cuda.reduce with a decorator and with a lambda
import numpy
from numba import cuda

@cuda.reduce
def sum_reduce(a, b):
    return a + b

A = (numpy.arange(1234, dtype=numpy.float64)) + 1
expect = A.sum()      # NumPy sum reduction
got = sum_reduce(A)   # cuda sum reduction
assert expect == got

sum_reduce = cuda.reduce(lambda a, b: a + b)
assert sum_reduce(A) == expect
print("PASS")

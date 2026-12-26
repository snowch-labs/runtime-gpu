# The page's side of the line, inside runtime-gpu's Python: one request a run.
# State lives in this module, which stays between runs.
import base64, ctypes, hashlib, re
from numba import cuda
from numba.cuda.cudadrv import driver as drv

GUARD_BYTES = 256
GUARD = bytes(129 + 37 * i % 126 for i in range(GUARD_BYTES))
arrays = {}      # address -> [memory, size]
modules = {}     # sha of PTX -> module
ptx_key = None

def b64(data): return base64.b64encode(data).decode()
def fail(code, text): return 'A %d %s' % (code, b64(text.encode()))
def short(mangled):
    m = re.match(r'_Z(\d+)', mangled)
    return mangled[len(m.group(0)):len(m.group(0)) + int(m.group(1))] if m else mangled

def place(address, size):
    for start, (memory, length) in arrays.items():
        if start <= address and address + size <= start + length:
            return memory.view(address - start)
    return None

def guard(start):
    memory, size = arrays[start]
    drv.host_to_device(memory.view(size), GUARD, GUARD_BYTES)

def handle(line):
    global ptx_key
    w = line.split(' ')
    op, ctx = w[1], cuda.current_context()
    if op == 'malloc':
        size = int(w[2])
        try:
            memory = ctx.memalloc(size + GUARD_BYTES)
        except drv.CudaAPIError:
            return fail(2, 'cudaMalloc: the simulated GPU has no room for %s bytes.' % format(size, ','))
        arrays[memory.device_ctypes_pointer.value] = [memory, size]
        guard(memory.device_ctypes_pointer.value)
        return 'A 0 %d' % memory.device_ctypes_pointer.value
    if op == 'free':
        address = int(w[2])
        if address == 0: return 'A 0'
        if address not in arrays:
            return fail(17, 'cudaFree: this pointer is not the start of GPU memory from cudaMalloc.')
        arrays.pop(address)   # Numba frees the memory when nothing holds it
        return 'A 0'
    if op in ('h2d', 'd2h', 'memset'):
        address, size = int(w[2]), int(w[-2] if op == 'memset' else w[3])
        if op == 'memset': size = int(w[4])
        target = place(address, size)
        name = {'h2d': 'cudaMemcpy', 'd2h': 'cudaMemcpy', 'memset': 'cudaMemset'}[op]
        if target is None:
            return fail(1, '%s: %s bytes at this address are not inside one array from cudaMalloc.' % (name, format(size, ',')))
        if op == 'h2d':
            data = base64.b64decode(w[4])
            drv.host_to_device(target, data, size)
            return 'A 0'
        if op == 'memset':
            drv.host_to_device(target, bytes([int(w[3])]) * size, size)
            return 'A 0'
        out = (ctypes.c_ubyte * size)()
        drv.device_to_host(out, target, size)
        return 'A 0 ' + b64(bytes(out))
    if op == 'ptx':
        text = base64.b64decode(w[2])
        ptx_key = hashlib.sha256(text).hexdigest()
        if ptx_key not in modules:
            modules[ptx_key] = ctx.create_module_ptx(text.decode())
        return 'A 0'
    if op == 'launch':
        name, numbers = w[2], [int(x) for x in w[3:10]]
        kernel = modules[ptx_key].get_function(name)
        raw = base64.b64decode(w[11]) if w[11] != '-' else b''
        args = []
        if w[10] != '-':
            for part in w[10].split(','):
                at, size = (int(x) for x in part.split(':'))
                args.append((ctypes.c_ubyte * size).from_buffer_copy(raw[at:at + size]))
        threads = numbers[3] * numbers[4] * numbers[5]
        if threads > 1024 or threads == 0:
            return fail(9, 'The launch of %s asks for %s threads in a block. A block can have 1 to 1,024 threads.' % (short(name), format(threads, ',')))
        try:
            drv.launch_kernel(kernel.handle, *numbers[:6], numbers[6], 0, args)
            cuda.synchronize()
        except drv.CudaAPIError as error:
            return fail(4, 'The kernel %s failed on the simulated GPU: %s' % (short(name), error))
        band = (ctypes.c_ubyte * GUARD_BYTES)()
        for start, (memory, size) in arrays.items():
            drv.device_to_host(band, memory.view(size), GUARD_BYTES)
            if bytes(band) != GUARD:
                first = next(i for i, v in enumerate(band) if v != GUARD[i])
                guard(start)
                which = ''
                for n, a in enumerate(args):
                    if len(a) == 8 and int.from_bytes(bytes(a), 'little') == start:
                        which = ' that is argument %d' % (n + 1)
                return fail(4, ('The kernel %s wrote past the end of the array%s. The array has %s bytes, '
                                'and the kernel wrote at byte %s. A real GPU usually gives no message here: the write '
                                'can damage other data. Check the index before you write, for example with: if (i < n)')
                            % (short(name), which, format(size, ','), format(size + first, ',')))
        return 'A 0'
    return fail(999, 'Unknown request ' + op)

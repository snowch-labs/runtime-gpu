# The page's side of the line, inside runtime-gpu's Python: one request a run.
# State lives in this module, which stays between runs.
import base64, ctypes, hashlib, re
from numba import cuda
from numba.cuda.cudadrv import driver as drv

GUARD_BYTES = 256
GUARD = bytes(129 + 37 * i % 126 for i in range(GUARD_BYTES))
arrays = {}      # address -> [memory, size]
modules = {}     # sha of PTX -> module
params = {}      # kernel name -> byte size of each parameter, as its PTX declares them
ptx_key = None

def b64(data): return base64.b64encode(data).decode()
def fail(code, text): return 'A %d %s' % (code, b64(text.encode()))
def short(mangled):
    m = re.match(r'_Z(\d+)', mangled)
    return mangled[len(m.group(0)):len(m.group(0)) + int(m.group(1))] if m else mangled

SIZES = {'c': 1, 'a': 1, 'h': 1, 'b': 1, 's': 2, 't': 2, 'i': 4, 'j': 4, 'f': 4, 'l': 8, 'm': 8, 'x': 8, 'y': 8, 'd': 8}
NAMES = {'c': 'char', 'a': 'signed char', 'h': 'unsigned char', 'b': 'bool', 's': 'short', 't': 'unsigned short', 'i': 'int',
         'j': 'unsigned int', 'f': 'float', 'l': 'long', 'm': 'unsigned long', 'x': 'long long', 'y': 'unsigned long long', 'd': 'double'}

def parameters(mangled):
    """The element type of each parameter, from Clang's name for the kernel: None for a value or a type we do not read."""
    m = re.match(r'_Z(\d+)', mangled)
    if not m: return []
    rest, out, seen = mangled[len(m.group(0)) + int(m.group(1)):], [], []
    while rest:
        s = re.match(r'S(\d*)_', rest)
        if s:
            out.append(seen[int(s.group(1)) + 1 if s.group(1) else 0] if seen else None); rest = rest[len(s.group(0)):]; continue
        p = re.match(r'P(K?)([a-z])', rest)
        if p:
            if p.group(1): seen.append(p.group(2))   # K f
            seen.append(p.group(2)); out.append(p.group(2)); rest = rest[len(p.group(0)):]; continue
        out.append(None); rest = rest[1:]
    return out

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
        for entry, body in re.findall(r'\.entry\s+(\w+)\s*\(([^)]*)\)', text.decode()):
            sizes = []
            for decl in body.split(','):
                a = re.search(r'\.[a-z]*(8|16|32|64)\b(?:\s+\w+)?(?:\[(\d+)\])?', decl.split('.param', 1)[-1])
                bits = int(a.group(1)) if a else 64
                sizes.append(bits // 8 * int(a.group(2)) if a and a.group(2) else bits // 8)
            params[entry] = sizes
        return 'A 0'
    if op == 'launch':
        name, numbers = w[2], [int(x) for x in w[3:10]]
        kernel = modules[ptx_key].get_function(name)
        raw = base64.b64decode(w[11]) if w[11] != '-' else b''
        args = []
        if w[10] != '-':
            for part in w[10].split(','):
                at, size = (int(x) for x in part.split(':'))
                value = raw[at:at + size]
                want = params.get(name, [])[len(args)] if len(params.get(name, [])) > len(args) else size
                if want > size:   # a 32-bit program (WebAssembly) gives 4-byte pointers; the PTX takes 8
                    value = value + bytes(want - size)
                args.append((ctypes.c_ubyte * len(value)).from_buffer_copy(value))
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
                which, where, kinds = '', 'The array has %s bytes. ' % format(size, ','), parameters(name)
                for n, a in enumerate(args):
                    if len(a) == 8 and int.from_bytes(bytes(a), 'little') == start:
                        which = ' that is argument %d' % (n + 1)
                        kind = kinds[n] if n < len(kinds) else None
                        if kind in SIZES and size % SIZES[kind] == 0:
                            count = size // SIZES[kind]
                            where = ('The array has %s values of type %s, so the last index is %s. The kernel wrote at index %s. '
                                     % (format(count, ','), NAMES[kind], format(count - 1, ','), format((size + first) // SIZES[kind], ',')))
                return fail(4, ('The kernel %s wrote past the end of the array%s. %sA real GPU usually gives no message here: '
                                'the write can damage other data. Check the index before you write, for example with: if (i < n)')
                            % (short(name), which, where))
        return 'A 0'
    return fail(999, 'Unknown request ' + op)

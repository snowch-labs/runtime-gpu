"""Run learner programs with Numba's own CUDA target on GPGPU-Sim in Pyodide.

The program imports the real numba.cuda. Numba compiles kernels, allocates
memory, copies data and launches through its ctypes CUDA driver, which loads
our driver layer for GPGPU-Sim (simulated-gpu.so). Two closed NVIDIA pieces are replaced:
NVVM becomes LLVM's NVPTX backend compiled to WebAssembly, and NVIDIA's
linker is skipped because GPGPU-Sim loads PTX text directly. Device math
comes from LLVM libc and musl instead of libdevice (tools/libm).

The worker calls install() once, then run_program() for each run.
"""
import builtins
import gc
import importlib
import inspect
import io
from contextlib import redirect_stderr, redirect_stdout
import ctypes
from io import StringIO
import json
import linecache
import os
from pathlib import Path
import re
import shutil
import sys
import sysconfig
import traceback
from types import MethodType, ModuleType, SimpleNamespace

os.environ.update({
    "NUMBA_DISABLE_INTEL_SVML": "1",
    "NUMBA_CPU_NAME": "generic",
    "NUMBA_DISABLE_CUDA": "0",              # Numba disables CUDA on 32-bit hosts by default
    "NUMBA_CUDA_USE_NVIDIA_BINDING": "0",   # use the ctypes driver
    "NUMBA_CUDA_DRIVER": "/usr/lib/simulated-gpu.so",
    "PTX_SIM_MODE_FUNC": "1",               # functional simulation; the driver's timing mode is apart
    # Teaching grids are small on purpose; the hint is for real GPUs.
    "NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS": "0",
})

import warnings

# Pyodide's Python uses FNV string hashing; kernels hash nothing.
warnings.filterwarnings("ignore", message="FNV hashing is not implemented in Numba")

# Numba derives intp from the Python process. CUDA pointers and the array ABI
# are 64-bit even though Python runs in wasm32.
config_file = Path(sysconfig.get_paths()["purelib"]) / "numba/core/config.py"
# Compiled packages (config.pyc without config.py) already have this change.
machine_bits = "MACHINE_BITS = tuple.__itemsize__ * 8"
if config_file.exists() or not config_file.with_suffix(".pyc").exists():
    config_source = config_file.read_text()
    if machine_bits in config_source:
        config_file.write_text(config_source.replace(machine_bits, "MACHINE_BITS = 64"))
    elif "MACHINE_BITS = 64" not in config_source:
        raise RuntimeError("This Numba version needs an updated NVPTX64 configuration.")

from llvmlite import ir
from numba import typed

import runtime_timeline as timeline   # timeline.py: the modelled timeline, and the settings a program can change


class UnavailableCPUContainer:
    def __init__(self, *_args, **_kwargs):
        raise NotImplementedError("Typed containers need the Numba CPU runtime.")


# CUDA extension discovery imports these names; their CPU JIT implementations
# need LLVM's native execution engine, which the browser does not have.
typed.Dict = typed.List = typed.Set = UnavailableCPUContainer

from numba.core import cpu, errors, utils
from numba.core.registry import CPUDispatcher


class NoCPUCodegen:
    """Numba's CPU JIT needs LLVM's native backend, which the browser lacks.
    CPU dispatchers can still be created, kernels can call them (the CUDA
    target compiles their Python source as device functions), and host calls
    run the Python source."""

    def __getattr__(self, name):
        raise NotImplementedError("Numba's CPU JIT is not available in the browser; "
                                  "call this function from a CUDA kernel instead.")


def cpu_init(self):
    self.is32bit = utils.MACHINE_BITS == 32
    self._internal_codegen = NoCPUCodegen()


cpu.CPUContext.init = cpu_init
CPUDispatcher.__call__ = lambda self, *args, **kwargs: self.py_func(*args, **kwargs)

import numpy as np

import numba
from numba import cuda
from numba.cuda import api, codegen, dispatcher
from numba.core import types as numba_types
from numba.core.typing.templates import fold_arguments
from numba.cuda import random as cuda_random
from numba.cuda.cudadrv import devicearray, devices, driver, enums, libs, nvvm


def round_up(size, alignment):
    return (size + alignment - 1) // alignment * alignment


def gpu_layout(dtype):
    """Size and alignment of an LLVM type in the NVPTX64 ABI."""
    if isinstance(dtype, ir.PointerType):
        return 8, 8
    if isinstance(dtype, ir.IntType):
        size = max(1, (dtype.width + 7) // 8)
        alignment = 1 << (size - 1).bit_length()
        return round_up(size, alignment), alignment
    if isinstance(dtype, ir.HalfType):
        return 2, 2
    if isinstance(dtype, ir.FloatType):
        return 4, 4
    if isinstance(dtype, ir.DoubleType):
        return 8, 8
    if isinstance(dtype, ir.ArrayType):
        size, alignment = gpu_layout(dtype.element)
        return size * dtype.count, alignment
    if isinstance(dtype, ir.BaseStructType):
        size, alignment = 0, 1
        for member in dtype.elements:
            stride, member_alignment = gpu_layout(member)
            if dtype.packed:
                member_alignment = 1
            size = round_up(size, member_alignment) + stride
            alignment = max(alignment, member_alignment)
        return round_up(size, alignment), alignment
    raise ValueError(f"Unsupported NVPTX64 ABI type {dtype}.")


ir.Type.get_abi_size = lambda self, *_: gpu_layout(self)[0]
ir.Type.get_abi_alignment = lambda self, *_: gpu_layout(self)[1]
nvvm.NVVM = lambda: SimpleNamespace(data_layout=nvvm._datalayout_i128,
                                    get_ir_version=lambda: (2, 0, 3, 1))

# Kernel parameters: device pointers and Py_ssize_t are 64-bit in the PTX ABI.
dispatcher.ctypes = SimpleNamespace(**{**vars(ctypes), "c_void_p": ctypes.c_uint64,
                                       "c_ssize_t": ctypes.c_int64})


call_template = dispatcher.CUDADispatcher.get_call_template


def folded_call_template(self, args, kws):
    """Device functions with *args, such as Numba's generic max() and min(),
    get their arguments folded into a tuple, as Numba's CPU dispatcher does.
    The legacy CUDA dispatcher passed them unfolded and failed to compile."""
    pysig = utils.pysignature(self.py_func)
    if not any(p.kind == p.VAR_POSITIONAL for p in pysig.parameters.values()):
        return call_template(self, args, kws)
    args = fold_arguments(pysig, args, kws, lambda index, param, value: value,
                          lambda index, param, default: numba_types.Omitted(default),
                          lambda index, param, values: numba_types.StarArgTuple(values))
    return call_template(self, tuple(args), {})


dispatcher.CUDADispatcher.get_call_template = folded_call_template



# ------------------------------------------------------ random numbers

# Numba seeds its xoroshiro128+ states on the CPU with @jit loops: 128 steps
# per state. Pyodide has no CPU JIT, so a million states took hours. This
# computes the same states, bit for bit, with NumPy.
RNG_MASK = (1 << 64) - 1
RNG_JUMP = (0xbeac0467eba5facb, 0xd86b048b86aa9922)


def _rng_next(s0, s1):
    s1 ^= s0
    rot = lambda x, k: ((x << k) | (x >> (64 - k))) & RNG_MASK
    return rot(s0, 55) ^ s1 ^ ((s1 << 14) & RNG_MASK), rot(s1, 36)


def _rng_jump(state):
    s0, s1 = state & RNG_MASK, state >> 64
    a0 = a1 = 0
    for word in RNG_JUMP:
        for b in range(64):
            if word >> b & 1:
                a0 ^= s0
                a1 ^= s1
            s0, s1 = _rng_next(s0, s1)
    return a0 | a1 << 64


def _rng_apply(columns, state):
    out = 0
    for k in range(128):
        if state >> k & 1:
            out ^= columns[k]
    return out


def vectorised_rng_states(states, seed, subsequence_start):
    """numba.cuda.random.init_xoroshiro128p_states_cpu, vectorised: state i is
    the seeded state advanced by (subsequence_start + i) jumps of 2**64 steps.
    The jump is linear over GF(2), so the powers of its 128x128 matrix,
    applied with byte lookup tables, give every state at once."""
    n = states.shape[0]
    if n < 1:
        return
    z = (int(seed) + 0x9E3779B97F4A7C15) & RNG_MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & RNG_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & RNG_MASK
    z ^= z >> 31
    base = z | z << 64
    power = [_rng_jump(1 << k) for k in range(128)]       # columns of J
    start = int(subsequence_start)
    while start:
        if start & 1:
            base = _rng_apply(power, base)
        power = [_rng_apply(power, c) for c in power]
        start >>= 1
    lo = np.full(n, base & RNG_MASK, dtype=np.uint64)
    hi = np.full(n, base >> 64, dtype=np.uint64)
    index = np.arange(n, dtype=np.int64)
    columns = [_rng_jump(1 << k) for k in range(128)]    # J^(2^bit)
    for bit in range((n - 1).bit_length()):
        chosen = (index >> bit) & 1 == 1
        tables_lo = np.zeros((16, 256), dtype=np.uint64)
        tables_hi = np.zeros((16, 256), dtype=np.uint64)
        for p in range(16):
            for value in range(1, 256):
                low = value & -value
                k = p * 8 + low.bit_length() - 1
                prev = value ^ low
                tables_lo[p, value] = tables_lo[p, prev] ^ np.uint64(columns[k] & RNG_MASK)
                tables_hi[p, value] = tables_hi[p, prev] ^ np.uint64(columns[k] >> 64)
        sub_lo, sub_hi = lo[chosen], hi[chosen]
        new_lo = np.zeros_like(sub_lo)
        new_hi = np.zeros_like(sub_hi)
        for p in range(16):
            word, shift = (sub_lo, p * 8) if p < 8 else (sub_hi, (p - 8) * 8)
            byte = ((word >> np.uint64(shift)) & np.uint64(0xff)).astype(np.intp)
            new_lo ^= tables_lo[p, byte]
            new_hi ^= tables_hi[p, byte]
        lo[chosen], hi[chosen] = new_lo, new_hi
        columns = [_rng_apply(columns, c) for c in columns]
    states['s0'] = lo
    states['s1'] = hi


cuda_random.init_xoroshiro128p_states_cpu = vectorised_rng_states

# ---------------------------------------------------------------- compiler

_backend = None   # LLVM IR text -> PTX text, set by install()


def linked_module(modules):
    """Merge Numba's IR modules (kernel plus device helpers) into one.

    Numba caches device functions and overload helpers and links the same
    helper module into later kernels, so their metadata nodes are shared
    between kernels and may already carry numbers from an earlier link.
    Collect every node this kernel uses and number them all afresh."""
    linked, *helpers = modules
    # The kernel's own nodes, before any earlier call to this function
    # replaced its list.
    own = linked.__dict__.setdefault("_lab_own_metadata", list(linked.metadata))
    merged, unique = {id(linked)}, []
    for helper in helpers:
        if id(helper) in merged:  # cuda.reduce brings one module twice
            continue
        merged.add(id(helper))
        unique.append(helper)
        for name, item in helper.globals.items():
            existing = linked.globals.get(name)
            if existing is None or (getattr(existing, "is_declaration", False)
                                    and not getattr(item, "is_declaration", False)):
                linked.globals[name] = item
        # With line information each module has its own compile unit. LLVM
        # drops all debug information when one of them is not listed.
        units = helper.namedmetadata.get("llvm.dbg.cu")
        if units is not None:
            listed = linked.add_named_metadata("llvm.dbg.cu")
            for unit in units.operands:
                if all(unit is not other for other in listed.operands):
                    listed.add(unit)

    order, seen = [], set()

    def visit(value):
        if isinstance(value, tuple):  # debug-info operands are (key, value)
            for item in value:
                visit(item)
        elif isinstance(value, (ir.MDValue, ir.DIValue)) and id(value) not in seen:
            seen.add(id(value))
            order.append(value)
            for operand in value.operands:
                visit(operand)

    for node in own:
        visit(node)
    for helper in unique:
        for node in helper.metadata:
            visit(node)
    for named in linked.namedmetadata.values():
        for operand in named.operands:
            visit(operand)
    attached = []
    for item in linked.globals.values():
        for node in getattr(item, "metadata", {}).values():
            visit(node)
        for block in getattr(item, "blocks", ()):
            for instruction in block.instructions:
                if instruction.metadata:
                    attached.append(instruction)
                for node in instruction.metadata.values():
                    visit(node)
    for number, node in enumerate(order):
        # Assign directly: the name setter registers the number in the
        # node's own module scope, where it may be taken, and appends ".1".
        node._name = str(number)
        node._clear_string_cache()
        node.__dict__.pop("_StringReferenceCaching__cached_refstr", None)
    # An instruction caches its text, attachments (!prof !N) included.
    for instruction in attached:
        instruction._clear_string_cache()
    linked.metadata = order
    return linked


def nvvm_replace(llvmir):
    """Numba declares its float atomic min/max/sub and integer inc/dec helpers
    and relies on compile_ir to substitute their definitions before NVVM sees
    the module. Apply the same substitutions, without the conversion to
    NVVM's older IR dialect, which our LLVM does not need."""
    downgrade = nvvm.llvm140_to_70_ir
    nvvm.llvm140_to_70_ir = lambda text: text
    try:
        return nvvm.llvm_replace(llvmir)
    finally:
        nvvm.llvm140_to_70_ir = downgrade


RET = re.compile(r"^(\s*)(@!?%p\w+\s+)?ret(\.uni)?;", re.M)
DEBUG_SECTION = re.compile(r"^\s*\.section\s+\.debug_\w+\s*\{[^}]*\}[ \t]*\n?", re.M)


def debug_sections(ptx):
    """With line information LLVM adds DWARF sections, which GPGPU-Sim's
    parser does not take. The .file and .loc lines stay: they name the
    program's lines."""
    return DEBUG_SECTION.sub("", ptx)


def single_exit(ptx):
    """GPGPU-Sim's reconvergence analysis expects one ret per function."""
    out, body, depth, n = [], [], 0, 0
    for line in ptx.splitlines(keepends=True):
        if depth == 0 and line.startswith("{"):
            depth, body = 1, [line]
            continue
        if depth:
            if line.startswith("}"):
                text = "".join(body)
                if len(RET.findall(text)) > 1:
                    label = f"$L__single_exit_{n}"
                    n += 1
                    text = RET.sub(lambda m: f"{m[1]}{m[2] or ''}bra.uni {label};", text)
                    text += f"{label}:\n\tret;\n"
                out.append(text + line)
                depth = 0
            else:
                body.append(line)
            continue
        out.append(line)
    return "".join(out)


VECTOR_STORE = re.compile(
    r"^(\s*)(@!?%p\w+\s+)?(st(?:\.\w+)*?)\.v([24])\.([bsuf])(\d+)\s+\[([^\]]+)\],\s*\{([^}]*)\};$",
    re.M)


def scalar_stores(ptx):
    """GPGPU-Sim's parser takes only registers in a vector operand."""
    def split(match):
        indent, guard, op, _, kind, bits, address, values = match.groups()
        values = [value.strip() for value in values.split(",")]
        if all(value.startswith("%") for value in values):
            return match[0]
        base, _, offset = address.partition("+")
        offset = int(offset or 0)
        size = int(bits) // 8
        return "\n".join(
            f"{indent}{guard or ''}{op}.{kind}{bits} \t[{base}+{offset + i * size}], {value};"
            for i, value in enumerate(values))
    return VECTOR_STORE.sub(split, ptx)


def not_on_model(reason, instead="If you changed the program, go back to the last version that ran and try another way."):
    """The error for a kernel that is right on a real GPU but not run here."""
    return NotImplementedError("The model GPU did not run the kernel, so there is no result. "
                               f"{reason} On a real GPU the kernel can be right. {instead}")


FLOAT_TEST = re.compile(r"^(\s*)(@!?%p\w+\s+)?testp\.(\w+)\.f(32|64)\s+(%\w+),\s*(%\w+);$", re.M)


def float_tests(ptx):
    """GPGPU-Sim has no testp. LLVM uses it for the remainder of two floats
    (Python's % and //), to ask whether a number is infinite or finite."""
    def compare(match):
        indent, guard, kind, bits, result, value = match.groups()
        guard = guard or ""
        if kind in ("number", "notanumber"):
            test = "num" if kind == "number" else "nan"
            return f"{indent}{guard}setp.{test}.f{bits} {result}, {value}, {value};"
        if kind not in ("infinite", "finite"):
            raise not_on_model(f"The kernel asks whether a number is {kind} (testp.{kind}), which the model GPU does not support.")
        infinity = "0f7F800000" if bits == "32" else "0d7FF0000000000000"
        test = "eq" if kind == "infinite" else "lt"
        return (f"{indent}{{ .reg .f{bits} magnitude; {guard}abs.f{bits} magnitude, {value}; "
                f"{guard}setp.{test}.f{bits} {result}, magnitude, {infinity}; }}")
    return FLOAT_TEST.sub(compare, ptx)


# Numba declares the functions of cuda.fp16 as i32 @__numba_wrapper_<name>(ptr
# result, i16 ...) and leaves the bodies to a file for NVIDIA's compiler. These
# bodies were written from Numba's Python files and the PTX manual. An i16 holds
# the bits of a float16, and 0 is Numba's "no error".
# Rounding to a whole number is one instruction, cvt with .rmi, .rpi, .rzi or
# .rni from .f16 to .f16 (PTX ISA, cvt). All others compute in float32 and round
# the result to float16, as NumPy does. Of /, 1/x, sqrt and 1/sqrt that is
# always the nearest float16.
HALF_ROUND = {"hfloor": "rmi", "hceil": "rpi", "htrunc": "rzi", "hrint": "rni"}
HALF_WIDE = {
    "hdiv": "fdiv float %a, %b",
    "hrcp": "fdiv float 1.0, %a",
    "hsqrt": "call float @llvm.sqrt.f32(float %a)",
    "hrsqrt": "call float @llvm.nvvm.rsqrt.approx.f(float %a)",
    "hexp2": "call float @llvm.nvvm.ex2.approx.f(float %a)",
    "hexp10": "call float @__nv_powf(float 10.0, float %a)",
    "hsin": "call float @__nv_sinf(float %a)",
    "hcos": "call float @__nv_cosf(float %a)",
    "hexp": "call float @__nv_expf(float %a)",
    "hlog": "call float @__nv_logf(float %a)",
    "hlog2": "call float @__nv_log2f(float %a)",
    "hlog10": "call float @__nv_log10f(float %a)",
}


def half_function(name):
    """The LLVM text that defines __numba_wrapper_<name>."""
    names = "ab" if name == "hdiv" else "a"
    if name in HALF_ROUND:
        body = [f'%r = call i16 asm "cvt.{HALF_ROUND[name]}.f16.f16 $0, $1;", "=h,h"(i16 %a.bits)']
    else:
        body = [line for x in names for line in (
            f"%{x}.half = bitcast i16 %{x}.bits to half", f"%{x} = fpext half %{x}.half to float")]
        body += [f"%wide = {HALF_WIDE[name]}", "%half = fptrunc float %wide to half", "%r = bitcast half %half to i16"]
    parameters = "".join(f", i16 %{x}.bits" for x in names)
    return "\n  ".join([f"define linkonce_odr i32 @__numba_wrapper_{name}(ptr %result{parameters}) {{",
                        *body, "store i16 %r, ptr %result", "ret i32 0"]) + "\n}\n"


def half_functions(ir_text):
    """Put the bodies in the place of Numba's declarations."""
    called = {}   # function that a body calls -> its declaration

    def define(declaration):
        name = declaration[1]
        if name not in HALF_ROUND and name not in HALF_WIDE:
            raise not_on_model(f"The kernel uses cuda.fp16.{name[1:]}, which the model GPU does not support.",
                               "Turn the value into a np.float32 first, and use the function from math.")
        text = half_function(name)
        for function, arguments in re.findall(r"call float @([\w.]+)\((.*?)\)", text):
            called[function] = f"declare float @{function}({', '.join(['float'] * len(arguments.split(',')))})"
        return text

    ir_text = re.sub(r'^declare i32 @"?__numba_wrapper_(\w+)"?\(.*\n?', define, ir_text, flags=re.M)
    declared = set(re.findall(r'^declare .*@"?([\w.]+)"?\(', ir_text, re.M))
    return "\n".join([ir_text, *(line for function, line in sorted(called.items()) if function not in declared)]) + "\n"


def one_of(name, kind, arguments, cases):
    """A device function that picks one LLVM intrinsic by the number %mode.
    LLVM keeps only the picked one, because Numba gives a constant."""
    typed = ", ".join(arguments)
    text = [f"define linkonce_odr {kind} @{name}({typed}) convergent alwaysinline {{",
            f"  switch i32 %mode, label %case0 [{' '.join(f'i32 {n}, label %case{n}' for n in range(1, len(cases)))}]"]
    for n, case in enumerate(cases):
        text += [f"case{n}:", case]
    return "\n".join([*text, "}"])


def pair(call, result, flag):
    return (f"  {call}\n  %a{result[-1]} = insertvalue {{ i32, i1 }} undef, i32 {result}, 0\n"
            f"  %b{result[-1]} = insertvalue {{ i32, i1 }} %a{result[-1]}, i1 {flag}, 1\n  ret {{ i32, i1 }} %b{result[-1]}")


# Numba calls these four by the names that NVIDIA's compiler gives them. LLVM
# has the same instructions under names of its own.
WARP_FUNCTIONS = {
    "llvm.nvvm.shfl.sync.i32": ("warp_shuffle", one_of(
        "warp_shuffle", "{ i32, i1 }", ["i32 %mask", "i32 %mode", "i32 %value", "i32 %lane", "i32 %clamp"],
        [f"  %r{n} = call {{ i32, i1 }} @llvm.nvvm.shfl.sync.{kind}.i32p(i32 %mask, i32 %value, i32 %lane, i32 %clamp)\n"
         f"  ret {{ i32, i1 }} %r{n}" for n, kind in enumerate(("idx", "up", "down", "bfly"))]),
        [f"declare {{ i32, i1 }} @llvm.nvvm.shfl.sync.{kind}.i32p(i32, i32, i32, i32)" for kind in ("idx", "up", "down", "bfly")]),
    "llvm.nvvm.vote.sync": ("warp_vote", one_of(
        "warp_vote", "{ i32, i1 }", ["i32 %mask", "i32 %mode", "i1 %test"],
        [pair(f"%r{n} = call i1 @llvm.nvvm.vote.{kind}.sync(i32 %mask, i1 %test)\n  %z{n} = zext i1 %r{n} to i32", f"%z{n}", f"%r{n}")
         for n, kind in enumerate(("all", "any", "uni"))]
        + [pair("%r3 = call i32 @llvm.nvvm.vote.ballot.sync(i32 %mask, i1 %test)\n  %t3 = icmp ne i32 %r3, 0", "%r3", "%t3")]),
        [f"declare i1 @llvm.nvvm.vote.{kind}.sync(i32, i1)" for kind in ("all", "any", "uni")]
        + ["declare i32 @llvm.nvvm.vote.ballot.sync(i32, i1)"]),
}


def warp_functions(ir_text):
    ir_text = re.sub(r'@"?llvm\.nvvm\.match\.all\.sync\.i(32|64)"?\(', r"@llvm.nvvm.match.all.sync.i\1p(", ir_text)
    for name, (own, definition, declarations) in WARP_FUNCTIONS.items():
        if f'@"{name}"' in ir_text:
            ir_text = re.sub(rf'^declare [^@\n]*@"{re.escape(name)}"\(.*$', "", ir_text, flags=re.M).replace(f'@"{name}"', f"@{own}")
            ir_text += "\n" + definition + "\n" + "\n".join(declarations) + "\n"
    return ir_text


EXTERN = re.compile(r"^\s*\.extern\s+\.func\s+(?:\([^)]*\)\s*)?([\w$.]+)", re.M)
SIMULATOR_FUNCTIONS = {"vprintf", "cudaCGGetIntrinsicHandle", "cudaCGSynchronize"}


def known_functions(ptx):
    """A call to a function that nobody defines would stop the simulator."""
    for name in EXTERN.findall(ptx):
        if name not in SIMULATOR_FUNCTIONS and not re.search(
                rf"^\s*(?:\.visible\s+|\.weak\s+)?\.func\s+(?:\([^)]*\)\s*)?{re.escape(name)}\b", ptx, re.M):
            raise not_on_model(f"The kernel calls {name}, a function from a library that is not here.")
    return ptx


# The instruction forms whose results are checked: tests/instructions runs them
# on the simulator and compares the numbers with the rules of the PTX ISA
# manual 9.5. (testp never runs: float_tests replaces it.) Any other form stops
# the program: a wrong number that nobody notices would be worse.
INSTRUCTION_FORMS = r"""
(add|sub)(\.rn)?\.([su](16|32|64)|f(16|32|64))
(add\.cc|addc(\.cc)?|sub\.cc|subc(\.cc)?)\.[su](32|64)
mul\.(lo|hi)\.[su](16|32|64)
(mul|mad)\.wide\.[su](16|32)
mul(\.rn)?\.f(16|32|64)
mad\.(lo\.[su](16|32|64)|hi\.[su](32|64)|rn\.f32)
fma\.rn\.f(16|32|64)
(div|rem)\.[su](16|32|64)
(div|rcp|sqrt)\.rn\.f(32|64)
div\.(approx|full)(\.ftz)?\.f32
(rcp|sqrt|rsqrt|sin|cos|lg2|ex2)\.approx(\.ftz)?\.f32
rsqrt\.approx\.f64
(abs|neg)\.(s16|s32|s64|f16|f32|f64)
(min|max)\.([su](16|32|64)|f(16|32|64))
(and|or|xor|not)\.(b16|b32|b64|pred)
(cnot|shl)\.b(16|32|64)
shr\.[su](16|32|64)
shf\.[lr]\.(wrap|clamp)\.b32
(popc|clz|brev|bfi)\.b(32|64)
(bfe|bfind|sad)\.[su](32|64)
prmt\.b32
copysign\.f(32|64)
testp\.(infinite|finite|number|notanumber)\.f(32|64)
setp\.(eq|ne)\.b(16|32|64)
setp\.(eq|ne|lt|le|gt|ge)\.[su](16|32|64)
setp\.(lo|ls|hi|hs)\.u(16|32|64)
setp\.((eq|ne|lt|le|gt|ge)u?|num|nan)\.f(16|32|64)
selp\.([bsu](16|32|64)|f(32|64))
cvt(\.sat)?\.[su](8|16|32|64)\.[su](8|16|32|64)
cvt\.(rni|rzi|rmi|rpi)\.([su](8|16|32|64)\.f(16|32|64)|f16\.f16|f32\.f32|f64\.f64)
cvt\.(f64\.f32|f32\.f16|f64\.f16|rn\.f32\.f64|rn\.f16\.f(32|64)|rn\.f(16|32|64)\.[su](8|16|32|64))
(ld|st)(\.(volatile|nc|relaxed|acquire|release|seq_cst|gpu|sys|cta|global|shared|local|param|const))*(\.v[24])?\.[bsuf](8|16|32|64)
atom(\.(relaxed|acquire|release|acq_rel|gpu|sys|cta|global|shared))*\.(add\.(s32|u32|u64|f(32|64))|(and|or|xor|exch|cas)\.b(32|64)|(min|max)\.[su](32|64))
(bra|call|ret)(\.uni)?|exit|nop|bar\.sync|bar\.warp\.sync|membar\.(cta|gl|sys)|fence\.[\w.]+
(mov|cvta|mma)\.[\w.]+
shfl\.sync\.(idx|up|down|bfly)\.b32|vote\.sync\.((all|any|uni)\.pred|ballot\.b32)|match\.(any|all)\.sync\.b(32|64)
activemask\.b32|nanosleep\.u32
"""
INSTRUCTION_FORM = re.compile("|".join(INSTRUCTION_FORMS.split()))
OPCODE = re.compile(r"\s*(?:\{\s*)?(?:@!?%\w+\s+)?([a-z][\w.]*)(?=[\s;(]|$)")


def tested_instructions(ptx):
    for opcode in dict.fromkeys(match[1] for line in ptx.splitlines() for part in line.split(";")
                                if (match := OPCODE.match(part))):
        if INSTRUCTION_FORM.fullmatch(opcode):
            continue
        if opcode.startswith("bar.red"):
            name = next((name for name in ("and", "or") if f".{name}." in opcode), "count")
            raise not_on_model(f"The kernel uses cuda.syncthreads_{name}, which the model GPU does not support.",
                               "Write each thread's value to a shared array, call cuda.syncthreads(), and read them there.")
        raise not_on_model(f"The kernel needs the GPU instruction {opcode}, and nobody has checked yet that the "
                           "model GPU gives the right result for this instruction.")
    return ptx


def get_asm_str(self, cc=None):
    cc = self._ensure_cc(cc)
    if cc not in self._ptx_cache:
        ptx = _backend(warp_functions(half_functions(nvvm_replace(str(linked_module(list(self.modules)))))))
        self._ptx_cache[cc] = float_tests(scalar_stores(single_exit(tested_instructions(known_functions(
            debug_sections(ptx))))))
        if RUN is not None:
            RUN.ptx.append(self._ptx_cache[cc])
    return self._ptx_cache[cc]


def get_cubin(self, cc=None):
    # GPGPU-Sim's cuModuleLoadData takes PTX text: no cubin, no linker.
    return self.get_asm_str(cc).encode() + b"\0"


codegen.CUDACodeLibrary.get_asm_str = get_asm_str
codegen.CUDACodeLibrary.get_cubin = get_cubin


# ------------------------------------------------------- run observations

MAX_BLOCK_THREADS = 1024
MAX_LAUNCH_THREADS = 1 << 20
RUN = None   # the observations of the current run

# simulated-gpu.so places device d's memory at HEAP_START + d * HEAP_SPAN.
HEAP_START = 0xC0000000
HEAP_SPAN = 0x20000000


def pointer_device(pointer):
    """The device whose memory holds an address, or None: managed memory is at a host address."""
    return (int(pointer) - HEAP_START) // HEAP_SPAN if int(pointer) >= HEAP_START else None


class Run:
    """Launch records, PTX and execution-trace events for one program run."""

    def __init__(self, events, visible, transport, driver_version, counts=False, cycles=False):
        self.events = events
        self.counts = counts       # count idle threads and memory requests of each launch
        self.cycles = cycles       # run each launch in the timing model of the model GPU
        self.cycles_stopped = False  # "limit": a launch ran past CYCLE_LIMIT; "model": the model stopped it
        self.filename = "main.py"  # the program's file, as .file in the PTX names it
        self.source = ""         # the program, while its kernels compile with line information
        self.transport = transport   # peer-link model for two-device runs
        self.visible = visible
        self.driver_version = driver_version
        self.device_launches = [0] * len(visible)
        self.buffers = {}          # device pointer -> buffer id
        self.arguments = None      # (kernel, arguments, arrays before the launch)
        self.sizes = {}            # device pointer -> bytes that the program asked for
        self.next_buffer = 0
        self.compiles = 0
        self.launches = []
        self.launched_kernels = set()
        self.ptx = []
        self.kernel = None         # (compile id, grid, block) of the launch in progress
        self.compile_depth = 0
        self.unbound = []          # kernels compiled but not yet loaded
        self.requesting = False    # inside to_device or device_array
        self.copies = {}           # (from, to) -> [copies, bytes, from pageable memory]: copyReport
        self.log = None            # timeline.Log with timeline: true
        self.launch_buffers = None  # while a launch prepares: buffers that its arguments use
        self.launch_op = None      # the log's index of the launch in progress
        self.reads = []            # diskReport: each read from the simulated disk
        self.managed = {}          # managed block's address -> ManagedPages, for the timeline

    def line(self):
        """The line of the program that made the call in progress."""
        frame = sys._getframe(1)
        while frame is not None and frame.f_code.co_filename != self.filename:
            frame = frame.f_back
        return frame.f_lineno if frame is not None else 0


    def count_copy(self, direction, nbytes, device_address, host_address, stream, blocking):
        """One copy between the CPU and a GPU: for copyReport, and for the timeline."""
        if not nbytes:
            return
        gpu = self.visible.index(pointer_device(device_address)) if pointer_device(device_address) in self.visible else 0
        key = ("cpu", gpu) if direction == "in" else (gpu, "cpu")
        pinned = page_locked(host_address, nbytes)
        entry = self.copies.setdefault(key, [0, 0, 0])
        entry[0] += 1
        entry[1] += int(nbytes)
        entry[2] += not pinned
        # The bytes it uses: pieces of one array that do not overlap are separate.
        place = (int(device_address), int(device_address) + int(nbytes))
        if self.launch_buffers is not None:
            self.launch_buffers.add(place)
        if self.log is not None:
            host = (int(host_address), int(host_address) + int(nbytes)) if pinned else None
            self.log.copy(direction, nbytes, stream, pinned, blocking, place, self.line(), host)

    def mark(self, kind, **fields):
        if self.events is not None:
            self.events.mark(kind, json.dumps(fields))

    def span(self, kind, call, fields):
        """Time call() as one trace span; fields may be a function of its result."""
        if self.events is None:
            return call()
        start, outcome = self.events.now(), "failed"
        result = None
        try:
            result = call()
            outcome = "ok"
            return result
        finally:
            values = fields(result) if callable(fields) else fields
            self.events.span(kind, start, json.dumps(values), outcome)

    def buffer(self, pointer):
        return self.buffers.get(int(pointer), 0)


class ManagedPages:
    """Where the timeline's model keeps each page (timeline.PAGE) of one managed block. The model sees the CPU
    write a page when its bytes changed since the GPU last had them, and assumes that the CPU reads the pages
    that a kernel wrote once it has waited for that kernel. It cannot see the CPU read a page, or write the same
    bytes."""
    UNTOUCHED, CPU, GPU = 0, 1, 2

    def __init__(self, address, size):
        self.address, self.size = address, size
        count = -(-size // timeline.PAGE)
        self.home = np.zeros(count, np.int8)
        self.writers = [0] * count   # per page, the timeline ops of the kernels that wrote it, as a bit set
        self.seen = np.zeros(size, np.uint8)     # the bytes as the GPU last had them
        self.before = None

    def now(self):
        return np.ctypeslib.as_array((ctypes.c_ubyte * self.size).from_address(self.address)).copy()

    def changed(self, a, b):
        """The pages in which two copies of the block differ."""
        pad = len(self.home) * timeline.PAGE - self.size
        diff = np.concatenate([a != b, np.zeros(pad, bool)])
        return diff.reshape(len(self.home), timeline.PAGE).any(axis=1)

    def pages(self, mask):
        """(pages, bytes) of a set of pages; the last page holds only the block's own bytes."""
        count = int(mask.sum())
        nbytes = count * timeline.PAGE - (timeline.PAGE * len(self.home) - self.size if mask[-1] else 0)
        return count, nbytes


def pages_in(run, buffers, stream, line):
    """Before a kernel: pages that the CPU wrote come to the CPU first, if they were on the GPU; then the pages
    of the managed arrays that the kernel gets move to the GPU, if they are on the CPU."""
    out = into = (0, 0)
    for block in run.managed.values():
        now = block.now()
        wrote = block.changed(now, block.seen)
        back = wrote & (block.home == block.GPU)
        out = (out[0] + block.pages(back)[0], out[1] + block.pages(back)[1]) if back.any() else out
        block.home[wrote] = block.CPU
        for page in np.flatnonzero(wrote):
            block.writers[page] = 0   # the CPU's bytes replace what the kernels wrote
        block.seen, block.before = now, now
        used = np.zeros(len(block.home), bool)
        for low, high in buffers:
            low, high = max(low, block.address), min(high, block.address + block.size)
            if low < high:
                used[(low - block.address) // timeline.PAGE:(high - block.address - 1) // timeline.PAGE + 1] = True
        moving = used & (block.home == block.CPU)
        if moving.any():
            into = (into[0] + block.pages(moving)[0], into[1] + block.pages(moving)[1])
        block.home[used] = block.GPU
    if out[0]:
        run.log.migrate("out", out[0], out[1], 0, line)
    if into[0]:
        run.log.migrate("in", into[0], into[1], stream, line)


def pages_written(run, kernel):
    """After a kernel, the timeline's op `kernel`: the pages it changed."""
    for block in run.managed.values():
        now = block.now()
        if kernel is not None:
            for page in np.flatnonzero(block.changed(now, block.before)):
                block.writers[page] |= 1 << kernel
        block.seen = now


def pages_out(run, line):
    """After the CPU waited: the pages written by kernels that it has now waited for move to the CPU, which
    reads them. Pages of kernels that may still run stay on the GPU."""
    count = nbytes = 0
    for block in run.managed.values():
        # A page moves back once the CPU has waited for every kernel that wrote it.
        done = np.array([bool(w) and not w & ~run.log.order.host for w in block.writers], bool)
        back = done & (block.home == block.GPU)
        if back.any():
            pages, size = block.pages(back)
            count, nbytes = count + pages, nbytes + size
        block.home[back] = block.CPU
        for page in np.flatnonzero(done):
            block.writers[page] = 0
    if count:
        run.log.migrate("out", count, nbytes, 0, line)


def device_pointer(value):
    return value.value if isinstance(value, ctypes._SimpleCData) else int(value)


# A guard band follows every array: GUARD_BYTES bytes that no kernel may
# change. A real GPU does not report a write past the end of an array, and the
# program can go on with damaged data. Here the run stops and names the array.
# Not noticed: a write more than GUARD_BYTES past the end, a write before the
# start, a write inside another array, a write that puts the same bytes there,
# any read, and every write outside a shared or local array of a kernel.
#
# 256 bytes: the driver gives out memory in units of 256 bytes, so a shorter
# band saves no memory behind an array of whole units. One warp, 32 threads
# that each write an 8-byte number, also fills it.
# The bytes differ from each other, so a kernel that writes one number again
# and again cannot match them. They go from 129 to 254 in steps of 37, so that
# they are not 0, 1, -1, text, small numbers or a sequence like 5, 6, 7.
GUARD_BYTES = 256
GUARD = bytes(129 + 37 * i % 126 for i in range(GUARD_BYTES))
UNTRACED = {}   # driver functions by Numba's name, without the trace


def set_guard(pointer, size):
    driver.driver.cuMemcpyHtoD   # Numba binds a driver function at its first use
    UNTRACED["cuMemcpyHtoD"](pointer + size, GUARD, GUARD_BYTES)


def check_guards():
    """After a launch: stop when the kernel wrote just past the end of an array."""
    driver.driver.cuMemcpyDtoH
    band = (ctypes.c_ubyte * GUARD_BYTES)()
    for pointer, size in RUN.sizes.items():
        UNTRACED["cuMemcpyDtoH"](band, pointer + size, GUARD_BYTES)
        if bytes(band) != GUARD:
            first = next(i for i, value in enumerate(band) if value != GUARD[i])
            set_guard(pointer, size)
            raise IndexError(past_the_end(pointer, size, first))


def past_the_end(pointer, size, first):
    kernel, args, before = RUN.arguments
    copies = iter([address for address in RUN.sizes if address not in before])   # NumPy arguments, in order
    array, where = "an array", f"The array has {size:,} bytes. "
    for name, arg in zip(kernel.py_func.__code__.co_varnames, args):
        if devicearray.is_cuda_ndarray(arg):
            start = arg.device_ctypes_pointer.value or 0
        elif isinstance(arg, np.ndarray) and arg.nbytes:
            start = next(copies, 0)
        else:
            continue
        if pointer <= start < pointer + size:
            count, place = size // arg.dtype.itemsize, (size + first) // arg.dtype.itemsize
            array = f"the array {name}" if arg.nbytes == size else f"the array that {name} is a part of"
            flat = "" if arg.ndim == 1 else ", counted row by row"
            where = (f"The array has {count:,} elements, so the last index is {count - 1:,}. "
                     f"The kernel wrote at index {place:,}{flat}. ")
            break
    return (f"The kernel {kernel.py_func.__name__} wrote past the end of {array}. {where}"
            "A real GPU usually gives no message here: the write can damage other data. "
            "Check the index before you write, for example with: if i < out.size")


PAGE_LOCKED = {}   # host address -> bytes: memory the driver allocated page-locked, or registered


def page_locked(address, nbytes):
    address = int(address or 0)
    return any(base <= address and address + nbytes <= base + size for base, size in PAGE_LOCKED.items())


CU_STREAM_LEGACY = 1   # the handle of cuda.legacy_default_stream(): the same stream as 0


def handle(value):
    """A stream's or an event's handle as a number; 0 for the default stream."""
    if value is None:
        return 0
    number = int(value.value or 0) if isinstance(value, ctypes._SimpleCData) else int(value)
    return 0 if number == CU_STREAM_LEGACY else number


def observe(name, call):
    """Wrap one driver function so the run's trace shows the simulator call."""
    def report_driver_version(pointer):
        if RUN is None or RUN.driver_version is None:
            return call(pointer)
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = RUN.driver_version

    def alloc(pointer, size, *flags):
        if RUN is None:
            return call(pointer, size, *flags)
        buffer = RUN.next_buffer
        result = RUN.span("allocateSim", lambda: call(pointer, size + GUARD_BYTES, *flags),
                          {"buffer": buffer, "bytes": size})
        RUN.next_buffer += 1
        address = device_pointer(pointer._obj)
        RUN.buffers[address] = buffer
        RUN.sizes[address] = size
        set_guard(address, size)
        if flags and size and RUN.log is not None:   # cuMemAllocManaged, with the timeline on
            RUN.managed[address] = ManagedPages(address, size)
        return result

    def free(pointer):
        result = call(pointer)
        if RUN is not None:
            RUN.buffers.pop(device_pointer(pointer), None)
            RUN.sizes.pop(device_pointer(pointer), None)
            RUN.managed.pop(device_pointer(pointer), None)
        return result

    def upload(target, source, size, *stream):
        if RUN is None:
            return call(target, source, size, *stream)
        result = RUN.span("uploadSim", lambda: call(target, source, size, *stream),
                          {"buffer": RUN.buffer(device_pointer(target)), "bytes": size})
        RUN.count_copy("in", size, device_pointer(target), device_pointer(source),
                       handle(stream[0]) if stream else 0, blocking=not stream)
        return result

    def download(target, source, size, *stream):
        if RUN is None:
            return call(target, source, size, *stream)
        result = RUN.span("downloadSim", lambda: call(target, source, size, *stream),
                          {"buffer": RUN.buffer(device_pointer(source)), "bytes": size})
        RUN.count_copy("out", size, device_pointer(source), device_pointer(target),
                       handle(stream[0]) if stream else 0, blocking=not stream)
        return result

    def host_alloc(pointer, size, *flags):
        result = call(pointer, size, *flags)
        PAGE_LOCKED[device_pointer(pointer._obj)] = int(size)
        return result

    def host_register(pointer, size, *flags):
        result = call(pointer, size, *flags)
        PAGE_LOCKED[device_pointer(pointer)] = int(size)
        return result

    def host_free(pointer):
        result = call(pointer)
        PAGE_LOCKED.pop(device_pointer(pointer), None)
        return result

    def logged(record):
        """A stream or event call, which only the timeline needs."""
        def wrapped(*args):
            result = call(*args)
            if RUN is not None and RUN.log is not None:
                record(RUN.log, RUN.line(), *args)
            return result
        return wrapped

    def elapsed(pointer, start, end):
        result = call(pointer, start, end)
        if RUN is not None and RUN.log is not None:
            ms = timeline.elapsed_ms(RUN.log, MODEL, handle(start), handle(end))
            if ms is not None:
                pointer._obj.value = ms
        return result

    def launch(*args):
        if RUN is None or RUN.kernel is None:
            return call(*args)
        compile_id, grid, block = RUN.kernel
        if RUN.log is not None:
            kernel = RUN.arguments[0] if RUN.arguments else None
            buffers = set(RUN.launch_buffers or ())
            for value in (RUN.arguments[1] if RUN.arguments else ()):
                if devicearray.is_cuda_ndarray(value) and value.device_ctypes_pointer.value:
                    low = value.device_ctypes_pointer.value
                    buffers.add((low, low + max(1, value.nbytes)))
            if RUN.managed:
                pages_in(RUN, buffers, handle(args[8]), RUN.line())
            RUN.launch_op = RUN.log.kernel(kernel.py_func.__name__ if kernel else "kernel", handle(args[8]),
                                           buffers, RUN.line())
        try:
            result = RUN.span("launch", lambda: call(*args),
                              {"compileId": compile_id, "launch": len(RUN.launches) + 1,
                               "grid": list(grid), "block": list(block)})
        except driver.CudaAPIError as error:
            if error.code != SPLIT_WARP:
                raise
            raise not_on_model("Threads of one warp come on different paths of the program to a function where they "
                               "wait for each other, such as cuda.syncwarp(), and the model GPU cannot do that.",
                               "Call the function outside the if or the loop, where all threads of the warp come, "
                               "or give it a mask of only the threads that come together.") from None
        check_guards()
        if RUN.log is not None and RUN.managed:
            pages_written(RUN, RUN.launch_op)
        return result

    def synced(record):
        """A wait of the CPU: after it, the CPU reads the pages that kernels wrote."""
        def wrapped(*args):
            result = call(*args)
            if RUN is not None and RUN.log is not None:
                line = RUN.line()
                record(RUN.log, line, *args)
                if RUN.managed:
                    pages_out(RUN, line)
            return result
        return wrapped

    def enable_peer(*args):
        global _peer_enabled
        result = call(*args)  # raises if the driver refuses
        _peer_enabled = True
        return result

    def peer_copy(target, source, size, *stream):
        result = call(target, source, size, *stream)
        if RUN is not None and RUN.transport is not None and size:
            to, source_device = pointer_device(device_pointer(target)), pointer_device(device_pointer(source))
            if to != source_device and None not in (to, source_device):
                RUN.transport.record(RUN.visible.index(source_device), RUN.visible.index(to), size)
        return result

    return {"cuDriverGetVersion": report_driver_version,
            "cuMemAlloc_v2": alloc, "cuMemAlloc": alloc, "cuMemAllocManaged": alloc,
            "cuCtxEnablePeerAccess": enable_peer,
            "cuMemcpyDtoD_v2": peer_copy, "cuMemcpyDtoD": peer_copy,
            "cuMemcpyDtoDAsync_v2": peer_copy, "cuMemcpyDtoDAsync": peer_copy,
            "cuMemcpyHtoD_v2": upload, "cuMemcpyHtoD": upload,
            "cuMemcpyDtoH_v2": download, "cuMemcpyDtoH": download,
            "cuMemcpyHtoDAsync_v2": upload, "cuMemcpyHtoDAsync": upload,
            "cuMemcpyDtoHAsync_v2": download, "cuMemcpyDtoHAsync": download,
            "cuMemHostAlloc": host_alloc, "cuMemAllocHost_v2": host_alloc, "cuMemAllocHost": host_alloc,
            "cuMemHostRegister_v2": host_register, "cuMemHostRegister": host_register,
            "cuMemFreeHost": host_free, "cuMemHostUnregister": host_free,
            "cuEventRecord": logged(lambda log, line, event, stream: log.record(handle(event), handle(stream), line)),
            "cuStreamWaitEvent": logged(lambda log, line, stream, event, flags: log.wait(handle(stream), handle(event), line)),
            "cuStreamSynchronize": synced(lambda log, line, stream: log.sync(line, stream=handle(stream))),
            "cuEventSynchronize": synced(lambda log, line, event: log.sync(line, event=handle(event))),
            "cuCtxSynchronize": synced(lambda log, line: log.sync(line)),
            "cuEventElapsedTime": elapsed,
            "cuMemFree_v2": free, "cuMemFree": free,
            "cuLaunchKernel": launch, "cuLaunchCooperativeKernel": launch}.get(name, call)


# Driver errors a learner can cause, and what to change.
PEER_HINTS = {
    720: "A grid that synchronises (cuda.cg.this_grid().sync()) runs all its blocks at once; "
         "the simulator holds at most 80 (max_cooperative_grid_blocks). Launch fewer blocks.",
    217: "Peer access is unavailable in this direction.",
    704: "Peer access is already enabled.",
    705: "Enable peer access from the destination to the source before copying.",
}
SPLIT_WARP = 801   # what launch in driver.cc returns for it, and for nothing else that Numba asks


def explained(function):
    def call(*args):
        try:
            return function(*args)
        except driver.CudaAPIError as error:
            hint = PEER_HINTS.get(error.code)
            if hint is None:
                raise
            raise driver.CudaAPIError(error.code, f"{error.msg}. {hint}") from None
    return call


WORDS = {"HtoD": "HostToDevice", "DtoH": "DeviceToHost", "DtoD": "DeviceToDevice", "D8": "Bytes"}


def own_name(name):
    """The name that our driver layer gives to the function that Numba calls
    by this name: cuMemcpyHtoD_v2 is gpu_memcpy_host_to_device_v2."""
    for short, long in WORDS.items():
        name = name.replace(short, long)
    return "gpu_" + re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name[2:]).lower()


class OwnNames:
    """The loaded driver layer, asked for its functions by Numba's names."""

    def __init__(self, library):
        self.library = library

    def __getattr__(self, name):
        return getattr(self.library, own_name(name) if name.startswith("cu") else name)


driver.driver.lib = OwnNames(driver.driver.lib)

wrap_driver_function = driver.Driver._ctypes_wrap_fn


def observed_driver_function(self, fname, libfn=None):
    # Numba caches the function it wraps on the driver object; cache ours.
    call = explained(wrap_driver_function(self, fname, libfn))
    UNTRACED[fname.removesuffix("_v2")] = call
    function = observe(fname, call)
    setattr(self, fname, function)
    return function


driver.Driver._ctypes_wrap_fn = observed_driver_function

compile_kernel = dispatcher.CUDADispatcher.compile
bind_kernel = dispatcher._Kernel.bind


def deferred_bind(self):
    """Numba loads a kernel's module as it compiles it; the trace shows the
    compile and the module load as separate steps."""
    if RUN is not None and RUN.compile_depth:
        RUN.unbound.append(self)
    else:
        bind_kernel(self)


def observed_compile(self, sig):
    """Trace each kernel compiled in this run. Device functions compile inside it."""
    if RUN is not None and RUN.counts and not RUN.compile_depth:
        # The counts name the program's lines; .loc in the PTX leads to them.
        # Numba finds a kernel's first line through its source: without it the
        # lines are wrong, and Numba warns on the console. Error messages keep
        # their usual form, so the source is known only while kernels compile.
        self.targetoptions["lineinfo"] = True
        linecache.cache[RUN.filename] = (len(RUN.source), None, RUN.source.splitlines(keepends=True), RUN.filename)
        try:
            return observed_compile_inner(self, sig)
        finally:
            linecache.cache.pop(RUN.filename, None)
    return observed_compile_inner(self, sig)


def observed_compile_inner(self, sig):
    if RUN is None or RUN.compile_depth or RUN.events is None:
        return compile_kernel(self, sig)
    before, compile_id = len(self.overloads), RUN.compiles + 1
    start, compiled, outcome = RUN.events.now(), False, "failed"
    RUN.compile_depth += 1
    try:
        kernel = compile_kernel(self, sig)
        compiled = len(self.overloads) != before
        if compiled:
            kernel._lab_compile_id = compile_id
        outcome = "ok"
    except Exception:
        compiled = True   # a failed compile is part of the run
        raise
    finally:
        RUN.compile_depth -= 1
        if compiled:
            RUN.compiles = compile_id
            RUN.events.span("compile", start, json.dumps({"compileId": compile_id}), outcome)
    while RUN.unbound:
        RUN.span("load", lambda: bind_kernel(RUN.unbound.pop(0)), {"compileId": compile_id})
    return kernel


dispatcher._Kernel.bind = deferred_bind

COOPERATIVE_BLOCKS = 80   # blocks GPGPU-Sim keeps resident in a cooperative launch
cooperative_blocks = dispatcher._Kernel.max_cooperative_grid_blocks
dispatcher._Kernel.max_cooperative_grid_blocks = lambda self, blockdim, dynsmemsize=0: min(
    COOPERATIVE_BLOCKS, cooperative_blocks(self, blockdim, dynsmemsize))
dispatcher.CUDADispatcher.compile = observed_compile

launch_raw = dispatcher._Kernel.launch


def launch_kernel(self, args, griddim, blockdim, stream, sharedmem):
    """Launch, then show what the kernel printed. GPGPU-Sim buffers device
    printf output; it goes to the program's console like CUDA's does."""
    try:
        if RUN is not None:
            RUN.arguments = (self, args, set(RUN.sizes))
            RUN.launch_buffers = set()
        return launch_raw(self, args, griddim, blockdim, stream, sharedmem)
    finally:
        if RUN is not None:
            RUN.launch_buffers = None
        take = driver.driver.lib.gpgpusim_printf_take
        take.restype = ctypes.c_char_p
        text = take()
        if text:
            sys.stdout.write(text.decode("utf-8", "replace"))


def observed_launch(self, args, griddim, blockdim, stream=0, sharedmem=0):
    grid, block = tuple(griddim), tuple(blockdim)
    block_threads = block[0] * block[1] * block[2]
    if block_threads > MAX_BLOCK_THREADS or block_threads * grid[0] * grid[1] * grid[2] > MAX_LAUNCH_THREADS:
        raise ValueError("Launch up to 1,024 threads per block and 1,048,576 threads per browser launch.")
    if RUN is None:
        return launch_kernel(self, args, griddim, blockdim, stream, sharedmem)
    device = cuda.get_current_device().id
    if any(
            devicearray.is_cuda_ndarray(arg) and arg.device_ctypes_pointer.value
            and pointer_device(arg.device_ctypes_pointer.value) not in (None, RUN.visible[device]) for arg in args):
        raise ValueError("Kernel arguments must belong to the selected device. "
                         "Copy data into an array on that device before launching.")
    compile_id = getattr(self, "_lab_compile_id", None) or RUN.compiles
    if id(self) in RUN.launched_kernels:
        RUN.mark("compileReuse", compileId=compile_id)
    RUN.kernel = (compile_id, grid, block)
    taken, timed = [], []
    try:
        result = launch_kernel(self, args, griddim, blockdim, stream, sharedmem)
    finally:
        RUN.kernel = None
        if RUN.counts:
            taken = counts_take()   # also after a failed launch, so that the next one starts empty
        if RUN.cycles:
            timed = timing_take()
            for launch in timed:
                if not launch["finished"]:
                    RUN.cycles_stopped = "limit" if launch["stopped"] else "model"
    RUN.launched_kernels.add(id(self))
    RUN.device_launches[device] += 1
    record = {"ordinal": len(RUN.launches) + 1, "kernel": self.py_func.__name__,
              "grid": list(grid), "block": list(block),
              "totalThreads": block_threads * grid[0] * grid[1] * grid[2]}
    if RUN.counts:
        if record["ordinal"] <= MAX_COUNTED_LAUNCHES and len(taken) == 1:
            record["counts"] = line_counts(taken[0], self._codelibrary.get_asm_str())
    if RUN.cycles and record["ordinal"] <= MAX_COUNTED_LAUNCHES and len(timed) == 1:
        record["cycles"] = launch_cycles(timed[0])
    if RUN.log is not None and RUN.launch_op is not None:
        if len(timed) == 1:
            RUN.log.ops[RUN.launch_op]["cycles"] = timed[0].get("cycles")
        RUN.launch_op = None
    RUN.launches.append(record)
    return result


CYCLE_LIMIT = 500_000   # cycles of one timed launch; past them the simulator must start again


def timing_mode(mode, limit=0):
    driver.driver.lib.gpgpusim_timing_mode(ctypes.c_int(mode), ctypes.c_uint(limit))


def timing_take():
    take = driver.driver.lib.gpgpusim_timing_take
    take.restype = ctypes.c_char_p
    return json.loads(take().decode("utf-8", "replace"))


def launch_cycles(launch):
    """A timed launch as the page sees it (INTERFACE.md, "Cycles")."""
    return {"version": 1, "cycles": launch["cycles"], "threadInstructions": launch["threadInstructions"],
            "registers": launch["registers"], "blocksPerSM": launch["blocksPerSM"], "sms": launch["sms"],
            "blockCount": launch["blockCount"],
            "blocks": [{"block": b, "sm": sm, "start": start, "end": end} for b, sm, start, end in launch["blocks"]],
            "warps": launch["warps"][:MAX_COUNTED_WARPS],
            "timeline": launch["timeline"], "caches": launch["caches"]}


MAX_COUNTED_LAUNCHES = 64   # later launches of a run carry no counts
MAX_COUNTED_WARPS = 64      # the simulator keeps the counts of each warp for the first 64
LOC = re.compile(r"^\s*\.loc\s+(\d+)\s+(\d+)\b")
FILE = re.compile(r'^\s*\.file\s+(\d+)\s+"([^"]*)"')


def counts_mode(mode):
    driver.driver.lib.gpgpusim_counts_mode(ctypes.c_int(mode))


def counts_take():
    take = driver.driver.lib.gpgpusim_counts_take
    take.restype = ctypes.c_char_p
    return json.loads(take().decode("utf-8", "replace"))


def python_lines(ptx, filename):
    """For each PTX line (counted from 1), the line of the program that it
    came from, or None. A .loc before an instruction names the line."""
    # LLVM writes the .file lines at the end, after the .loc lines that use them.
    files = {found[1]: found[2] for found in map(FILE.match, ptx.splitlines()) if found}
    where, line = [None], None
    for text in ptx.splitlines():
        found = LOC.match(text)
        if found:
            name = files.get(found[1], "")
            line = int(found[2]) if Path(name).name == filename and int(found[2]) > 0 else None
        where.append(line)
    return where


def line_counts(launch, ptx):
    """The simulator's counts of one launch, added up for each line of the program."""
    where = python_lines(ptx, RUN.filename)
    text = ptx.splitlines()
    rows = {}

    def line_of(record):
        number = record.get("ptxLine", 0)
        if 0 < number <= len(text) and text[number - 1].split() == record.get("ptx", "").split():
            return where[number]
        return None   # not an instruction of the PTX that this run made

    lines, other = {}, [0] * 6
    for record in launch["instructions"]:
        line = line_of(record)
        rows[record["pc"]] = line
        values = [record[k] for k in ("steps", "active", "idle", "off", "pieces", "lines")]
        target = other if line is None else lines.setdefault(line, [0] * 6)
        for k, value in enumerate(values):
            target[k] += value
    keys = ("warpSteps", "active", "idle", "off", "requests", "cacheLines")
    warps = []
    for warp in launch["warps"][:MAX_COUNTED_WARPS]:
        each = {}
        for pc, values in warp["counts"].items():
            line = rows.get(int(pc))
            if line is None:
                continue
            target = each.setdefault(str(line), [0] * 6)
            for k, value in enumerate(values):
                target[k] += value
        warps.append({"warp": warp["warp"], "lines": each})
    return {"version": 1,
            "lines": [{"line": line, **dict(zip(keys, values))} for line, values in sorted(lines.items())],
            "other": dict(zip(keys, other)),
            "warps": warps}


dispatcher._Kernel.launch = observed_launch


def requested(kind, function, nbytes):
    """Mark the program's own transfer requests ahead of the simulator calls."""
    def request(*args, **kwargs):
        if RUN is None or RUN.requesting:
            return function(*args, **kwargs)
        RUN.mark(kind, buffer=len(RUN.buffers), bytes=nbytes(*args, **kwargs))
        RUN.requesting = True
        try:
            return function(*args, **kwargs)
        finally:
            RUN.requesting = False
    request.__name__, request.__doc__ = function.__name__, function.__doc__
    return request


def array_bytes(ary, *_args, **_kwargs):
    return int(np.asarray(ary).nbytes)


def allocation_bytes(shape, dtype=np.float64, *_args, **_kwargs):
    return int(np.prod(shape)) * np.dtype(dtype).itemsize


to_device = requested("toDevice", api.to_device, array_bytes)
device_array = requested("allocate", api.device_array, allocation_bytes)
for module in (api, cuda):
    module.to_device, module.device_array = to_device, device_array

copy_to_host = devicearray.DeviceNDArrayBase.copy_to_host
copy_to_device = devicearray.DeviceNDArrayBase.copy_to_device


def observed_copy_to_host(self, ary=None, stream=0):
    if RUN is not None:
        RUN.mark("readRequest", buffer=RUN.buffer(self.device_ctypes_pointer.value or 0),
                 bytes=int(self.nbytes))
    return copy_to_host(self, ary, stream)


def observed_copy_to_device(self, ary, stream=0):
    if RUN is not None and not RUN.requesting and not devicearray.is_cuda_ndarray(ary):
        RUN.mark("uploadRequest", buffer=RUN.buffer(self.device_ctypes_pointer.value or 0),
                 bytes=int(self.nbytes))
    return copy_to_device(self, ary, stream)


devicearray.DeviceNDArrayBase.copy_to_host = observed_copy_to_host
devicearray.DeviceNDArrayBase.copy_to_device = observed_copy_to_device

check_array_compatibility = devicearray.check_array_compatibility


def explained_compatibility(ary1, ary2):
    try:
        check_array_compatibility(ary1, ary2)
    except (TypeError, ValueError) as error:
        raise type(error)(f"{error}. Copy between arrays with matching shape and dtype.") from None


devicearray.check_array_compatibility = explained_compatibility

select_device = api.select_device


def checked_select_device(device_id):
    count = len(cuda.gpus)
    if type(device_id) is not int or not 0 <= device_id < count:
        if not count:
            raise ValueError("This run has no visible CUDA devices.")
        raise ValueError(f"Select a device in the range 0–{count - 1}.")
    return select_device(device_id)


checked_select_device.__doc__ = select_device.__doc__
api.select_device = cuda.select_device = checked_select_device


_visible_devices = (0,)
_device_uuids = ()
_peer_enabled = False
cuda_is_available = cuda.is_available


def configure_devices(visible, transport, uuids):
    """Apply an ordered visible-device list before the learner program runs."""
    global _visible_devices, _device_uuids, _peer_enabled
    # Each run is a fresh program: peer access an earlier run enabled must not
    # carry over, so a run after one that enabled it starts from new contexts.
    if visible != _visible_devices or uuids != _device_uuids or _peer_enabled:
        _peer_enabled = False
        cuda.close()
        driver.driver.devices.clear()
        devices._runtime.gpus.__dict__.pop("lst", None)
    if uuids != _device_uuids:
        set_uuid = driver.driver.lib.gpgpusim_set_device_uuid
        set_uuid.argtypes = (ctypes.c_int, ctypes.c_void_p)
        for slot, identity in enumerate(uuids):
            raw = bytes.fromhex(identity[4:].replace("-", ""))
            if set_uuid(slot, ctypes.create_string_buffer(raw)):
                raise ValueError("Unable to set the simulated device UUID.")
        _device_uuids = uuids
    links = 0
    if transport is not None and len(visible) == 2:
        for to, source in ((0, 1), (1, 0)):
            if transport.canAccess(to, source):
                links |= 1 << (to * 2 + source)
    configure = driver.driver.lib.gpgpusim_set_visible_devices
    configure.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint)
    first, second = (visible + (0, 1))[:2]
    if configure(len(visible), first, second, links):
        raise ValueError("Expected distinct simulated device indices 0 and 1.")
    _visible_devices = visible
    if visible:
        cuda.current_context()


def simulator_is_available():
    return bool(_visible_devices) and cuda_is_available()


cuda.is_available = simulator_is_available


# ------------------------------------------------------------- programs

CONSOLE_LIMIT = 16384

class Console(StringIO):
    truncated = False

    def write(self, text):
        remaining = max(0, CONSOLE_LIMIT - self.tell())
        self.truncated |= len(text) > remaining
        super().write(text[:remaining])
        return len(text)

    def result(self):
        return self.getvalue() + ("\n[Output truncated.]\n" if self.truncated else "")


UNTYPED_NAME = re.compile(r"Untyped global name '([^']+)'|NameError: name '([^']+)' is not defined")


def describe_error(error, filename):
    """The traceback through the learner's program, without the frames of
    Numba or this runtime."""
    frames = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename == filename]
    location = "".join(traceback.format_list(frames[-3:]))
    message = str(error).strip()
    hint = ""
    name = UNTYPED_NAME.search(message) if isinstance(error, errors.NumbaError) else None
    if name:
        hint = (f"\n'{name[1] or name[2]}' is not something a kernel can call. Use a supported CUDA, math, "
                "or Python built-in function in the kernel, or a @cuda.jit(device=True) function.")
    kind = type(error).__name__
    text = f"Traceback (most recent call last):\n{location}{kind}: {message}{hint}\n" if location else f"{kind}: {message}{hint}\n"
    return text[-4500:]


def release_memory():
    """Give the memory of a run's arrays back to the simulated GPU, before the next run.

    Numba frees GPU memory late: its memory manager keeps the frees in a queue of its own, and runs them
    only when there are more than 10 or they hold a fifth of the memory. The simulated GPU has 64 MiB,
    so the last frees of each run piled up from run to run, until a program that fits ran out of memory.
    The collector first frees arrays that a cycle of references holds, as a traceback can.

    A free that the driver refuses must not cost a run its result: it is not the program's error, and the
    memory stays allocated, so a later run that needs it fails with an out-of-memory error of its own."""
    gc.collect()
    for device in list(driver.driver.devices.values()):
        context = device.primary_context
        if context is not None:
            try:
                context.memory_manager.deallocations.clear()
            except driver.CudaAPIError as error:
                print(f"runtime: a free after the run failed: {error}", file=sys.__stderr__)


def run_program(source, filename, events=None, transport=None, visible_json=None, driver_version=None, inventory_json="[]",
                options_json="{}"):
    """Execute one program. Returns JSON with the console, launches and PTX.
    With a transport, the program runs on two simulated GPUs. options_json may
    ask for {"counts": true}: each launch then carries the counts of each line;
    or for {"cycles": true}: each launch runs in the timing model and carries its cycles."""
    global RUN
    console = Console()
    options = json.loads(options_json or "{}")
    visible = tuple(json.loads(visible_json)) if visible_json is not None else ((0,) if transport is None else (0, 1))
    configure_devices(visible, transport, tuple(json.loads(inventory_json)))
    RUN = Run(events, visible, transport, driver_version, counts=bool(options.get("counts")) and bool(visible),
              cycles=bool(options.get("cycles")) and bool(visible))
    RUN.filename = filename
    MODEL.reset()
    RUN.reads_cut = False
    release_memory()   # what the last run freed after it ended, as its result went
    shutil.rmtree(DISK, ignore_errors=True)
    os.makedirs(DISK)
    if options.get("timeline") and len(visible) == 1:
        RUN.log = timeline.Log()
    run = RUN
    if run.cycles:
        timing_mode(1, CYCLE_LIMIT)
        timing_take()   # nothing left from before
    if run.counts:
        counts_mode(1)
        counts_take()   # nothing left from before
        run.source = source
    scope = None
    try:
        tree = compile(source, filename, "exec")
        scope = {"__name__": "__main__", "__builtins__": builtins}
        try:
            with redirect_stdout(console), redirect_stderr(console):
                exec(tree, scope)
                if visible:
                    cuda.synchronize()
            result = {"stdout": console.result()}
        except Exception as error:
            result = {"stdout": console.result(), "error": describe_error(error, filename)}
    except SyntaxError:
        result = {"stdout": "", "error": traceback.format_exc(limit=0)[-4500:]}
    finally:
        if run.counts:
            counts_mode(0)
            counts_take()
        if run.cycles:
            timing_mode(0)
            timing_take()
        RUN = None
        # A kernel outlives its program: Numba's finalizer of each kernel holds the kernel's function, and
        # with it the program's globals. Emptying them lets the program's arrays go.
        if scope is not None:
            scope.clear()
        scope = None
        release_memory()
    result.update(copyReport=timeline.copy_report({key: tuple(value) for key, value in run.copies.items()}),
                  diskReport=timeline.disk_report(run.reads, run.reads_cut))
    if run.log is not None:
        report = None
        try:
            report = result["timelineReport"] = timeline.report(run.log, MODEL)
        except timeline.ModelError as problem:
            result.setdefault("error", f"ModelError: {problem}\n")
        races = timeline.missing_waits(run.log.ops) if not run.log.too_long else []
        if races:
            if report is not None:
                report["missingWaits"] = [
                    {"lines": [run.log.ops[a]["line"], run.log.ops[b]["line"]]} for a, b, _ in races[:16]]
            if "error" not in result:
                result["error"] = "MissingWait: " + timeline.missing_wait_text(run.log.ops, races[0], filename) + "\n"
    result.update(ptx="\n".join(run.ptx), launched=len(run.launches),
                  launchReport={"version": 1, "launches": run.launches},
                  cyclesStopped=run.cycles_stopped,
                  deviceLaunches=run.device_launches)
    return json.dumps(result)


MODEL = timeline.Settings()
GPU_MODEL = ModuleType("gpu_model", "The settings of the modelled timeline. Declared for teaching, not measured.")
GPU_MODEL.model = MODEL
sys.modules["gpu_model"] = GPU_MODEL


def prepare_piece(nbytes):
    if RUN is not None and RUN.log is not None:
        RUN.log.cpu(nbytes, RUN.line())


# ------------------------------------------------------------- the simulated disk

DISK = "/disk"   # a program's files; empty at the start of each run
MAX_READS = 2000
real_open = io.open
real_fromfile = np.fromfile


def on_disk(path):
    """The path of a file on the simulated disk, or None."""
    if RUN is None or isinstance(path, int):
        return None
    try:
        full = os.path.realpath(os.fsdecode(os.fspath(path)))
    except (TypeError, ValueError):
        return None
    return full if full.startswith(DISK + "/") else None


def cpu_bytes(buffer, nbytes):
    """The CPU addresses (low, high) of the first nbytes of a buffer, for the timeline; 0 if it has none."""
    try:
        start = np.asarray(memoryview(buffer)).__array_interface__["data"][0]
    except (TypeError, ValueError):
        return 0
    return (int(start), int(start) + int(nbytes)) if start and nbytes else 0


def note_read(full, nbytes, direct, buffer=0):
    """One read from the simulated disk: diskReport always, the timeline when it is on."""
    if isinstance(nbytes, str):
        nbytes = len(nbytes.encode())   # a file opened as text: count its bytes, not its characters
    if not nbytes:
        return
    line = RUN.line()
    name = full[len(DISK) + 1:]
    if len(RUN.reads) < MAX_READS:
        RUN.reads.append({"file": name, "line": line, "bytes": int(nbytes), "route": "direct" if direct else "cpu"})
    else:
        RUN.reads_cut = True
    if RUN.log is not None:
        managed = bool(buffer) and not direct and any(b.address <= buffer[0] < b.address + b.size
                                                      for b in RUN.managed.values())
        RUN.log.read(nbytes, direct, buffer, name, line, managed)


class DiskFile:
    """A file of the simulated disk, opened to read. Each call that reads is one read from the disk."""

    def __init__(self, file, full):
        self._file, self._full = file, full

    def read(self, *size):
        data = self._file.read(*size)
        note_read(self._full, data if isinstance(data, str) else len(data), False)
        return data

    def read1(self, *size):
        data = self._file.read1(*size)
        note_read(self._full, len(data), False)
        return data

    def readinto(self, buffer):
        count = self._file.readinto(buffer)
        note_read(self._full, count or 0, False, cpu_bytes(buffer, count or 0))
        return count

    def readline(self, *size):
        data = self._file.readline(*size)
        note_read(self._full, data if isinstance(data, str) else len(data), False)
        return data

    def readlines(self, *hint):
        lines = self._file.readlines(*hint)
        note_read(self._full, "".join(lines) if lines and isinstance(lines[0], str) else sum(map(len, lines)), False)
        return lines

    def __iter__(self):
        return self

    def __next__(self):
        line = self.readline()
        if not line:
            raise StopIteration
        return line

    def __enter__(self):
        return self

    def __exit__(self, *problem):
        self._file.close()

    def __getattr__(self, name):
        return getattr(self._file, name)


def disk_open(file, mode="r", *args, **kwargs):
    full = on_disk(file)
    opened = real_open(file, mode, *args, **kwargs)
    if full is None or any(c in mode for c in "wax+"):
        return opened
    return DiskFile(opened, full)


def disk_fromfile(file, *args, **kwargs):
    full = on_disk(file)
    array = real_fromfile(file, *args, **kwargs)
    if full is not None:
        note_read(full, array.nbytes, False)
    return array


builtins.open = io.open = disk_open
np.fromfile = disk_fromfile


def read_into_gpu(path, array):
    """Read a file of the simulated disk into a GPU array. The course's own call: with model.direct_path off
    it goes through CPU memory, as a program that reads the file and copies it would; on, it takes the
    model's direct path, where the disk writes into GPU memory."""
    full = on_disk(path)
    if full is None:
        raise ValueError(f"read_into_gpu reads a file of the simulated disk, in {DISK}.")
    if not devicearray.is_cuda_ndarray(array) or not array.is_c_contiguous():
        raise TypeError("read_into_gpu reads into a GPU array in one piece, such as one from cuda.device_array.")
    nbytes = array.nbytes
    if os.path.getsize(full) < nbytes:
        raise ValueError(f"{path} holds {os.path.getsize(full):,} bytes, and the array {nbytes:,}.")
    if not MODEL.direct_path:
        with open(full, "rb") as file:
            host = np.frombuffer(file.read(nbytes), dtype=array.dtype).reshape(array.shape)
        array.copy_to_device(host)
        return array
    with real_open(full, "rb") as file:
        host = np.frombuffer(file.read(nbytes), dtype=np.uint8)
    pointer = array.device_ctypes_pointer.value
    note_read(full, nbytes, True, (pointer, pointer + nbytes))
    if nbytes:
        UNTRACED["cuMemcpyHtoD"](pointer, host.ctypes.data, nbytes)   # no copy over the link in this model
    return array


GPU_MODEL.read_into_gpu = read_into_gpu


object.__setattr__(MODEL, "_prepare", prepare_piece)


def find_object(name):
    """The object that a dotted name such as numba.cuda.cudadrv.driver.Event.record names. A part
    that is not an attribute is imported as a module, if the name so far is a module."""
    parts = name.split(".")
    found = importlib.import_module(parts[0])
    for count, part in enumerate(parts[1:], 2):
        try:
            found = getattr(found, part)
        except AttributeError:
            if not isinstance(found, ModuleType):
                raise LookupError(f"{'.'.join(parts[:count - 1])} has no attribute {part}") from None
            found = importlib.import_module(".".join(parts[:count]))
    return found


ORIGINAL_DOCS = {}   # name: the object's own description, before set_docs changed it


def set_docs(docs_json="{}"):
    """Put a course's words first in what help() shows (docs in device-config.mjs). The object's own
    description follows, after a line that says whose it is. Nothing of Numba changes but __doc__.
    Returns the names that were not set, each with the reason."""
    missed = []
    first = {}   # id of each object set in this call: the object, kept alive, and the name that set it
    for name, text in json.loads(docs_json).items():
        try:
            found = find_object(name)
            # A bound method is made anew at each lookup: its function is the object.
            target = found.__func__ if isinstance(found, MethodType) else found
            if id(target) in first:
                # A second name would put the first one's text under the object's own description.
                missed.append({"name": name, "reason": f"same object as {first[id(target)][1]}"})
                continue
            if name not in ORIGINAL_DOCS:
                ORIGINAL_DOCS[name] = getattr(found, "__doc__", None)
            original = ORIGINAL_DOCS[name]
            module = getattr(found, "__module__", None)
            if not isinstance(module, str):   # such as a function that the runtime wrote in place of Numba's
                module = name
            whose = "Numba's own description:" if module.split(".")[0] == "numba" else "Its own description:"
            doc = inspect.cleandoc(text)
            if isinstance(original, str) and original.strip():
                doc += f"\n\n{whose}\n{inspect.cleandoc(original)}"
            try:
                found.__doc__ = doc
            except (AttributeError, TypeError):
                # A bound method takes its description from its function.
                if getattr(found, "__func__", None) is None:
                    raise
                found.__func__.__doc__ = doc
            if getattr(found, "__doc__", None) != doc:
                raise TypeError("its description cannot be changed")
            first[id(target)] = (target, name)
        except Exception as error:   # one wrong name must not stop the runtime
            missed.append({"name": name, "reason": f"{type(error).__name__}: {error}"})
    return missed


def install(backend, aliases_json="{}", docs_json="{}"):
    """Connect the NVPTX compiler and open the simulated device.

    aliases_json maps extra module names a lab's programs import to "numba"
    or "numba.types" (moduleAliases in device-config.mjs). docs_json maps
    dotted names to a course's own words for help() (docs in device-config.mjs).
    Returns, as JSON, the names of docs_json that were not set.
    """
    global _backend
    _backend = backend
    targets = {"numba": numba, "numba.types": numba.types, "gpu_model": GPU_MODEL}
    for alias, target in json.loads(aliases_json).items():
        sys.modules[alias] = targets[target]
    os.chdir("/sim")   # GPGPU-Sim reads gpgpusim.config from the working directory
    # GPGPU-Sim implements the device runtime calls of grid synchronisation
    # itself; Numba only checks that cudadevrt exists before using it.
    Path("/sim/libcudadevrt.a").touch()
    find_library = libs.get_cudalib
    libs.get_cudalib = lambda lib, static=False: (
        "/sim/libcudadevrt.a" if lib == "cudadevrt" else find_library(lib, static))
    cuda.current_context()
    # Last: finding a name runs getattr, which may reach the driver, so the runtime is ready first.
    return json.dumps(set_docs(docs_json))

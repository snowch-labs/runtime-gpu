# The forms of the arithmetic, logic, comparison, conversion and atomic
# instructions that numba-runtime.py lets through, on edge values and random
# values, against values worked out here in Python and NumPy. warp.py has the
# instructions of a warp (shfl, vote, match). run.mjs runs both. The rules are those of the PTX ISA manual 9.5, whose
# sections have the names of the instructions. Where the manual leaves the
# result open (division by zero, rem of negative numbers), the check leaves
# it out or expects the sign that C gives.
#
# OPCODE and INSTRUCTION_FORM come from numba-runtime.py through run.mjs.
import numpy as np, math, struct
from numba import cuda
np.seterr(all="ignore")
from ctypes import c_uint64
from numba.cuda.cudadrv.driver import launch_kernel
N = 512; right = 0
SKIPPED = []
def told(name, ptx):   # leave out a check with an instruction that the runtime refuses
    refused = [m[1] for line in ptx.splitlines() for part in line.split(";")
               if (m := OPCODE.match(part)) and not INSTRUCTION_FORM.fullmatch(m[1])]
    if refused: SKIPPED.append(name)
    return bool(refused)
NP = {"b8": "u1", "u8": "u1", "s8": "i1", "b16": "u2", "u16": "u2", "s16": "i2", "b32": "u4", "u32": "u4", "s32": "i4", "b64": "u8", "u64": "u8", "s64": "i8", "f16": "f2", "f32": "f4", "f64": "f8"}
W = lambda t: int(t[1:])
TINY = {"f16": 2.0**-24, "f32": 2.0**-149, "f64": 2.0**-1074}   # the smallest subnormals
def edge(t, seed):
    r = np.random.default_rng(seed)
    if t[0] == "f":
        inf = float("inf"); e = [0.0, -0.0, 1.0, -1.5, 2.5, -2.5, inf, float("nan"), 0.5, -0.5, 3e9 if t != "f16" else 6e4, -3e9 if t != "f16" else -6e4, TINY[t], -7.25, 1e19 if t != "f16" else 3, -TINY[t]]
        v = np.array(e, NP[t]); return np.concatenate([v, r.normal(0, 50, N - 16).astype(NP[t])])
    w = W(t); m = (1 << w) - 1; e = [0, 1, m, m >> 1, (m >> 1) + 1, 2, m - 1, 7]
    raw = np.array([x & m for x in e] + [int.from_bytes(r.bytes(8), "little") & m for _ in range(N - 24)] + [int(x) for x in r.integers(0, min(m, 100), 16)], dtype=np.uint64)
    return raw.astype("u%d" % (w // 8)).view(NP[t])
def pair(t, u, kind=""):   # every edge value of a against every one of b, then random pairs
    a, b = edge(t, 1), edge(u, 2)
    k = 16 if t[0] == "f" else 8; rest = slice(k, k + N - k * k)
    a2 = np.concatenate([np.repeat(a[:k], k), a[rest]]); b2 = np.concatenate([np.tile(b[:k], k), b[rest]])
    if kind == "shift": b2 = np.resize(np.array([0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 100, 65537, 2**31, 2**32 - 1], NP[u]), N)
    if kind == "nonzero": b2 = np.where(b2 == 0, NP[u] and np.array(3, NP[u]), b2)
    return a2, b2
def raw(x):
    out = np.zeros(N, np.uint64); w = x.dtype.itemsize; out.view("u%d" % w)[::8 // w] = x.view("u%d" % w); return out
def reg(t): return "b16" if W(t) == 8 else "b%d" % W(t) if t[0] != "f" or t == "f16" else t
def kernel(body, types, out):
    d = "".join(f"  .reg .{reg(t)} %{n};\n" for n, t in zip("abc", types)) + f"  .reg .{reg(out)} %d;\n"
    l = "".join(f"  ld.param.u64 %p, [p{i}];\n  add.s64 %p, %p, %x;\n  ld.global.b{W(t)} %{n}, [%p];\n" for i, (n, t) in enumerate(zip("abc", types)))
    return (".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry k(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 p3)\n{\n  .reg .u64 %p, %x; .reg .u32 %i; .reg .pred %q, %s; .reg .b32 %t; .reg .b64 %tt;\n"
            + d + "  mov.u32 %i, %tid.x;\n  mul.wide.u32 %x, %i, 8;\n" + l + "  " + body.replace("; ", ";\n  ") + f"\n  ld.param.u64 %p, [p3];\n  add.s64 %p, %p, %x;\n  st.global.b{W(out)} [%p], %d;\n  ret;\n}}\n")
def check(name, body, types, out, args, want, tol=0):
    global right
    ptx = kernel(body, types, out)
    if told(name, ptx): return
    ctx = cuda.current_context()
    mod = ctx.create_module_ptx(ptx); f = mod.get_function("k")
    arrays = [cuda.to_device(raw(x)) for x in args]; arrays += [arrays[0]] * (3 - len(arrays)); o = cuda.to_device(np.zeros(N, np.uint64))
    launch_kernel(f.handle, 1, 1, 1, N, 1, 1, 0, 0, [c_uint64(x.gpu_data.handle.value) for x in (*arrays, o)])
    n = 8 // (W(out) // 8); g = o.copy_to_host().view(NP[out])[::n]; want = np.asarray(want).astype(NP[out]) if np.asarray(want).dtype != np.dtype(NP[out]) else np.asarray(want)
    same = (g == want) | ((g != g) & (want != want))
    if out[0] == "f": same &= (np.signbit(g) == np.signbit(want)) | (want != want)
    if tol: same |= np.abs(g - want) <= tol * np.maximum(np.abs(want), 1e-30)
    if same.all(): right += 1; return
    j = int(np.argmin(same)); print("WRONG", name, int((~same).sum()), "first:", [x[j] for x in args], "got", g[j], "want", want[j], flush=True)
I = ["s16", "u16", "s32", "u32", "s64", "u64"]; F = ["f32", "f64"]
nan = lambda t, u: 1 << (W(u) - 1) if t == "f64" or W(u) == 64 else 0   # cvt, Integer Notes
P = lambda a: [int(x) for x in a]
def wrap(v, t): m = (1 << W(t)) - 1; return np.array([x & m for x in v], np.uint64).astype("u%d" % (W(t) // 8)).view(NP[t])
def two(name, body, t, fn, u=None, kind="", out=None):
    a, b = pair(t, u or t, kind); check(f"{name}", body, [t, u or t], out or t, [a, b], wrap([fn(x, y) for x, y in zip(P(a), P(b))], out or t))
tdiv = lambda x, y: (abs(x) // abs(y)) * (1 if (x < 0) == (y < 0) else -1)
for t in I:
    w = W(t)
    for op, fn in (("add", lambda x, y: x + y), ("sub", lambda x, y: x - y), ("mul.lo", lambda x, y: x * y), ("mul.hi", lambda x, y: (x * y) >> w), ("min", min), ("max", max)): two(f"{op}.{t}", f"{op}.{t} %d, %a, %b;", t, fn)
    two(f"div.{t}", f"div.{t} %d, %a, %b;", t, tdiv, kind="nonzero"); two(f"rem.{t}", f"rem.{t} %d, %a, %b;", t, lambda x, y: x - tdiv(x, y) * y, kind="nonzero")
    two(f"shr.{t}", f"shr.{t} %d, %a, %b;", t, lambda x, y: x >> min(y, w), u="u32", kind="shift")
    if w < 64: two(f"mul.wide.{t}", f"mul.wide.{t} %d, %a, %b;", t, lambda x, y: x * y, out=t[0] + str(2 * w))
    a, b = pair(t, t); c = edge(t, 9)[::-1].copy()
    check(f"mad.lo.{t}", f"mad.lo.{t} %d, %a, %b, %c;", [t] * 3, t, [a, b, c], wrap([x * y + z for x, y, z in zip(P(a), P(b), P(c))], t))
    if w > 16: check(f"sad.{t}", f"sad.{t} %d, %a, %b, %c;", [t] * 3, t, [a, b, c], wrap([abs(x - y) + z for x, y, z in zip(P(a), P(b), P(c))], t))
    if w > 16:
        check(f"mad.hi.{t}", f"mad.hi.{t} %d, %a, %b, %c;", [t] * 3, t, [a, b, c], wrap([((x * y) >> w) + z for x, y, z in zip(P(a), P(b), P(c))], t))
        n = np.resize(np.array([0, 1, 5, 8, 31, 32, 63], np.uint32), N); k = np.resize(np.array([0, 1, 3, 8, 16, 32, 40, 64, 7], np.uint32), N)
        def bfe(x, p, l):
            m = w - 1; u = x & ((1 << w) - 1); bits = (u >> p) & ((1 << l) - 1) if l else 0
            if t[0] == "s" and l: s = (u >> min(p + l - 1, m)) & 1; have = max(0, min(l, w - p)); bits = (bits & ((1 << have) - 1)) | ((-1 << have) if s else 0)
            return bits
        check(f"bfe.{t}", f"bfe.{t} %d, %a, %b, %c;", [t, "u32", "u32"], t, [a, n, k], wrap([bfe(x, p, l) for x, p, l in zip(P(a), P(n), P(k))], t))
        check(f"bfind.{t}", f"bfind.{t} %d, %a;", [t], "u32", [a], wrap([((~x & ((1 << w) - 1)) if t[0] == "s" and x < 0 else x).bit_length() - 1 for x in P(a)], "u32"))
    if w < 64:
        check(f"mad.wide.{t}", f"mad.wide.{t} %d, %a, %b, %c;", [t, t, t[0] + str(2 * w)], t[0] + str(2 * w), [a, b, edge(t[0] + str(2 * w), 9)], wrap([x * y + z for x, y, z in zip(P(a), P(b), P(edge(t[0] + str(2 * w), 9)))], t[0] + str(2 * w)))
    if t[0] == "s":
        for op, fn in (("abs", abs), ("neg", lambda x: -x)): check(f"{op}.{t}", f"{op}.{t} %d, %a;", [t], t, [a], wrap([fn(x) for x in P(a)], t))
for t in ("b16", "b32", "b64"):
    w = W(t)
    for op, fn in (("and", lambda x, y: x & y), ("or", lambda x, y: x | y), ("xor", lambda x, y: x ^ y)): two(f"{op}.{t}", f"{op}.{t} %d, %a, %b;", t, fn)
    two(f"shl.{t}", f"shl.{t} %d, %a, %b;", t, lambda x, y: x << min(y, w), u="u32", kind="shift")
    a = edge(t, 1); check(f"not.{t}", f"not.{t} %d, %a;", [t], t, [a], ~a); check(f"cnot.{t}", f"cnot.{t} %d, %a;", [t], t, [a], (a == 0).astype(a.dtype))
    if w > 16:
        s = [format(x, f"0{w}b") for x in P(a)]
        check(f"popc.{t}", f"popc.{t} %d, %a;", [t], "u32", [a], [x.count("1") for x in s]); check(f"clz.{t}", f"clz.{t} %d, %a;", [t], "u32", [a], [w - len(x.lstrip("0")) for x in s]); check(f"brev.{t}", f"brev.{t} %d, %a;", [t], t, [a], np.array([int(x[::-1], 2) for x in s], a.dtype))
        b = edge(t, 5); n = np.resize(np.arange(0, 32), N).astype(np.uint32)
        def bfi(x, y, p, l): m = ((1 << l) - 1) << p & ((1 << w) - 1); return (y & ~m) | ((x << p) & m)
        check(f"bfi.{t}", f"bfi.{t} %d, %a, %b, %c, 9;", [t, t, "u32"], t, [a, b, n], wrap([bfi(x, y, p, 9) for x, y, p in zip(P(a), P(b), P(n))], t))
a, b = pair("b32", "b32"); n = np.resize(np.array([0, 1, 7, 16, 31, 32, 33, 40, 63], np.uint32), N)
for m in ("wrap", "clamp"):
    q = lambda c: c % 32 if m == "wrap" else min(c, 32)
    check(f"shf.l.{m}.b32", f"shf.l.{m}.b32 %d, %a, %b, %c;", ["b32"] * 2 + ["u32"], "b32", [a, b, n], wrap([((y << 32 | x) << q(c)) >> 32 for x, y, c in zip(P(a), P(b), P(n))], "b32"))
    check(f"shf.r.{m}.b32", f"shf.r.{m}.b32 %d, %a, %b, %c;", ["b32"] * 2 + ["u32"], "b32", [a, b, n], wrap([(y << 32 | x) >> q(c) for x, y, c in zip(P(a), P(b), P(n))], "b32"))
sel = np.random.default_rng(3).choice([0x3210, 0x7654, 0x0123, 0x5241, 0xF210, 0x8888], N).astype(np.uint32)
def prmt(x, y, s):
    v = (y << 32 | x).to_bytes(8, "little"); r = 0
    for i in range(4): k = (s >> 4 * i) & 15; z = v[k & 7]; r |= (0xFF if z & 128 else 0) << 8 * i if k & 8 else z << 8 * i
    return r
check("prmt.b32", "prmt.b32 %d, %a, %b, %c;", ["b32"] * 3, "b32", [a, b, sel], wrap([prmt(x, y, s) for x, y, s in zip(P(a), P(b), P(sel))], "b32"))
for t in ("s32", "u32", "s64", "u64"):   # carry
    a, b = pair(t, t); w = W(t); U = (1 << w) - 1; T = "%t" if w == 32 else "%tt"
    check(f"add.cc/addc.{t}", f"add.cc.{t} {T}, %a, %b; addc.{t} %d, %a, 0;", [t, t], t, [a, b], wrap([x + (((x & U) + (y & U)) >> w) for x, y in zip(P(a), P(b))], t))
    check(f"sub.cc/subc.{t}", f"sub.cc.{t} {T}, %a, %b; subc.{t} %d, %a, 0;", [t, t], t, [a, b], wrap([x - ((x & U) < (y & U)) for x, y in zip(P(a), P(b))], t))
    c = edge(t, 9)[::-1].copy(); S = [x & U for x in P(a)]; Y = [x & U for x in P(b)]; Z = [x & U for x in P(c)]   # .cc on the middle word too
    check(f"addc.cc.{t}", f"add.cc.{t} {T}, %a, %b; addc.cc.{t} {T}, %a, %c; addc.{t} %d, 0, 0;", [t] * 3, t, [a, b, c], wrap([(x + z + ((x + y) >> w)) >> w for x, y, z in zip(S, Y, Z)], t))
    check(f"subc.cc.{t}", f"sub.cc.{t} {T}, %a, %b; subc.cc.{t} {T}, %a, %c; subc.{t} %d, 0, 0;", [t] * 3, t, [a, b, c], wrap([-(x < z + (x < y)) for x, y, z in zip(S, Y, Z)], t))
a, b = pair("s32", "s32")
check("add.sat.s32", "add.sat.s32 %d, %a, %b;", ["s32"] * 2, "s32", [a, b], np.clip(a.astype(np.int64) + b, -2**31, 2**31 - 1)); check("sub.sat.s32", "sub.sat.s32 %d, %a, %b;", ["s32"] * 2, "s32", [a, b], np.clip(a.astype(np.int64) - b, -2**31, 2**31 - 1))
sf = lambda t: {"f32": struct.Struct("f"), "f64": struct.Struct("d"), "f16": struct.Struct("e")}[t]
def fused(a, b, c):   # a * b + c of f16 or f32 numbers, rounded once
    x, y, z = (v.astype(np.float64) for v in (a, b, c)); p = x * y; s = p + z; t = s - p; lost = (p - (s - t)) + (z - t)
    even = np.isfinite(s) & (lost != 0) & (s.view(np.int64) % 2 == 0)   # round to odd first, so that the second rounding is right
    return np.where(even, np.nextafter(s, np.copysign(np.inf, lost)), s).astype(a.dtype)
for t in F + ["f16"]:
    a, b = pair(t, t); c = edge(t, 9)[::-1].copy(); n = NP[t]; L = np.longdouble if t == "f64" else np.float64
    num = lambda x, y, f: np.where(x != x, y, np.where(y != y, x, f(x, y)))
    for op, v in (*((o + r, v) for r in ("", ".rn") for o, v in (("add", a + b), ("sub", a - b), ("mul", a * b))), *((("div.rn", a / b),) if t != "f16" else ())): check(f"{op}.{t}", f"{op}.{t} %d, %a, %b;", [t, t], t, [a, b], v)
    check(f"min.{t}", f"min.{t} %d, %a, %b;", [t, t], t, [a, b], np.where((a == 0) & (b == 0), np.where(np.signbit(a), a, b), num(a, b, np.minimum))); check(f"max.{t}", f"max.{t} %d, %a, %b;", [t, t], t, [a, b], np.where((a == 0) & (b == 0), np.where(np.signbit(a), b, a), num(a, b, np.maximum)))
    check(f"abs.{t}", f"abs.{t} %d, %a;", [t], t, [a], np.abs(a)); check(f"neg.{t}", f"neg.{t} %d, %a;", [t], t, [a], -a)
    if t != "f16":
        check(f"sqrt.rn.{t}", f"sqrt.rn.{t} %d, %a;", [t], t, [a], np.sqrt(a)); check(f"rcp.rn.{t}", f"rcp.rn.{t} %d, %a;", [t], t, [a], np.array(1, n) / a)
        check(f"copysign.{t}", f"copysign.{t} %d, %a, %b;", [t, t], t, [a, b], np.copysign(b, a)); check(f"cnt.testp.{t}", f"setp.nan.{t} %q, %a, %a; selp.b32 %d, 1, 0, %q;", [t], "u32", [a], (a != a).astype(np.uint32))
    else: check("fma.rn.f16", "fma.rn.f16 %d, %a, %b, %c;", [t] * 3, t, [a, b, c], fused(a, b, c))
    if t != "f16": check(f"selp.{t}", f"setp.lt.{t} %q, %a, %b; selp.{t} %d, %a, %b, %q;", [t, t], t, [a, b], np.where(a < b, a, b))
    if t == "f32": check("fma.rn.f32", "fma.rn.f32 %d, %a, %b, %c;", [t] * 3, t, [a, b, c], fused(a, b, c)); check("mad.rn.f32", "mad.rn.f32 %d, %a, %b, %c;", [t] * 3, t, [a, b, c], fused(a, b, c))
    if t == "f64":
        from fractions import Fraction as Q
        def fma(x, y, z): return float(Q(x) * Q(y) + Q(z)) or float(x * y + z) if all(map(math.isfinite, (x, y, z))) else x * y + z
        check("fma.rn.f64", "fma.rn.f64 %d, %a, %b, %c;", [t] * 3, t, [a, b, c], np.array([fma(x, y, z) for x, y, z in zip(a.tolist(), b.tolist(), c.tolist())]))
    if t == "f32":
        check("add.sat.f32", "add.sat.f32 %d, %a, %b;", [t, t], t, [a, b], np.where((a + b) > 0, np.minimum(a + b, 1), 0)); check("mul.sat.f32", "mul.sat.f32 %d, %a, %b;", [t, t], t, [a, b], np.where((a * b) > 0, np.minimum(a * b, 1), 0))
        s = np.ldexp(np.linspace(-1, 1, N).astype(np.float32), -127); check("add.ftz.f32 (subnormal)", "add.ftz.f32 %d, %a, %b;", [t, t], t, [s, np.zeros(N, np.float32)], np.where(np.abs(s) < 2.0**-126, np.copysign(0, s) * 0 + 0.0, s)); check("mul.ftz.f32 (subnormal)", "mul.ftz.f32 %d, %a, %b;", [t, t], t, [s, np.ones(N, np.float32)], np.where(np.abs(s) < 2.0**-126, np.copysign(np.float32(0), s), s))
    for m, fn in (("rzi", np.trunc), ("rmi", np.floor), ("rpi", np.ceil), ("rni", np.rint)):
        check(f"cvt.{m}.{t}.{t}", f"cvt.{m}.{t}.{t} %d, %a;", [t], t, [a], fn(a))
        for u in ("s8", "u8", "s16", "u16", "s32", "u32", "s64", "u64"):
            lo, hi = (-(1 << (W(u) - 1)), (1 << (W(u) - 1)) - 1) if u[0] == "s" else (0, (1 << W(u)) - 1)
            check(f"cvt.{m}.{u}.{t}", f"cvt.{m}.{u}.{t} %d, %a;", [t], u, [a], wrap([nan(t, u) if x != x else lo if x <= lo else hi if x >= hi else int(x) for x in fn(a.astype(np.float64)).tolist()], u))
    for u in ("s8", "u8", "s16", "u16", "s32", "u32", "s64", "u64"):
        v = edge(u, 1); fl = {"f16": 10, "f32": 23, "f64": 52}[t]
        def to(x, m):
            if x == 0: return 0.0
            s, k = abs(x), max(0, abs(x).bit_length() - 1 - fl); q, r = s >> k, s & ((1 << k) - 1); half = 1 << k >> 1
            up = {"rn": k and (r > half or (r == half and q & 1)), "rz": 0, "rm": r and x < 0, "rp": r and x > 0}[m]; y = float((q + (1 if up else 0)) << k); top = {"f16": 65504.0}.get(t, 1e300)
            if y > top: y = float("inf") if m == "rn" or (m == "rm") == (x < 0) and m != "rz" else top
            return -y if x < 0 else y
        for m in ("rn", "rz", "rm", "rp"): check(f"cvt.{m}.{t}.{u}", f"cvt.{m}.{t}.{u} %d, %a;", [u], t, [v], np.array([to(x, m) for x in P(v)], NP[t]))
    for op, fn in (("eq", lambda x, y: x == y), ("ne", lambda x, y: (x != y) & (x == x) & (y == y)), ("lt", lambda x, y: x < y), ("le", lambda x, y: x <= y), ("gt", lambda x, y: x > y), ("ge", lambda x, y: x >= y), ("num", lambda x, y: (x == x) & (y == y)), ("nan", lambda x, y: (x != x) | (y != y)),
                   *((k + "u", (lambda f: lambda x, y: f(x, y) | (x != x) | (y != y))(f)) for k, f in (("eq", lambda x, y: x == y), ("ne", lambda x, y: x != y), ("lt", lambda x, y: x < y), ("le", lambda x, y: x <= y), ("gt", lambda x, y: x > y), ("ge", lambda x, y: x >= y)))):
        check(f"setp.{op}.{t}", f"setp.{op}.{t} %q, %a, %b; selp.b32 %d, 1, 0, %q;", [t, t], "u32", [a, b], fn(a, b).astype(np.uint32))
a = edge("f64", 1); 
for m in ("rn", "rz", "rm", "rp"):
    y = a.astype(np.float32); z = y.astype(np.float64); big = np.abs(z) > np.abs(a); lo = np.nextafter(y, np.float32(0)); up = np.nextafter(y, np.float32(np.inf)); dn = np.nextafter(y, np.float32(-np.inf))
    y = {"rn": y, "rz": np.where(big & np.isfinite(a), lo, y), "rm": np.where(z > a, dn, y), "rp": np.where(z < a, up, y)}[m]; check(f"cvt.{m}.f32.f64", f"cvt.{m}.f32.f64 %d, %a;", ["f64"], "f32", [a], y)
b = edge("f32", 1); h = edge("f16", 1); check("cvt.f64.f32", "cvt.f64.f32 %d, %a;", ["f32"], "f64", [b], b.astype(np.float64)); check("cvt.f32.f16", "cvt.f32.f16 %d, %a;", ["f16"], "f32", [h], h.astype(np.float32)); check("cvt.f64.f16", "cvt.f64.f16 %d, %a;", ["f16"], "f64", [h], h.astype(np.float64)); check("cvt.rn.f16.f32", "cvt.rn.f16.f32 %d, %a;", ["f32"], "f16", [b], b.astype(np.float16)); check("cvt.rn.f16.f64", "cvt.rn.f16.f64 %d, %a;", ["f64"], "f16", [a], a.astype(np.float16)); check("cvt.sat.f32.f32", "cvt.sat.f32.f32 %d, %a;", ["f32"], "f32", [b], np.where(b > 0, np.minimum(b, 1), 0))
A = ["s8", "u8", "s16", "u16", "s32", "u32", "s64", "u64"]
for t in A:
    a = edge(t, 1)
    for u in A: check(f"cvt.{u}.{t}", f"cvt.{u}.{t} %d, %a;", [t], u, [a], wrap(P(a), u))
    for u in ("s16", "u32", "s64"):
        if W(u) >= W(t):   # load into a wider register: sign or zero extension
            check(f"ld.{t} into {u}", f"ld.param.u64 %p, [p0]; add.s64 %p, %p, %x; ld.global.{t} %d, [%p];", [t], u, [a], wrap(P(a), u))
    for u in A:
        lo, hi = (-(1 << (W(u) - 1)), (1 << (W(u) - 1)) - 1) if u[0] == "s" else (0, (1 << W(u)) - 1)
        check(f"cvt.sat.{u}.{t}", f"cvt.sat.{u}.{t} %d, %a;", [t], u, [a], wrap([max(lo, min(hi, x)) for x in P(a)], u))
for t in I + ["b16", "b32", "b64"]:
    a, b = pair(t, t); n = {"eq": a == b, "ne": a != b, **({} if t[0] == "b" else {"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}), **({"lo": a < b, "ls": a <= b, "hi": a > b, "hs": a >= b} if t[0] == "u" else {})}
    for op, v in n.items(): check(f"setp.{op}.{t}", f"setp.{op}.{t} %q, %a, %b; selp.b32 %d, 1, 0, %q;", [t, t], "u32", [a, b], v.astype(np.uint32))
    check(f"selp.{t}", f"setp.ne.{t} %q, %a, %b; selp.{t} %d, %a, %b, %q;", [t, t], t, [a, b], a)
a, b = pair("s32", "s32"); c = edge("s32", 7)
check("slct.b32.s32", "slct.b32.s32 %d, %a, %b, %c;", ["b32", "b32", "s32"], "b32", [a.view("u4"), b.view("u4"), c], np.where(c >= 0, a, b).view("u4"))
check("setp.lt.and.s32", "setp.gt.s32 %s, %a, 0; setp.lt.and.s32 %q, %a, %b, %s; selp.b32 %d, 1, 0, %q;", ["s32"] * 2, "u32", [a, b], ((a < b) & (a > 0)).astype(np.uint32))
for op, fn in (("and", np.logical_and), ("or", np.logical_or), ("xor", np.logical_xor)): check(f"{op}.pred", f"setp.gt.s32 %q, %a, 0; setp.gt.s32 %s, %b, 0; {op}.pred %q, %q, %s; selp.b32 %d, 1, 0, %q;", ["s32"] * 2, "u32", [a, b], fn(a > 0, b > 0).astype(np.uint32))
check("not.pred", "setp.gt.s32 %q, %a, 0; not.pred %q, %q; selp.b32 %d, 1, 0, %q;", ["s32"], "u32", [a], (a <= 0).astype(np.uint32))
check("set.gt.u32.f32", "set.gt.u32.f32 %d, %a, %b;", ["f32"] * 2, "u32", list(pair("f32", "f32")), np.where(np.greater(*pair("f32", "f32")), 0xFFFFFFFF, 0).astype(np.uint32)); check("set.gt.f32.s32", "set.gt.f32.s32 %d, %a, %b;", ["s32"] * 2, "f32", [a, b], (a > b).astype(np.float32))
a, b = pair("b32", "b32"); by = lambda v: v.view("i1").reshape(-1, 4).astype(np.int64); check("dp4a.s32.s32", "dp4a.s32.s32 %d, %a, %b, %c;", ["b32"] * 2 + ["s32"], "s32", [a, b, c], wrap(P((by(a) * by(b)).sum(1) + c), "s32"))
check("mul24.lo.s32", "mul24.lo.s32 %d, %a, %b;", ["s32"] * 2, "s32", [a.view("i4") >> 9, b.view("i4") >> 9], wrap([x * y for x, y in zip(P(a.view("i4") >> 9), P(b.view("i4") >> 9))], "s32"))
pos = np.exp(np.random.default_rng(8).uniform(-20, 20, N)).astype(np.float32); ang = np.random.default_rng(8).uniform(-6, 6, N).astype(np.float32); d64 = lambda v: v.astype(np.float64)
for z in ("", ".ftz"):
    for op, v, fn, tol in (("rcp.approx", pos, lambda v: 1 / v, 2**-23), ("sqrt.approx", pos, np.sqrt, 2**-23), ("rsqrt.approx", pos, lambda v: 1 / np.sqrt(v), 2**-22.9), ("lg2.approx", pos, np.log2, 2**-22), ("ex2.approx", ang, np.exp2, 2**-22)): check(f"{op}{z}.f32", f"{op}{z}.f32 %d, %a;", ["f32"], "f32", [v], fn(d64(v)), tol)
    for op, fn in (("sin.approx", np.sin), ("cos.approx", np.cos)): check(f"{op}{z}.f32", f"{op}{z}.f32 %d, %a; add.f32 %d, %d, 0f40000000;", ["f32"], "f32", [ang], fn(d64(ang)) + 2, 2**-20.4 / 3)
    for op in ("div.approx", "div.full"): check(f"{op}{z}.f32", f"{op}{z}.f32 %d, %a, %b;", ["f32"] * 2, "f32", [ang, pos], d64(ang) / pos, 2**-22)
check("rsqrt.approx.f64", "rsqrt.approx.f64 %d, %a;", ["f64"], "f64", [d64(pos)], 1 / np.sqrt(d64(pos)), 1e-6)
def many(name, body, T, a, end):   # N threads and one number in global memory
    global right
    w = W(T); ctx = cuda.current_context()
    ptx = f".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry k(.param .u64 p0, .param .u64 p1)\n{{\n .reg .u64 %p, %x; .reg .u32 %i; .reg .{reg(T)} %a;\n mov.u32 %i, %tid.x;\n mul.wide.u32 %x, %i, 8;\n ld.param.u64 %p, [p0];\n add.s64 %p, %p, %x;\n ld.global.b{w} %a, [%p];\n ld.param.u64 %p, [p1];\n {body}\n ret;\n}}\n"
    if told(name, ptx): return
    f = ctx.create_module_ptx(ptx); k = f.get_function("k"); x = cuda.to_device(raw(a)); o = cuda.to_device(raw(np.resize(a[-1:], N)))
    launch_kernel(k.handle, 1, 1, 1, N, 1, 1, 0, 0, [c_uint64(v.gpu_data.handle.value) for v in (x, o)]); g = o.copy_to_host().view(NP[T])[0]
    if g == end: right += 1
    else: print("WRONG", name, "got", g, "want", end)
r = np.random.default_rng(12)
for T in ("s32", "u32", "s64", "u64"):
    v = edge(T, 12); m = (1 << W(T)) - 1; j = wrap([sum(P(v)) + int(v[-1])], T)[0]
    if T != "s64": many(f"atom.add.{T}", f"atom.global.add.{T} %a, [%p], %a;", T, v, j)
    many(f"atom.min.{T}", f"atom.global.min.{T} %a, [%p], %a;", T, v, v.min()); many(f"atom.max.{T}", f"atom.global.max.{T} %a, [%p], %a;", T, v, v.max())
for T in ("b32", "b64"):
    v = edge(T, 12); many(f"atom.and.{T}", f"atom.global.and.{T} %a, [%p], %a;", T, v[20:], np.bitwise_and.reduce(np.resize(v[20:], N))) if 0 else None
    many(f"atom.or.{T}", f"atom.global.or.{T} %a, [%p], %a;", T, v, np.bitwise_or.reduce(v)); many(f"atom.xor.{T}", f"atom.global.xor.{T} %a, [%p], %a;", T, v, np.bitwise_xor.reduce(v) ^ v[-1]); many(f"atom.and.{T}", f"atom.global.and.{T} %a, [%p], %a;", T, v | v.dtype.type(12), np.bitwise_and.reduce(v | v.dtype.type(12)))
    v = edge(T, 12); v[-1] = 5; many(f"atom.cas.{T}", f"atom.global.cas.{T} %a, [%p], 5, 9;", T, v, 9); many(f"atom.cas.{T}, other value", f"atom.global.cas.{T} %a, [%p], 6, 9;", T, v, 5)
    v[:] = 7; many(f"atom.exch.{T}", f"atom.global.exch.{T} %a, [%p], %a;", T, v, 7)
for T in ("f32", "f64"): v = r.integers(-99, 99, N).astype(NP[T]); many(f"atom.add.{T}", f"atom.global.add.{T} %a, [%p], %a;", T, v, v.sum() + v[-1])
print("right", right, "| refused by the runtime, so not run:", len(SKIPPED), *SKIPPED)

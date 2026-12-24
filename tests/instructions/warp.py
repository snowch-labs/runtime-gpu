# shfl, vote, match and activemask in the 32 threads of a warp, through
# Numba's functions, against values worked out here. The rules are those of the
# PTX ISA manual 9.5: shfl.sync, vote.sync, match.sync. run.mjs runs it.
import numpy as np
from numba import cuda
N = 64
bad = []; ok = 0
def check(name, fn, out, args, want):
    global ok
    o = cuda.to_device(np.zeros(N, out)); cuda.jit(fn)[2, 32](*[cuda.to_device(x) for x in args], o); g = o.copy_to_host(); want = np.asarray(want).astype(out)
    if (g == want).all(): ok += 1
    else: j = int(np.argmin(g == want)); bad.append(name); print("WRONG", name, int((g != want).sum()), "first", j, "got", g[j], "want", want[j])
FULL = 0xFFFFFFFF; lane = np.arange(N) % 32; a = np.random.default_rng(1).integers(0, 9, N); block = np.arange(N) // 32
by = lambda f: np.concatenate([np.repeat(f(a[:32]), 32), np.repeat(f(a[32:]), 32)])
bits = lambda m: sum(1 << i for i, x in enumerate(m) if x)
def shfl(a, o): i = cuda.grid(1); o[i] = cuda.shfl_sync(0xFFFFFFFF, a[i], 5)
for t in (np.int32, np.int64, np.float32, np.float64): check(f"shfl {np.dtype(t)}", shfl, t, [a.astype(t)], by(lambda v: v[5]))
def turn(a, o): i = cuda.grid(1); o[i] = cuda.shfl_sync(0xFFFFFFFF, a[i], (cuda.laneid + 1) % 32)
check("shfl next", turn, np.int32, [a.astype(np.int32)], np.concatenate([np.roll(a[:32], -1), np.roll(a[32:], -1)]))
def up(a, o): i = cuda.grid(1); o[i] = cuda.shfl_up_sync(0xFFFFFFFF, a[i], 3) + 100 * cuda.shfl_down_sync(0xFFFFFFFF, a[i], 3)
check("shfl up and down", up, np.int32, [a.astype(np.int32)], np.where(lane >= 3, a[np.maximum(np.arange(N) - 3, 0)], a) + 100 * np.where(lane < 29, a[np.minimum(np.arange(N) + 3, 63)], a))
def xr(a, o): i = cuda.grid(1); o[i] = cuda.shfl_xor_sync(0xFFFFFFFF, a[i], 5)
check("shfl xor", xr, np.int32, [a.astype(np.int32)], a[np.arange(N) ^ 5])
def anys(a, o): i = cuda.grid(1); o[i] = cuda.any_sync(0xFFFFFFFF, a[i] == 3)
def alls(a, o): i = cuda.grid(1); o[i] = cuda.all_sync(0xFFFFFFFF, a[i] < 9)
def eqs(a, o): i = cuda.grid(1); o[i] = cuda.eq_sync(0xFFFFFFFF, a[i] < 5)
def ball(a, o): i = cuda.grid(1); o[i] = cuda.ballot_sync(0xFFFFFFFF, a[i] > 4)
check("any_sync", anys, np.int32, [a], by(lambda v: (v == 3).any())); check("all_sync", alls, np.int32, [a], by(lambda v: True)); check("eq_sync", eqs, np.int32, [a], by(lambda v: (v < 5).all() or not (v < 5).any())); check("ballot_sync", ball, np.uint32, [a], by(lambda v: bits(v > 4)))
def half(a, o):
    i = cuda.grid(1)
    if cuda.laneid < 16: o[i] = cuda.ballot_sync(0x0000FFFF, a[i] > 4)
    else: o[i] = cuda.any_sync(0xFFFF0000, a[i] == 100)
check("ballot and any in two halves", half, np.uint32, [a], np.where(lane < 16, by(lambda v: bits(v[:16] > 4)), 0))
def match(a, o): i = cuda.grid(1); o[i] = cuda.match_any_sync(0xFFFFFFFF, a[i])
for t in (np.int32, np.int64): check(f"match_any {np.dtype(t)}", match, np.uint32, [a.astype(t)], [bits(a[32 * b:32 * b + 32] == a[32 * b + l]) for b, l in zip(block, lane)])
def matchall(a, o):
    i = cuda.grid(1); m, p = cuda.match_all_sync(0xFFFFFFFF, a[i]); o[i] = m if p else 7
check("match_all", matchall, np.uint32, [np.where(block == 0, 4, a).astype(np.int32)], np.where(block == 0, 0xFFFFFFFF, 7))
def act(o):
    i = cuda.grid(1)
    if cuda.laneid % 2: o[i] = cuda.activemask()
    else: o[i] = cuda.lanemask_lt()
check("activemask, lanemask_lt", act, np.uint32, [], np.where(lane % 2, 0xAAAAAAAA, (1 << lane) - 1))
def fence(a, o): i = cuda.grid(1); o[i] = a[i]; cuda.threadfence_block(); cuda.threadfence(); cuda.threadfence_system(); cuda.nanosleep(1)
check("fences and nanosleep", fence, np.int32, [a], a)
def ats(a, o): i = cuda.grid(1); s = cuda.shared.array(4, np.uint32); s[i % 4] = 0; cuda.syncthreads(); cuda.atomic.add(s, a[i] % 4, 1); cuda.syncthreads(); o[i] = s[i % 4]
check("atomic add in shared memory", ats, np.uint32, [a.astype(np.int64)], [(a[32 * b:32 * b + 32] % 4 == l % 4).sum() for b, l in zip(block, lane)])
# cuda.syncwarp (bar.warp.sync): each thread reads what another one stored before
def ring(a, o):
    i = cuda.grid(1); s = cuda.shared.array(32, np.int32); s[cuda.laneid] = a[i]; cuda.syncwarp()
    for turn in range(3): v = s[(cuda.laneid + 1) % 32]; cuda.syncwarp(); s[cuda.laneid] = v; cuda.syncwarp()
    o[i] = s[cuda.laneid]
check("syncwarp, all threads", ring, np.int32, [a.astype(np.int32)], np.concatenate([np.roll(a[:32], -3), np.roll(a[32:], -3)]))
def halves(a, o):
    i = cuda.grid(1); s = cuda.shared.array(32, np.int32); lane = cuda.laneid
    if lane < 16: s[lane] = a[i]; cuda.syncwarp(0x0000FFFF); o[i] = s[15 - lane]
    else: s[lane] = -a[i]; cuda.syncwarp(0xFFFF0000); o[i] = s[47 - lane]
check("syncwarp, a mask for each path", halves, np.int32, [a.astype(np.int32)], np.where(lane < 16, a[np.arange(N) // 32 * 32 + 15 - lane % 16], -a[np.arange(N) // 32 * 32 + 31 - lane % 16]))
def split(a, o):
    i = cuda.grid(1); s = cuda.shared.array(32, np.int32); lane = cuda.laneid
    if lane < 16: s[lane] = a[i]; cuda.syncwarp(); o[i] = s[lane + 16]
    else: s[lane] = a[i]; cuda.syncwarp(); o[i] = s[lane - 16]
try: cuda.jit(split)[2, 32](cuda.to_device(a.astype(np.int32)), cuda.to_device(np.zeros(N, np.int32))); bad.append("split"); print("WRONG split: no message")
except NotImplementedError as error:
    ok += "cuda.syncwarp()" in str(error); print(error)
def own(a, o): i = cuda.grid(1); m = 0xFFFF if cuda.laneid < 16 else 0xFFFF0000; o[i] = cuda.ballot_sync(m, a[i] > 4) + (cuda.all_sync(m, a[i] < 9) if cuda.any_sync(m, a[i] == 3) else 0)
part = lambda v, l: v * ((np.arange(32) < 16) == (l < 16))
check("votes, a mask for each half", own, np.uint32, [a], [bits(part(a[32 * b:32 * b + 32] > 4, l)) + int(part(a[32 * b:32 * b + 32] == 3, l).any()) for b, l in zip(block, lane)])
total = cuda.reduce(lambda x, y: x + y); most = cuda.reduce(lambda x, y: x if x > y else y); r = np.random.default_rng(2)
for n in [*range(1, 130), 159, 160, 161, 255, 256, 257, 1234, 8192, 8193, 20000]:
    x = r.integers(-1000, 1000, n)
    if total(x) == x.sum() and most(x, init=-5000) == x.max(): ok += 1
    else: bad.append(f"reduce {n}"); print("WRONG reduce", n, total(x), x.sum(), most(x, init=-5000), x.max())
print("right", ok, "wrong", bad)

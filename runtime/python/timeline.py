# SPDX-License-Identifier: MIT
"""A modelled timeline of one program's copies, kernels and CPU work.

The simulator runs each call when the program makes it, one after the other, so the results are
always those of that order. This file only works out WHEN each operation would have run on a GPU
with one engine that copies to it, one that copies from it, and its SMs, and a CPU that issues
the work. The numbers it uses are declared for teaching, NOT measured properties of any GPU, link
or CPU. They are the settings below, which a program may change.

It also finds a missing wait: two operations in different streams that use the same array, at
least one of them writing it, with nothing that puts them in order. The rule is about order, not
about time, so it holds whatever the numbers are.

Pure Python, no Numba: numba-runtime.py records the operations, and tests/timeline runs this file
on its own.
"""

LINKS = {  # one direction, from each generation's specification: 16 lanes, less the encoding
    "PCIe 3.0 x16": 15.75,
    "PCIe 4.0 x16": 31.5,
    "PCIe 5.0 x16": 63.0,
}
DEFAULTS = {
    "link": "PCIe 4.0 x16",
    "copy_cost_us": 10.0,     # the fixed cost of each copy over the link
    "pageable_gbps": 20.0,    # the copy inside CPU memory, into or out of the driver's own page-locked buffer
    "kernel_us": 20.0,        # each launch: a small kernel, launch included; or "cycles": the timing model's cycles at clock_mhz
    "clock_mhz": 1410.0,      # the SM clock of the model GPU in gpgpusim.config
    "cpu_us_per_mb": 200.0,   # prepare(): the CPU's work on each MB of a piece
    "disk_gbps": 7.0,         # the read rate PCIe 4.0 NVMe drives are commonly sold at: a data sheet's figure
    "disk_latency_us": 100.0,  # the fixed cost of each read from the disk
    "direct_path": False,     # read_into_gpu: the model's direct path from the disk into GPU memory
    "fault_us": 20.0,         # managed memory: the cost of each page that moves on a fault, besides its bytes
}
NUMBERS = ("copy_cost_us", "pageable_gbps", "kernel_us", "clock_mhz", "cpu_us_per_mb", "link_gbps", "disk_gbps",
           "disk_latency_us", "fault_us")
PAGE = 64 * 1024              # managed memory moves in pages of this size
MB = 1024 * 1024
MAX_OPS = 5_000               # operations kept for one run; a longer program gets no timeline and no check
MAX_REPORTED = 2_000          # operations named in the report
MAX_VALUES = 101


class ModelError(ValueError):
    """A setting that the model cannot take. The message is for the learner."""


class Settings:
    """The declared numbers. A program sets them as attributes: model.copy_cost_us = 10."""

    def __init__(self):
        object.__setattr__(self, "_values", {})
        object.__setattr__(self, "_vary", None)
        object.__setattr__(self, "_prepare", None)
        self.reset()

    def reset(self):
        self._values.clear()
        for name, value in DEFAULTS.items():
            self._values[name] = value
        object.__setattr__(self, "_vary", None)

    def __getattr__(self, name):
        values = object.__getattribute__(self, "_values")
        if name == "link_gbps":
            return link_gbps(values["link"])
        if name in values:
            return values[name]
        raise AttributeError(f"The model has no setting {name}. Its settings are: {', '.join(sorted(DEFAULTS))}.")

    def __setattr__(self, name, value):
        self._values["link" if name == "link_gbps" else name] = checked(name, value)

    def __repr__(self):
        return "model(" + ", ".join(f"{k}={v!r}" for k, v in sorted(self._values.items())) + ")"

    def vary(self, name, start, stop, steps=11):
        """Report the timeline again for each of `steps` values of one number, from start to stop."""
        if name not in NUMBERS:
            raise ModelError(f"vary takes one of these numbers: {', '.join(NUMBERS)}.")
        if not isinstance(steps, int) or isinstance(steps, bool) or not 2 <= steps <= MAX_VALUES:
            raise ModelError(f"steps is a whole number from 2 to {MAX_VALUES}.")
        start, stop = (checked(name, value) for value in (start, stop))
        if not all(isinstance(value, float) for value in (start, stop)):
            raise ModelError("vary goes from one number to another.")
        object.__setattr__(self, "_vary", (name, start, stop, steps))

    def prepare(self, piece):
        """Stands for the CPU's work on one piece, such as reading and unpacking it. Gives the piece back."""
        nbytes = getattr(piece, "nbytes", None)
        if not isinstance(nbytes, int) or nbytes < 0:
            raise ModelError("prepare takes an array, and stands for the CPU's work on its bytes.")
        hook = object.__getattribute__(self, "_prepare")
        if hook is not None:
            hook(nbytes)
        return piece

    def values(self):
        return dict(self._values, link_gbps=self.link_gbps)


def link_gbps(link):
    return float(link) if not isinstance(link, str) else LINKS[link]


def checked(name, value):
    if name == "link":
        if isinstance(value, str):
            if value not in LINKS:
                raise ModelError(f"model.link is one of {', '.join(repr(k) for k in LINKS)}, or a speed in GB/s.")
            return value
        name = "link_gbps"
    if name == "link_gbps":
        name, positive = "link", True
    elif name not in DEFAULTS:
        raise ModelError(f"The model has no setting {name}. Its settings are: {', '.join(sorted(DEFAULTS))}.")
    else:
        positive = name in ("pageable_gbps", "clock_mhz", "disk_gbps")
    if name == "direct_path":
        if not isinstance(value, bool):
            raise ModelError("model.direct_path is True or False.")
        return value
    if name == "kernel_us" and value == "cycles":
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value in (float("inf"), float("-inf")):
        raise ModelError(f"model.{name} is a number.")
    if value < 0 or positive and value <= 0:
        raise ModelError(f"model.{name} must be {'more than 0' if positive else '0 or more'}.")
    return float(value)


class Log:
    """The operations of one run, in the order the program made them."""

    def __init__(self):
        self.ops = []
        self.order = Ordering()
        self.events = {}       # event handle -> index of its last record
        self.too_long = False

    def add(self, **op):
        if len(self.ops) >= MAX_OPS:
            self.too_long = True
            return None
        op.setdefault("reads", ())
        op.setdefault("writes", ())
        self.ops.append(op)
        self.order.add(len(self.ops) - 1, op)
        return len(self.ops) - 1

    def waited(self, i):
        """Whether the CPU has waited for op i, so far."""
        return bool(self.order.host >> i & 1)

    # The kinds. stream 0 is the legacy default stream, which waits for and holds up all others.
    def copy(self, direction, nbytes, stream, pinned, blocking, buffer, line, host=None):
        """A copy of the GPU bytes `buffer`. `host` is the CPU bytes of a copy from or to pinned memory, which
        the copy uses until it is done. A pageable copy goes through the driver's buffer and leaves them at once."""
        gpu, cpu = (buffer,), ((host,) if host is not None else ())
        rw = {"reads": cpu, "writes": gpu} if direction == "in" else {"reads": gpu, "writes": cpu}
        return self.add(kind="copy", direction=direction, bytes=int(nbytes), stream=int(stream), pinned=bool(pinned),
                        blocking=bool(blocking), line=line, **rw)

    def kernel(self, name, stream, buffers, line, cycles=None):
        # A kernel counts as reading and writing each array that it gets.
        buffers = tuple(sorted(set(buffers)))
        return self.add(kind="kernel", name=name, stream=int(stream), cycles=cycles, line=line,
                        reads=buffers, writes=buffers)

    def cpu(self, nbytes, line):
        return self.add(kind="cpu", bytes=int(nbytes), line=line)

    def read(self, nbytes, direct, buffer, file, line, managed=False):
        """A read from the disk into `buffer`: with direct the GPU array, else the CPU bytes it fills, if known;
        `managed` when they are managed memory."""
        rw = {"writes": (buffer,)} if direct or buffer else {}
        return self.add(kind="read", bytes=int(nbytes), direct=bool(direct), stream=0, file=file, line=line,
                        managed=bool(managed), **rw)

    def migrate(self, direction, pages, nbytes, stream, line):
        """Pages of managed memory that move: "in" to the GPU before a kernel in `stream` can use them, "out" to
        the CPU after the CPU waited for the kernels that wrote them."""
        return self.add(kind="migrate", direction=direction, pages=int(pages), bytes=int(nbytes),
                        stream=int(stream), line=line)

    def record(self, event, stream, line):
        return self.add(kind="record", event=int(event), stream=int(stream), line=line)

    def wait(self, stream, event, line):
        return self.add(kind="wait", event=int(event), stream=int(stream), line=line)

    def sync(self, line, stream=None, event=None):
        return self.add(kind="sync", stream=None if stream is None else int(stream),
                        event=None if event is None else int(event), line=line)


def durations(op, s):
    """(time on the CPU, time on its engine), in microseconds. The CPU's time comes before the op, except for a
    copy from the GPU, whose bytes the CPU copies out of the driver's buffer after they have arrived."""
    kind = op["kind"]
    if kind == "copy":
        engine = s["copy_cost_us"] + op["bytes"] / (s["link_gbps"] * 1e3)
        staging = 0.0 if op["pinned"] else op["bytes"] / (s["pageable_gbps"] * 1e3)
        return staging, engine
    if kind == "kernel":
        if s["kernel_us"] == "cycles":
            if op["cycles"] is None:
                raise ModelError("model.kernel_us is 'cycles', but this run has no cycles. Run it with cycles, or give "
                                 "the kernel a time in microseconds.")
            return 0.0, op["cycles"] / s["clock_mhz"]
        return 0.0, s["kernel_us"]
    if kind == "cpu":
        return op["bytes"] / MB * s["cpu_us_per_mb"], 0.0
    if kind == "migrate":
        return 0.0, op["pages"] * s["fault_us"] + op["bytes"] / (s["link_gbps"] * 1e3)
    if kind == "read":
        # Through the CPU, the bytes come into the CPU's own cache of the file, and the CPU then copies them
        # into the program's memory. On the direct path the disk writes into GPU memory over the link.
        gbps = min(s["disk_gbps"], s["link_gbps"]) if op["direct"] else s["disk_gbps"]
        after = 0.0 if op["direct"] else op["bytes"] / (s["pageable_gbps"] * 1e3)
        return after, s["disk_latency_us"] + op["bytes"] / (gbps * 1e3)
    return 0.0, 0.0


ENGINE = {"in": "to the GPU", "out": "from the GPU"}


def simulate(ops, s):
    """Times for each op, the busy time of each engine, and what the SMs waited for."""
    host = 0.0
    times = [(0.0, 0.0)] * len(ops)
    held = [None] * len(ops)   # what set the start of each copy and kernel: "host", an op's index, or None
    stream_last = {}           # stream -> index of the op that it waits for next: its last op, or an event's
    null_last = None           # the same for stream 0
    engine_last = {"disk": None, "to the GPU": None, "from the GPU": None, "SMs": None}
    busy = {"cpu": 0.0, "disk": 0.0, "to the GPU": 0.0, "from the GPU": 0.0, "SMs": 0.0}
    event_op = {}              # event -> index of the op its last record waits for
    host_spans = []            # (start, end, None) while the CPU works; (start, end, i) while it waits for op i
    cpu_of = {}                # op index -> (start, end) of the CPU's own work for it
    gaps = []                  # (start, end, kernel index): the SMs had nothing to do before that kernel
    end = lambda i: times[i][1] if i is not None else 0.0

    def latest(indices):
        indices = [i for i in indices if i is not None]
        return max(indices, key=end) if indices else None

    def ready_for(stream):
        return latest([stream_last.get(stream), null_last]) if stream else latest([null_last, *stream_last.values()])

    def cpu_work(span, i):
        nonlocal host
        if span > 0:
            cpu_of[i] = (host, host + span)
            host_spans.append((host, host + span, None))
            busy["cpu"] += span
            host += span

    def host_waits(i):
        nonlocal host
        if i is not None and end(i) > host:
            host_spans.append((host, end(i), i))
            host = end(i)

    for i, op in enumerate(ops):
        kind = op["kind"]
        if kind == "cpu":
            start = host
            cpu_work(durations(op, s)[0], i)
            times[i] = (start, host)
        elif kind in ("copy", "kernel") or kind == "migrate" and op["direction"] == "in":
            # Pages that move to the GPU hold up the kernel after them in the stream, as a copy would.
            stream = op["stream"]
            staging, work = durations(op, s)
            # To the GPU, the CPU first copies the bytes into the driver's buffer. From the GPU, it copies them out
            # of it once they have arrived, so its part comes after the copy.
            back = kind == "copy" and op["direction"] == "out"
            if not back:
                cpu_work(staging, i)
            engine = "SMs" if kind == "kernel" else ENGINE[op["direction"]]
            ready, before = ready_for(stream), engine_last[engine]
            start = max(host, end(ready), end(before))
            held[i] = None if start == 0 else "host" if start == host else ready if end(ready) >= end(before) else before
            if kind == "kernel" and start > end(engine_last["SMs"]):
                gaps.append((end(engine_last["SMs"]), start, i))
            times[i] = (start, start + work)
            busy[engine] += work
            engine_last[engine] = i
            stream_last[stream] = i
            if stream == 0:
                null_last = i
            if kind == "copy" and (op["blocking"] or not op["pinned"]):
                host_waits(i)   # in this model a copy from pageable memory always waits
            if back:
                cpu_work(staging, i)
        elif kind == "migrate":
            # Pages that move to the CPU: the CPU touches them after its wait, and waits for them.
            _, work = durations(op, s)
            start = max(host, end(engine_last["from the GPU"]))
            held[i] = "host"
            times[i] = (start, start + work)
            busy["from the GPU"] += work
            engine_last["from the GPU"] = i
            host_waits(i)
        elif kind == "read":
            # The program waits for a read, on either route. A read is in no stream: like the call it stands
            # for, it does not wait for the GPU's earlier work, so a program has to wait for that itself.
            after, work = durations(op, s)
            start = max(host, end(engine_last["disk"]))
            held[i] = None if start == 0 else "host" if start == host else engine_last["disk"]
            times[i] = (start, start + work)
            busy["disk"] += work
            engine_last["disk"] = i
            host_waits(i)
            cpu_work(after, i)
        elif kind == "record":
            # The GPU reaches an event once the CPU has issued it and the stream's earlier work is done.
            ready = ready_for(op["stream"])
            at = max(host, end(ready))
            held[i] = "host" if at == host and at > 0 else ready
            event_op[op["event"]] = i
            times[i] = (at, at)
            if op["stream"] == 0:
                stream_last[0] = null_last = i
        elif kind == "wait":
            at = event_op.get(op["event"])
            stream_last[op["stream"]] = latest([stream_last.get(op["stream"]), at])
            if op["stream"] == 0:
                null_last = latest([null_last, at])
            times[i] = (end(at),) * 2
        elif kind == "sync":
            if op["event"] is not None:
                host_waits(event_op.get(op["event"]))
            elif op["stream"]:
                host_waits(stream_last.get(op["stream"]))   # its work already waited for earlier work of stream 0
            else:
                host_waits(ready_for(0))
            times[i] = (host, host)
    last = latest([null_last, *stream_last.values()])
    total = max(host, end(last))
    events = {e: end(i) for e, i in event_op.items()}
    return {"times": times, "total": total, "busy": busy, "waited": blame(ops, times, held, host_spans, gaps),
            "events": events, "cpu": cpu_of}


def blame(ops, times, held, host_spans, gaps):
    """Split the time that the SMs waited by its cause, along the chain of what held each op up: the CPU
    working (prepare, or the copy of pageable memory into or out of the driver's buffer), a copy running, or a wait."""
    import bisect
    starts = [span[0] for span in host_spans]
    waited = {"cpu": 0.0, "disk": 0.0, "copy": 0.0, "wait": 0.0}
    work = [(lo, hi, held[i]) for lo, hi, i in gaps]
    while work:
        lo, hi, by = work.pop()
        if hi - lo <= 1e-12:
            continue
        if by is None:
            waited["wait"] += hi - lo
        elif by == "host":
            k = max(bisect.bisect_right(starts, lo) - 1, 0)
            covered = lo
            while k < len(host_spans) and host_spans[k][0] < hi:
                a, b, i = host_spans[k]
                a, b = max(a, lo), min(b, hi)
                if b > a:
                    if i is None:
                        waited["cpu"] += b - a
                    else:
                        work.append((a, b, ("span", i)))
                    covered = max(covered, b)
                k += 1
            if hi > covered:
                waited["wait"] += hi - covered
        else:
            i = by[1] if isinstance(by, tuple) else by
            start, end = times[i]
            inside = max(lo, start)
            if hi > inside:
                kind = ops[i]["kind"]
                waited[{"copy": "copy", "migrate": "copy", "cpu": "cpu", "read": "disk"}.get(kind, "wait")] += hi - inside
            if start > lo:
                work.append((lo, min(start, hi), held[i] if ops[i]["kind"] != "cpu" else "host"))
    return waited


class Ordering:
    """For each op in turn, the set of ops that are surely done before it starts, as a bit set; and the ops
    the CPU has waited for so far (`host`)."""

    def __init__(self):
        self.stream = {}       # stream -> ops up to and including its last op
        self.null = 0
        self.all = 0           # every op so far
        self.host = 0          # ops the CPU has waited for
        self.event = {}

    def add(self, i, op):
        kind = op["kind"]
        if kind in ("copy", "kernel") or kind == "migrate" and op["direction"] == "in":
            stream = op["stream"]
            pre = (self.stream.get(stream, 0) | self.null if stream else self.all) | self.host
            mine = pre | (1 << i)
            self.stream[stream] = mine
            if stream == 0:
                self.null = mine
            if kind == "copy" and returns_when_done(op):
                self.host |= mine
        elif kind in ("read", "migrate"):
            pre = self.host
            self.host |= pre | (1 << i)
        elif kind == "record":
            stream = op["stream"]
            pre = self.stream.get(stream, 0) | self.null if stream else self.all | self.host
            self.event[op["event"]] = pre
            if not stream:
                self.stream[0] = self.null = pre | (1 << i)
        elif kind == "wait":
            stream = op["stream"]
            self.stream[stream] = self.stream.get(stream, 0) | self.event.get(op["event"], 0)
            pre = self.stream[stream]
        elif kind == "sync":
            if op["event"] is not None:
                self.host |= self.event.get(op["event"], 0)
            elif op["stream"]:
                self.host |= self.stream.get(op["stream"], 0)
            else:
                self.host |= self.all
            pre = self.host
        else:
            pre = self.host
        self.all |= 1 << i
        return pre


def ordering(ops):
    """For each op, the set of ops that are surely done before it starts, as a bit set."""
    order = Ordering()
    return [order.add(i, op) for i, op in enumerate(ops)]


def returns_when_done(op):
    """Whether the call returns only after the copy is done, on a real GPU too (the CUDA Runtime API's
    "API synchronization behavior"). A copy to the GPU from pageable memory returns once the data is in
    the driver's buffer, before it reaches the GPU."""
    if op["direction"] == "out":
        return op["blocking"] or not op["pinned"]
    return op["blocking"] and op["pinned"]


def missing_waits(ops):
    """Pairs (earlier, later) of ops that use one array, one of them writing, with no order between them.
    Two kernels are not compared: a kernel counts as writing every array it gets, and two kernels that
    only read one array would be reported."""
    before = ordering(ops)
    uses = []                  # (low, high, op index, writes)
    found = []
    for i, op in enumerate(ops):
        if op["kind"] not in ("copy", "kernel", "read"):
            continue
        for place in set(op["reads"]) | set(op["writes"]):
            writes = place in op["writes"]
            low, high = span(place)
            for other_low, other_high, j, other_writes in uses:
                if other_high <= low or high <= other_low or not (writes or other_writes) or before[i] >> j & 1:
                    continue
                if op["kind"] == "kernel" and ops[j]["kind"] == "kernel":
                    continue
                if not found or found[-1][:2] != (j, i):
                    found.append((j, i, place))
            uses.append((low, high, i, writes))
    return found


def span(place):
    """The addresses that a use covers: (low, high), or one number for a whole array."""
    return tuple(place) if isinstance(place, tuple) else (place, place + 1)


def describe_op(op, names):
    if op["kind"] == "read":
        into = "the GPU" if op["direct"] else "managed memory" if op.get("managed") else "a pinned buffer"
        return f"a read from the disk into {into}"
    what = (("a copy to the GPU" if op["direction"] == "in" else "a copy back from the GPU") if op["kind"] == "copy"
            else f"the kernel {op['name']}")
    return what + (f" in stream {names.get(op['stream'], op['stream'])}" if op["stream"] else " in the default stream")


def stream_names(ops):
    """Streams by the order of their first use: 1, 2, ... Their handles mean nothing to a learner."""
    names = {}
    for op in ops:
        stream = op.get("stream")
        if stream and stream not in names:
            names[stream] = len(names) + 1
    return names


def missing_wait_text(ops, pair, filename):
    j, i, _ = pair
    a, b, names = ops[j], ops[i], stream_names(ops)
    return (f"{filename}, lines {a['line']} and {b['line']}: {describe_op(a, names)} and {describe_op(b, names)} use the same array, "
            "and nothing makes the second wait for the first. On a real GPU they may overlap, so the second can find "
            "old values in the array, new ones, or a mix, and differently from one run to the next. The simulated GPU ran them one after "
            "the other, so the output looks right, but the program is wrong. " + (
                "A read from the disk is in no stream: synchronize the stream before the read." if "read" in (a["kind"], b["kind"])
                else "Record an event after the first and make the stream of the second wait for it, or put both in the same stream."))


def stated(s):
    return {k: s[k] for k in ("link", "link_gbps", *DEFAULTS)}


def summary(ops, s):
    result = simulate(ops, s)
    total = result["total"]
    engines = [{"engine": name, "busyUs": busy, "idleUs": total - busy} for name, busy in result["busy"].items()]
    return result, {"totalUs": total, "engines": engines, "gpuWaitedUs": result["waited"]}


SHOWN = ("copy", "kernel", "cpu", "read", "migrate")   # the kinds that a report names


def report(log, settings):
    """The timelineReport of a run."""
    if log.too_long:
        return {"version": 1, "tooLong": True, "maxOps": MAX_OPS}
    s = settings.values()
    result, head = summary(log.ops, s)
    names = stream_names(log.ops)
    shown = []
    for i, (op, (start, end)) in enumerate(zip(log.ops, result["times"])):
        if op["kind"] not in SHOWN:
            continue
        if len(shown) == MAX_REPORTED:
            break
        entry = {"kind": op["kind"], "line": op["line"], "startUs": start, "endUs": end}
        if op["kind"] != "cpu" and i in result["cpu"]:
            entry["cpuUs"] = list(result["cpu"][i])
        if op["kind"] == "copy":
            entry.update(direction=op["direction"], bytes=op["bytes"], stream=names.get(op["stream"], 0), pinned=op["pinned"])
        elif op["kind"] == "kernel":
            entry.update(name=op["name"], stream=names.get(op["stream"], 0))
        elif op["kind"] == "read":
            entry.update(bytes=op["bytes"], file=op["file"], route="direct" if op["direct"] else "cpu")
        elif op["kind"] == "migrate":
            entry.update(direction=op["direction"], bytes=op["bytes"], pages=op["pages"])
            if op["direction"] == "in":
                entry["stream"] = names.get(op["stream"], 0)
        else:
            entry.update(bytes=op["bytes"])
        shown.append(entry)
    out = {"version": 1, "model": stated(s), **head, "ops": shown,
           "opsCut": sum(op["kind"] in SHOWN for op in log.ops) > MAX_REPORTED}
    vary = object.__getattribute__(settings, "_vary")
    if vary:
        name, start, stop, steps = vary
        rows = []
        for k in range(steps):
            value = start + (stop - start) * k / (steps - 1)
            other = dict(s)
            if name == "link_gbps":
                other["link"], other["link_gbps"] = value, value
            else:
                other[name] = value
            rows.append({"value": value, **summary(log.ops, other)[1]})
        out["vary"] = {"name": name, "set": s[name], "values": rows}
    return out


def elapsed_ms(log, settings, start_event, end_event):
    """cuda.event_elapsed_time in this model, from the operations so far."""
    events = simulate(log.ops, settings.values())["events"]
    if start_event not in events or end_event not in events:
        return None
    return (events[end_event] - events[start_event]) / 1000.0


def disk_report(reads, cut):
    """diskReport: each read from the simulated disk, and the route its bytes took."""
    return {"version": 1, "reads": reads, "readsCut": cut}


def copy_report(copies):
    """copyReport: the program's copies between the CPU and each GPU, by direction."""
    links = []
    for (source, target), (count, nbytes, pageable) in sorted(copies.items(), key=str):
        links.append({"from": source, "to": target, "copies": count, "bytes": nbytes, "pageable": pageable})
    return {"version": 1, "links": links}

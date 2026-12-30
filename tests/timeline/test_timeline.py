# SPDX-License-Identifier: MIT
"""The modelled timeline of runtime/python/timeline.py, without a browser.

    python3 -B -m unittest discover -s tests/timeline
"""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("timeline", HERE.parent.parent / "runtime/python/timeline.py")
timeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timeline)

KB, MB = 1024, 1024 * 1024
S1, S2 = 0x1111, 0x2222        # two stream handles, as a driver gives them


def model(**values):
    settings = timeline.Settings()
    for name, value in values.items():
        setattr(settings, name, value)
    return settings


def total(log, settings):
    return timeline.report(log, settings)["totalUs"]


def many_small():
    log = timeline.Log()
    for k in range(1000):
        log.copy("in", 4 * KB, 0, pinned=False, blocking=True, buffer=k, line=5)
    log.kernel("work", 0, range(1000), line=6)
    return log


def one_large(pinned=False):
    log = timeline.Log()
    log.copy("in", 1000 * 4 * KB, 0, pinned=pinned, blocking=True, buffer=0, line=5)
    log.kernel("work", 0, [0], line=6)
    return log


def pieces(streams, prepare=False, wait=True, piece=4 * MB, count=4):
    """count pieces, each copied in, worked on and copied back, in turn over the given streams."""
    log = timeline.Log()
    for k in range(count):
        stream = streams[k % len(streams)]
        if prepare:
            log.cpu(piece, line=3)
        log.copy("in", piece, stream, pinned=True, blocking=False, buffer=k, line=4)
        log.kernel("work", stream, [k], line=5)
        log.copy("out", piece, stream, pinned=True, blocking=False, buffer=k, line=6)
    log.sync(line=7)
    return log


class Copies(unittest.TestCase):
    def test_the_fixed_cost_of_each_copy_adds_up(self):
        s = model(copy_cost_us=10, kernel_us=200, pageable_gbps=1e9)
        bytes_us = 1000 * 4 * KB / 31.5e3
        self.assertAlmostEqual(total(many_small(), s), 1000 * 10 + bytes_us + 200, places=3)
        self.assertAlmostEqual(total(one_large(), s), 10 + bytes_us + 200, places=3)

    def test_with_no_fixed_cost_the_same_bytes_take_the_same_time(self):
        s = model(copy_cost_us=0, kernel_us=200, pageable_gbps=1e9)
        self.assertAlmostEqual(total(many_small(), s), total(one_large(), s), places=6)

    def test_pageable_memory_costs_one_more_copy_inside_the_cpu(self):
        log = timeline.Log()
        log.copy("in", 4 * MB, 0, pinned=False, blocking=True, buffer=0, line=1)
        pinned = timeline.Log()
        pinned.copy("in", 4 * MB, 0, pinned=True, blocking=True, buffer=0, line=1)
        s = model(pageable_gbps=20)
        self.assertAlmostEqual(total(log, s) - total(pinned, s), 4 * MB / 20e3, places=6)

    def test_a_copy_back_to_pageable_memory_copies_inside_the_cpu_after_the_bytes_arrive(self):
        # The CPU copies the bytes out of the driver's buffer once the copy over the link has brought them,
        # so a kernel before the copy cannot hide that work.
        log = timeline.Log()
        log.kernel("work", 0, [0], line=1)
        log.copy("out", 4 * MB, 0, pinned=False, blocking=True, buffer=0, line=2)
        s = model(copy_cost_us=10, kernel_us=100, pageable_gbps=20)
        copy = next(op for op in timeline.report(log, s)["ops"] if op["kind"] == "copy")
        self.assertAlmostEqual(copy["startUs"], 100, places=6)
        self.assertEqual(copy["cpuUs"], [copy["endUs"], copy["endUs"] + 4 * MB / 20e3])
        self.assertAlmostEqual(total(log, s), 100 + 10 + 4 * MB / 31.5e3 + 4 * MB / 20e3, places=6)

    def test_the_link_sets_the_time_of_the_bytes(self):
        self.assertAlmostEqual(total(one_large(pinned=True), model(link="PCIe 3.0 x16", copy_cost_us=0, kernel_us=0)),
                               4000 * KB / 15.75e3, places=6)
        self.assertAlmostEqual(total(one_large(pinned=True), model(link=63, copy_cost_us=0, kernel_us=0)),
                               4000 * KB / 63e3, places=6)


class Streams(unittest.TestCase):
    def test_two_streams_take_less_time_than_one(self):
        s = model(copy_cost_us=10, kernel_us=300)
        one, two = total(pieces([S1]), s), total(pieces([S1, S2]), s)
        self.assertLess(two, one * 0.8)

    def test_copies_from_pageable_memory_do_not_overlap(self):
        log = timeline.Log()
        for k, stream in enumerate([S1, S2, S1, S2]):
            log.copy("in", 4 * MB, stream, pinned=False, blocking=False, buffer=k, line=4)
            log.kernel("work", stream, [k], line=5)
        log.sync(line=7)
        s = model(copy_cost_us=10, kernel_us=300, pageable_gbps=1e9)
        copy = 10 + 4 * MB / 31.5e3
        # The CPU waits for each copy, so the next copy starts only after it; the kernels still overlap
        # with the next copy, but the copies form one chain.
        self.assertGreaterEqual(total(log, s), 4 * copy + 300 - 1e-6)

    def test_when_the_cpu_is_slowest_more_streams_change_nothing(self):
        s = model(copy_cost_us=10, kernel_us=100, cpu_us_per_mb=2000)
        one, two = total(pieces([S1], prepare=True), s), total(pieces([S1, S2], prepare=True), s)
        self.assertLess(abs(one - two) / one, 0.05)
        result = timeline.report(pieces([S1, S2], prepare=True), s)
        waited = result["gpuWaitedUs"]
        self.assertGreater(waited["cpu"], waited["copy"])

    def test_the_default_stream_waits_for_all_others(self):
        log = timeline.Log()
        log.copy("in", 4 * MB, S1, pinned=True, blocking=False, buffer=0, line=1)
        log.kernel("work", 0, [1], line=2)
        result = timeline.report(log, model(copy_cost_us=0, kernel_us=50))
        copy, kernel = result["ops"]
        self.assertGreaterEqual(kernel["startUs"], copy["endUs"])

    def test_an_event_after_cpu_work_is_reached_when_the_cpu_issues_it(self):
        log = timeline.Log()
        log.record(1, 0, line=3)
        log.cpu(MB, line=4)
        log.record(2, 0, line=5)
        log.sync(line=6, event=2)
        self.assertAlmostEqual(timeline.elapsed_ms(log, model(cpu_us_per_mb=1000), 1, 2), 1.0)

    def test_streams_are_numbered_by_their_first_use(self):
        ops = timeline.report(pieces([S2, S1]), model())["ops"]
        self.assertEqual([op["stream"] for op in ops[:6]], [1, 1, 1, 2, 2, 2])

    def test_vary_gives_the_time_for_each_value(self):
        s = model(kernel_us=200)
        s.vary("copy_cost_us", 0, 50, steps=11)
        result = timeline.report(many_small(), s)
        values = result["vary"]["values"]
        self.assertEqual([round(v["value"]) for v in values], list(range(0, 51, 5)))
        slopes = {round((b["totalUs"] - a["totalUs"]) / (b["value"] - a["value"]), 6) for a, b in zip(values, values[1:])}
        self.assertEqual(slopes, {1000.0})
        self.assertEqual(result["vary"]["set"], 10.0)

    def test_event_elapsed_time_is_the_modelled_time(self):
        log = timeline.Log()
        log.record(1, 0, line=1)
        log.copy("in", 4 * MB, 0, pinned=True, blocking=True, buffer=0, line=2)
        log.record(2, 0, line=3)
        ms = timeline.elapsed_ms(log, model(copy_cost_us=10), 1, 2)
        self.assertAlmostEqual(ms, (10 + 4 * MB / 31.5e3) / 1000, places=9)


class MissingWait(unittest.TestCase):
    def race(self, between=()):
        log = timeline.Log()
        log.copy("in", 4 * MB, S1, pinned=True, blocking=False, buffer=7, line=10)
        for step in between:
            step(log)
        log.kernel("work", S2, [7], line=11)
        return log

    def test_a_kernel_that_reads_an_array_still_being_copied_is_found(self):
        found = timeline.missing_waits(self.race().ops)
        self.assertEqual([(a, b) for a, b, _ in found], [(0, 1)])
        text = timeline.missing_wait_text(self.race().ops, found[0], "main.py")
        self.assertIn("lines 10 and 11", text)
        self.assertIn("in stream 1", text)
        self.assertIn("in stream 2", text)

    def test_it_is_found_whatever_the_numbers(self):
        log = self.race()
        for s in (model(copy_cost_us=0, link=1e6), model(copy_cost_us=1e6)):
            self.assertEqual(len(timeline.missing_waits(log.ops)), 1)
            timeline.report(log, s)

    def test_an_event_and_a_wait_put_them_in_order(self):
        log = self.race([lambda l: l.record(1, S1, line=10), lambda l: l.wait(S2, 1, line=10)])
        self.assertEqual(timeline.missing_waits(log.ops), [])

    def test_waiting_for_the_stream_puts_them_in_order(self):
        self.assertEqual(timeline.missing_waits(self.race([lambda l: l.sync(line=10, stream=S1)]).ops), [])
        self.assertEqual(timeline.missing_waits(self.race([lambda l: l.sync(line=10)]).ops), [])

    def test_an_event_recorded_before_the_copy_does_not(self):
        log = timeline.Log()
        log.record(1, S1, line=9)
        log.copy("in", 4 * MB, S1, pinned=True, blocking=False, buffer=7, line=10)
        log.wait(S2, 1, line=10)
        log.kernel("work", S2, [7], line=11)
        self.assertEqual(len(timeline.missing_waits(log.ops)), 1)

    def test_one_stream_is_in_order(self):
        log = timeline.Log()
        log.copy("in", 4 * MB, S1, pinned=True, blocking=False, buffer=7, line=10)
        log.kernel("work", S1, [7], line=11)
        log.copy("out", 4 * MB, S1, pinned=True, blocking=False, buffer=7, line=12)
        self.assertEqual(timeline.missing_waits(log.ops), [])

    def test_a_copy_back_while_another_stream_still_writes_is_found(self):
        log = timeline.Log()
        log.kernel("work", S1, [7], line=10)
        log.copy("out", 4 * MB, S2, pinned=True, blocking=False, buffer=7, line=11)
        self.assertEqual(len(timeline.missing_waits(log.ops)), 1)

    # A read from the disk into a pinned buffer that a copy in a stream may still be reading.
    def buffer_race(self, between=(), pinned=True):
        log = timeline.Log()
        host = (100, 100 + 4 * MB) if pinned else None
        log.copy("in", 4 * MB, S1, pinned=pinned, blocking=False, buffer=7, line=10, host=host)
        for step in between:
            step(log)
        log.read(4 * MB, False, (100, 100 + 4 * MB), "1.bin", line=12)
        return log

    def test_a_read_into_a_pinned_buffer_that_a_copy_still_reads_is_found(self):
        log = self.buffer_race()
        found = timeline.missing_waits(log.ops)
        self.assertEqual([(a, b) for a, b, _ in found], [(0, 1)])
        text = timeline.missing_wait_text(log.ops, found[0], "main.py")
        self.assertIn("lines 10 and 12", text)
        self.assertIn("a read from the disk into a pinned buffer", text)
        self.assertIn("synchronize the stream before the read", text)

    def test_waiting_for_the_copy_before_the_read_puts_them_in_order(self):
        self.assertEqual(timeline.missing_waits(self.buffer_race([lambda l: l.sync(line=11, stream=S1)]).ops), [])
        self.assertEqual(timeline.missing_waits(self.buffer_race([lambda l: l.sync(line=11)]).ops), [])

    def test_a_pageable_copy_leaves_the_cpu_bytes_at_once(self):
        self.assertEqual(timeline.missing_waits(self.buffer_race(pinned=False).ops), [])

    def test_a_read_into_another_buffer_is_not_a_race(self):
        log = timeline.Log()
        log.copy("in", 4 * MB, S1, pinned=True, blocking=False, buffer=7, line=10, host=(100, 100 + 4 * MB))
        log.read(4 * MB, False, (100 + 4 * MB, 100 + 8 * MB), "1.bin", line=12)
        self.assertEqual(timeline.missing_waits(log.ops), [])

    def test_a_copy_back_into_a_pinned_buffer_then_a_read_into_it_is_found(self):
        log = timeline.Log()
        log.copy("out", 4 * MB, S1, pinned=True, blocking=False, buffer=7, line=10, host=(100, 100 + 4 * MB))
        log.read(4 * MB, False, (100, 100 + 4 * MB), "1.bin", line=12)
        self.assertEqual(len(timeline.missing_waits(log.ops)), 1)

    def test_two_kernels_are_not_compared(self):
        log = timeline.Log()
        log.kernel("a", S1, [7], line=10)
        log.kernel("b", S2, [7], line=11)
        self.assertEqual(timeline.missing_waits(log.ops), [])

    def test_different_arrays_do_not_meet(self):
        log = timeline.Log()
        log.copy("in", 4 * MB, S1, pinned=True, blocking=False, buffer=7, line=10)
        log.kernel("work", S2, [8], line=11)
        self.assertEqual(timeline.missing_waits(log.ops), [])


def from_disk(direct, through_cpu=True):
    """A program that reads 16 MB from the disk and runs one kernel on it. Through the CPU the read is
    followed by the program's own copy to the GPU, from pageable memory; on the direct path there is none."""
    log = timeline.Log()
    log.read(16 * MB, direct, 0, "data.bin", line=4)
    if not direct and through_cpu:
        log.copy("in", 16 * MB, 0, pinned=False, blocking=True, buffer=0, line=5)
    log.kernel("work", 0, [0], line=6)
    return log


class Disk(unittest.TestCase):
    def test_the_path_through_the_cpu_moves_the_bytes_twice_with_a_cpu_stage(self):
        r = timeline.report(from_disk(False), model())
        kinds = [(op["kind"], op.get("route")) for op in r["ops"]]
        self.assertEqual(kinds, [("read", "cpu"), ("copy", None), ("kernel", None)])
        self.assertEqual(sum(op["bytes"] for op in r["ops"] if op["kind"] in ("read", "copy")), 32 * MB)
        cpu = {e["engine"]: e["busyUs"] for e in r["engines"]}["cpu"]
        self.assertAlmostEqual(cpu, 2 * 16 * MB / 20e3)   # out of the file's cache, and into the driver's buffer
        self.assertGreater(r["gpuWaitedUs"]["cpu"], 0)
        self.assertGreater(r["gpuWaitedUs"]["disk"], 0)

    def test_each_op_gives_the_cpu_time_it_took(self):
        ops = timeline.report(from_disk(False), model())["ops"]
        read, copy = ops[0], ops[1]
        self.assertAlmostEqual(read["cpuUs"][0], read["endUs"])          # out of the file's cache, after the read
        self.assertAlmostEqual(read["cpuUs"][1] - read["cpuUs"][0], 16 * MB / 20e3)
        self.assertAlmostEqual(copy["cpuUs"][1], copy["startUs"])        # into the driver's buffer, before the copy
        self.assertNotIn("cpuUs", timeline.report(from_disk(True), model())["ops"][0])

    def test_the_direct_path_has_one_crossing_and_no_cpu_stage(self):
        r = timeline.report(from_disk(True), model())
        self.assertEqual([(op["kind"], op.get("route")) for op in r["ops"]], [("read", "direct"), ("kernel", None)])
        self.assertEqual({e["engine"]: e["busyUs"] for e in r["engines"]}["cpu"], 0.0)
        self.assertEqual(r["gpuWaitedUs"]["cpu"], 0.0)

    def test_the_total_changes_by_the_cpu_stage_and_the_copy(self):
        s = model(copy_cost_us=0)
        through, direct = total(from_disk(False), s), total(from_disk(True), s)
        cpu = 2 * 16 * MB / 20e3
        copy = 16 * MB / 31.5e3
        self.assertAlmostEqual(through - direct, cpu + copy, places=6)

    def test_the_disk_sets_the_time_of_a_read(self):
        s = model(disk_latency_us=0)
        self.assertAlmostEqual(timeline.report(from_disk(True), s)["engines"][1]["busyUs"], 16 * MB / 7e3)
        s.disk_gbps = 3.5
        self.assertAlmostEqual(timeline.report(from_disk(True), s)["engines"][1]["busyUs"], 2 * 16 * MB / 7e3)

    def test_a_direct_read_is_no_faster_than_the_link(self):
        s = model(disk_latency_us=0, disk_gbps=1000, link=10)
        self.assertAlmostEqual(timeline.report(from_disk(True), s)["engines"][1]["busyUs"], 16 * MB / 10e3)

    def test_a_read_into_an_array_a_kernel_still_uses_is_a_missing_wait(self):
        log = timeline.Log()
        log.kernel("work", S1, [0], line=4)
        log.read(MB, True, 0, "data.bin", line=5)
        races = timeline.missing_waits(log.ops)
        self.assertEqual([(log.ops[a]["line"], log.ops[b]["line"]) for a, b, _ in races], [(4, 5)])
        self.assertIn("synchronize the stream before the read", timeline.missing_wait_text(log.ops, races[0], "main.py"))
        log = timeline.Log()
        log.kernel("work", S1, [0], line=4)
        log.sync(line=5, stream=S1)
        log.read(MB, True, 0, "data.bin", line=6)
        self.assertEqual(timeline.missing_waits(log.ops), [])

    def test_direct_path_is_true_or_false(self):
        with self.assertRaises(timeline.ModelError):
            model(direct_path=1)
        self.assertIs(model(direct_path=True).direct_path, True)


class Review(unittest.TestCase):
    """Cases a review found."""

    def test_a_stream_sync_does_not_wait_for_later_work_of_stream_0(self):
        log = timeline.Log()
        log.kernel("a", S1, [(0, 100)], line=3)
        log.kernel("b", 0, [(200, 300)], line=4)
        log.sync(line=5, stream=S1)
        log.read(MB, True, (200, 300), "data.bin", line=6)
        r = timeline.report(log, model(kernel_us=100, disk_latency_us=0, disk_gbps=1e9))
        self.assertAlmostEqual(r["ops"][2]["startUs"], 100.0)          # after a, not after b
        self.assertEqual([(log.ops[a]["line"], log.ops[b]["line"]) for a, b, _ in timeline.missing_waits(log.ops)], [(4, 6)])

    def test_a_record_on_stream_0_holds_up_the_other_streams(self):
        log = timeline.Log()
        log.kernel("a", S1, [(0, 100)], line=3)
        log.record(1, 0, line=4)
        log.copy("out", 100, S2, pinned=True, blocking=False, buffer=(0, 100), line=5)
        self.assertEqual(timeline.missing_waits(log.ops), [])
        ops = timeline.report(log, model())["ops"]
        self.assertGreaterEqual(ops[1]["startUs"], ops[0]["endUs"])

    def test_pieces_of_one_array_that_do_not_overlap_are_separate(self):
        log = timeline.Log()
        log.copy("in", 100, S1, pinned=True, blocking=False, buffer=(0, 100), line=3)
        log.copy("in", 100, S2, pinned=True, blocking=False, buffer=(100, 200), line=4)
        self.assertEqual(timeline.missing_waits(log.ops), [])
        log.kernel("a", S2, [(50, 150)], line=5)
        self.assertEqual([(log.ops[a]["line"], log.ops[b]["line"]) for a, b, _ in timeline.missing_waits(log.ops)], [(3, 5)])

    def test_link_gbps_sets_the_link(self):
        s = model()
        s.link_gbps = 50
        self.assertEqual(s.link_gbps, 50.0)
        self.assertAlmostEqual(total(one_large(pinned=True), model(link_gbps=50, copy_cost_us=0, kernel_us=0)), 4000 * KB / 50e3)

    def test_ops_counts_only_what_a_learner_sees(self):
        log = timeline.Log()
        for k in range(timeline.MAX_REPORTED + 10):
            log.record(k, 0, line=3)
        log.kernel("a", 0, [0], line=4)
        r = timeline.report(log, model())
        self.assertEqual([len(r["ops"]), r["opsCut"]], [1, False])


class Managed(unittest.TestCase):
    """Pages of managed memory that move, as numba-runtime.py logs them."""

    def turns(self, steps=2):
        log = timeline.Log()
        for k in range(steps):
            log.migrate("in", 64, 4 * MB, S1, line=4)
            log.kernel("work", S1, [(0, 4 * MB)], line=4)
            log.sync(line=5)
            log.migrate("out", 64, 4 * MB, 0, line=5)
        return log

    def test_pages_cost_a_fault_each_and_their_bytes_over_the_link(self):
        s = model(fault_us=20, link=32.0)
        ops = timeline.report(self.turns(1), s)["ops"]
        self.assertEqual([(o["kind"], o.get("direction")) for o in ops],
                         [("migrate", "in"), ("kernel", None), ("migrate", "out")])
        move = 64 * 20 + 4 * MB / 32e3
        self.assertAlmostEqual(ops[0]["endUs"], move)
        self.assertAlmostEqual(ops[1]["startUs"], move)    # the kernel waits for its pages
        self.assertAlmostEqual(ops[2]["startUs"], ops[1]["endUs"])
        self.assertAlmostEqual(ops[2]["endUs"] - ops[2]["startUs"], move)
        self.assertEqual((ops[0]["pages"], ops[0]["bytes"], ops[0]["stream"]), (64, 4 * MB, 1))
        self.assertNotIn("stream", ops[2])

    def test_the_cpu_waits_for_pages_that_come_back(self):
        log = self.turns(1)
        log.cpu(MB, line=6)
        report = timeline.report(log, model(fault_us=20, cpu_us_per_mb=100))
        self.assertAlmostEqual(report["ops"][3]["startUs"], report["ops"][2]["endUs"])
        self.assertAlmostEqual(report["totalUs"], report["ops"][2]["endUs"] + 100)

    def test_the_sms_waiting_for_pages_count_as_copies(self):
        waited = timeline.report(self.turns(2), model(fault_us=20))["gpuWaitedUs"]
        self.assertGreater(waited["copy"], 0)
        self.assertEqual(waited["cpu"] + waited["disk"], 0)

    def test_fault_us_can_vary(self):
        s = model()
        s.vary("fault_us", 0, 40, steps=3)
        rows = timeline.report(self.turns(2), s)["vary"]["values"]
        # 4 moves of 64 pages: each microsecond more per fault adds 256.
        self.assertAlmostEqual(rows[2]["totalUs"] - rows[1]["totalUs"], 20 * 256)
        with self.assertRaises(timeline.ModelError):
            s.fault_us = -1

    def test_a_kernel_after_pages_came_back_is_in_order(self):
        self.assertEqual(timeline.missing_waits(self.turns(2).ops), [])

    def test_a_wait_for_one_stream_is_not_a_wait_for_the_other(self):
        # numba-runtime.py moves back only the pages of kernels that the log says the CPU has waited for.
        log = timeline.Log()
        first = log.kernel("short", S1, [(0, MB)], line=3)
        second = log.kernel("long", S2, [(MB, 2 * MB)], line=4)
        log.sync(line=5, stream=S1)
        self.assertEqual((log.waited(first), log.waited(second)), (True, False))
        event = 7
        log.record(event, S2, line=6)
        log.sync(line=7, event=event)
        self.assertTrue(log.waited(second))
        third = log.kernel("after", S2, [(MB, 2 * MB)], line=8)
        self.assertFalse(log.waited(third))
        log.sync(line=9)
        self.assertTrue(log.waited(third))
        # What the log says the CPU has waited for is what ordering() gives after the last op, a wait for all.
        self.assertEqual(timeline.ordering(log.ops)[-1], log.order.host)


class Settings(unittest.TestCase):
    def test_a_wrong_setting_is_refused_with_a_reason(self):
        s = timeline.Settings()
        for name, value in [("copy_cost_us", -1), ("copy_cost_us", "ten"), ("link", "PCIe 9"), ("pageable_gbps", 0),
                            ("speed", 3), ("kernel_us", True)]:
            with self.assertRaises((timeline.ModelError, AttributeError), msg=(name, value)):
                setattr(s, name, value)
        with self.assertRaises(timeline.ModelError):
            s.vary("copy_cost_us", 0, 10, steps=1)
        with self.assertRaises(timeline.ModelError):
            s.vary("link", 0, 10)

    def test_reset_brings_back_the_defaults(self):
        s = model(copy_cost_us=3)
        s.vary("copy_cost_us", 0, 1)
        s.reset()
        self.assertEqual(s.copy_cost_us, timeline.DEFAULTS["copy_cost_us"])
        self.assertNotIn("vary", timeline.report(one_large(), s))

    def test_cycles_need_a_run_with_cycles(self):
        log = timeline.Log()
        log.kernel("work", 0, [0], line=1)
        with self.assertRaises(timeline.ModelError):
            timeline.report(log, model(kernel_us="cycles"))
        log.ops[0]["cycles"] = 1410
        self.assertAlmostEqual(timeline.report(log, model(kernel_us="cycles"))["totalUs"], 1.0)

    def test_a_long_program_gets_no_timeline(self):
        log = timeline.Log()
        for _ in range(timeline.MAX_OPS + 1):
            log.cpu(1, line=1)
        self.assertTrue(timeline.report(log, timeline.Settings())["tooLong"])


if __name__ == "__main__":
    unittest.main()

"""Exercise the optional reuse of the publisher's history worker."""

from __future__ import annotations

import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from threading import current_thread
from types import SimpleNamespace

import numpy as np

from pipeline.plains.conditions import Block, Conditions, GustFastCompanion


class GustSpy(GustFastCompanion):
    def __init__(self) -> None:
        self.calls = []
        self.fail = False

    def maps(self, x: np.ndarray, base_gusts=None) -> dict[str, np.ndarray]:
        self.calls.append((current_thread().name, x))
        if self.fail:
            raise ValueError("Failed to compute gust map")
        return {"wind_gust": x[:, 0] * 2.0}


class Sample:
    def __init__(self, n: int) -> None:
        self.source = np.arange(n * 3, dtype="f").reshape(n, 3)
        self.calls = 0

    def features(self, valid, lead, core, upper, weather) -> np.ndarray:
        self.calls += 1
        return self.source[None, weather]


class TestOverlap(unittest.TestCase):
    def setUp(self) -> None:
        self.anchor = GustSpy()
        self.fast = GustSpy()
        release = SimpleNamespace(
            precip=None, residual=None, gusts=self.anchor, phase=None, ground=None
        )
        self.core = np.zeros((7, 12), "f")
        self.profile = np.zeros((7, 8, 5), "f")
        self.sample = Sample(7)
        c = Conditions(
            release, np.zeros((7, 2)), np.arange(2), np.zeros(7), gusts=self.fast
        )
        c.now = 123
        c.initial = None
        c.snow = []
        c.blocks = [Block(s, self.sample, s) for s in (slice(0, 4), slice(4, 7))]
        self.c = c
        self.ready = Future()
        self.ready.set_result(None)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="history-test")
        self.addCleanup(self.pool.shutdown)
        core, maps = self.apply(0, self.ready)
        self.assertIs(core, self.core)
        self.assertFalse(maps)
        self.assertFalse(self.fast.calls)

    def apply(self, h: int, previous: Future | None):
        return self.c.apply(
            h,
            self.core,
            self.profile,
            history=None if previous is None else (self.pool, previous),
        )

    def test_idle_reuses_worker_and_isolates_inputs(self) -> None:
        for h in (1, 18, 60):
            _, ref = self.apply(h, None)
            self.fast.calls.clear()
            core, maps = self.apply(h, self.ready)
            self.assertIs(core, self.core)
            np.testing.assert_array_equal(maps["wind_gust"], ref["wind_gust"])
            self.assertEqual(len(self.fast.calls), 2)
            for name, data in self.fast.calls:
                self.assertTrue(name.startswith("history-test"))
                self.assertFalse(np.shares_memory(data, self.sample.source))
        self.assertFalse(self.anchor.calls)

    def test_busy_does_not_submit(self) -> None:
        busy = Future()
        _, maps = self.apply(25, busy)
        self.assertFalse(busy.done())
        self.assertEqual(
            [row[0] for row in self.fast.calls], [current_thread().name] * 2
        )
        np.testing.assert_array_equal(maps["wind_gust"], self.sample.source[:, 0] * 2)

    def test_other_paths_stay_synchronous(self) -> None:
        self.apply(61, self.ready)
        self.assertFalse(self.fast.calls)
        self.c.gusts = None
        self.apply(1, self.ready)
        self.c.gusts = SimpleNamespace(FIRST=1, LAST=60, maps=self.anchor.maps)
        self.apply(2, self.ready)
        self.assertEqual(
            [row[0] for row in self.anchor.calls], [current_thread().name] * 6
        )
        self.c.release.gusts = None
        _, maps = self.apply(3, self.ready)
        self.assertFalse(maps)

    def test_exception_propagates_before_next_block(self) -> None:
        self.fast.fail = True
        with self.assertRaisesRegex(ValueError, "Failed to compute gust"):
            self.apply(13, self.ready)
        self.assertEqual(self.sample.calls, 1)
        self.fast.fail = False
        self.apply(13, self.ready)
        self.assertEqual(self.sample.calls, 3)

from __future__ import annotations

import unittest
from collections import Counter

from text_classification.nvidia_solver_proxy import SlidingWindowKeyPool


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class SlidingWindowKeyPoolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.pool = SlidingWindowKeyPool(
            [f"key-{index}" for index in range(1, 11)],
            active_count=5,
            rotation_seconds=60,
            total_concurrency=30,
            clock=self.clock,
        )

    def test_window_slides_one_key_each_minute_and_wraps(self) -> None:
        self.assertEqual(self.pool.active_slots(), [1, 2, 3, 4, 5])
        self.clock.now = 60
        self.assertEqual(self.pool.active_slots(), [2, 3, 4, 5, 6])
        self.clock.now = 5 * 60
        self.assertEqual(self.pool.active_slots(), [6, 7, 8, 9, 10])
        self.clock.now = 6 * 60
        self.assertEqual(self.pool.active_slots(), [7, 8, 9, 10, 1])
        self.clock.now = 10 * 60
        self.assertEqual(self.pool.active_slots(), [1, 2, 3, 4, 5])

    def test_thirty_leases_are_balanced_six_per_active_key(self) -> None:
        leases = [self.pool.acquire(timeout=0) for _ in range(30)]
        self.assertNotIn(None, leases)
        counts = Counter(lease.slot for lease in leases if lease is not None)
        self.assertEqual(counts, {1: 6, 2: 6, 3: 6, 4: 6, 5: 6})
        self.assertIsNone(self.pool.acquire(timeout=0))
        for lease in leases:
            if lease is not None:
                self.pool.release(lease, outcome="success")

    def test_rate_limited_key_is_skipped_during_cooldown(self) -> None:
        first = self.pool.acquire(timeout=0)
        self.assertIsNotNone(first)
        self.pool.release(first, outcome="rate_limit", retry_after=90)
        leases = [self.pool.acquire(timeout=0) for _ in range(24)]
        self.assertTrue(all(lease is not None for lease in leases))
        self.assertNotIn(first.slot, {lease.slot for lease in leases if lease})

    def test_snapshot_never_contains_key_material(self) -> None:
        snapshot = self.pool.snapshot()
        rendered = str(snapshot)
        self.assertNotIn("key-1", rendered)
        self.assertEqual(snapshot["total_concurrency"], 30)
        self.assertEqual(snapshot["per_key_concurrency"], 6)


if __name__ == "__main__":
    unittest.main()

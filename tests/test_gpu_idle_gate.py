"""Tests for the idle gate of the efficiency probe.

The efficiency sheet compares epoch times across models, so every probe has
to run on a card that nothing else is using.  These tests pin down what the
gate accepts and, more importantly, what it refuses: a busy card and a card
without free VRAM must never be read as idle, and a missing reading must
not be mistaken for a free card either.

Run:
    python -m unittest tests.test_gpu_idle_gate -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_benchmark import card_is_idle, wait_for_idle_gpu  # noqa: E402


QUIET = {"utilization_pct": 4, "memory_used_mb": 5157, "memory_total_mb": 16303}
BUSY = {"utilization_pct": 88, "memory_used_mb": 14698, "memory_total_mb": 16303}
FULL = {"utilization_pct": 2, "memory_used_mb": 16000, "memory_total_mb": 16303}
# The desktop alone keeps the card at 13 to 15 percent, a game pushes it to
# 26 percent and up: the gate has to let the first through and stop the
# second.
DESKTOP = {"utilization_pct": 14, "memory_used_mb": 5200, "memory_total_mb": 16303}
GAME = {"utilization_pct": 30, "memory_used_mb": 14698, "memory_total_mb": 16303}


class IdleGateTest(unittest.TestCase):
    def test_quiet_card_with_room_is_idle(self):
        self.assertTrue(card_is_idle(QUIET))

    def test_busy_card_is_not_idle(self):
        self.assertFalse(card_is_idle(BUSY))

    def test_card_without_free_vram_is_not_idle(self):
        self.assertFalse(card_is_idle(FULL))

    def test_missing_reading_is_not_idle(self):
        self.assertFalse(card_is_idle({}))

    def test_desktop_alone_is_idle_but_a_game_is_not(self):
        self.assertTrue(card_is_idle(DESKTOP))
        self.assertFalse(card_is_idle(GAME))

    def test_wait_fails_when_the_card_stays_busy(self):
        with mock.patch("run_benchmark.gpu_snapshot", return_value=BUSY):
            idle, waited = wait_for_idle_gpu(timeout=0, poll=0)
        self.assertFalse(idle)

    def test_wait_returns_as_soon_as_the_card_is_quiet(self):
        with mock.patch("run_benchmark.gpu_snapshot", return_value=QUIET):
            idle, waited = wait_for_idle_gpu(timeout=60, poll=0)
        self.assertTrue(idle)
        self.assertEqual(waited, 0)

    def test_wait_keeps_looking_until_the_card_frees_up(self):
        readings = [BUSY, BUSY, QUIET]
        with mock.patch("run_benchmark.gpu_snapshot",
                        side_effect=lambda: readings.pop(0)):
            idle, waited = wait_for_idle_gpu(timeout=60, poll=0)
        self.assertTrue(idle)


if __name__ == "__main__":
    unittest.main()

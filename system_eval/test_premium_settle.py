"""Premium klines are not final for the first seconds after the close; the collector must not store them early.

Run from the repo root:  python -m unittest system_eval.test_premium_settle
"""
import asyncio
import unittest
from unittest import mock

from pipeline import collector

M5 = 300_000
OPEN = 1_800_000_000_000 // M5 * M5


def premium_row(open_ms):
    return [open_ms, "0.0001", "0.0002", "0.0000", "0.0001", "0", open_ms + M5 - 1]


def candle_row(open_ms):
    return [open_ms, "100", "101", "99", "100", "5", open_ms + M5 - 1, "500", 10, "2", "200", "0"]


class Sender:
    def __init__(self):
        self.events = []

    def send(self, topic, key, event):
        self.events.append(event)

    def flush(self):
        pass


def fetch(kind, row, seconds_after_close):
    """Events the collector publishes when `row` is received that long after its candle closed."""
    sender = Sender()
    received = OPEN + M5 + int(seconds_after_close * 1000)

    async def get(client, path, params):
        return [row]

    with mock.patch.object(collector, "get", get), mock.patch.object(collector, "now_ms", lambda: received), \
            mock.patch("pipeline.core.now_ms", lambda: received):
        asyncio.run(collector.fetch_range(None, sender, "5m", kind, OPEN, OPEN + M5, "recovery"))
    return sender.events


class PremiumSettle(unittest.TestCase):
    def test_premium_received_16s_after_close_is_not_published(self):
        self.assertEqual(fetch("premium", premium_row(OPEN), 16), [])

    def test_premium_received_31s_after_close_is_published(self):
        self.assertEqual([e["period_start_ms"] for e in fetch("premium", premium_row(OPEN), 31)], [OPEN])

    def test_candle_is_still_published_right_after_close(self):
        self.assertEqual(len(fetch("candle", candle_row(OPEN), 3)), 1)

    def test_hour_close_fetch_has_an_attempt_late_enough_for_premium(self):
        self.assertTrue(any(s > collector.PREMIUM_SETTLE_S for s in collector.CLOSE_FETCH_S))


if __name__ == "__main__":
    unittest.main()

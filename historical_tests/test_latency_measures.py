"""Pure measures of system_eval: latency summaries and the tick-level reference of an order."""
import math
import unittest

from pipeline import strategy_exec as sx
from system_eval import measures as m

M1, H = 60_000, 3_600_000
D = 1_767_225_600_000 + H
P = sx.ExecParams()


class SummaryTests(unittest.TestCase):
    def test_summary(self):
        s = m.summarize([1, 2, 3, 4, 100])
        self.assertEqual((s['n'], s['min'], s['median'], s['max']), (5, 1, 3, 100))
        self.assertAlmostEqual(s['p95'], 80.8)
        self.assertEqual(m.summarize([])['n'], 0)


class TickEntryTests(unittest.TestCase):
    L = 100 * math.exp(-0.05 * 0.01)

    def entry(self, ticks, start=D + M1, side=1):
        return m.tick_entry(ticks, D, start, side, 0.01, 100.0, P)

    def test_limit_needs_one_bp_through(self):
        ticks = [(D + M1, 100.0), (D + M1 + 10, self.L), (D + M1 + 20, self.L * (1 - 0.00011))]
        self.assertEqual(self.entry(ticks), (D + M1 + 20, self.L, True))

    def test_minute_opening_beyond_the_limit_fills_at_that_price(self):
        self.assertEqual(self.entry([(D + M1 + 5, 99.9)]), (D + M1 + 5, 99.9, True))

    def test_ticks_before_the_order_exists_are_ignored_and_expiry_goes_to_market(self):
        ticks = [(D + 5, 90.0), (D + M1, 100.0), (D + 10 * M1 + 7, 100.4)]
        self.assertEqual(self.entry(ticks), (D + 10 * M1 + 7, 100.4, False))

    def test_no_fill(self):
        self.assertIsNone(self.entry([(D + M1, 100.0)]))


class TickExitTests(unittest.TestCase):
    def test_which_level_trades_first(self):
        self.assertEqual(m.tick_first_level([(1, 100.0), (2, 101.2), (3, 98.0)], 0, 1, 101.0, 99.0), ('TP', 2))
        self.assertEqual(m.tick_first_level([(1, 98.0), (2, 101.2)], 0, 1, 101.0, 99.0), ('SL', 1))
        self.assertEqual(m.tick_first_level([(1, 101.2), (2, 98.0)], 2, 1, 101.0, 99.0), ('SL', 2))
        self.assertEqual(m.tick_first_level([(1, 98.9), (2, 101.2)], 0, -1, 99.0, 101.0), ('TP', 1))
        self.assertIsNone(m.tick_first_level([(1, 100.0)], 0, 1, 101.0, 99.0))


if __name__ == '__main__':
    unittest.main()

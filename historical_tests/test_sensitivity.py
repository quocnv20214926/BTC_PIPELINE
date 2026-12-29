"""Cost sensitivity and paired calendar bootstrap used for the thesis tables."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model_training"))

import sensitivity as sv  # noqa: E402


def ns(s):
    return pd.Timestamp(s, tz="UTC").value


def trades(rows):
    return pd.DataFrame([{"entry_ns": ns(a), "exit_ns": ns(b), "side": side, "R": r, "sl_pct": sl} for a, b, side, r, sl in rows])


class Funding(unittest.TestCase):
    F = pd.DataFrame({"funding_time_ms": [ns(t) // 1_000_000 for t in ("2025-01-01 00:00", "2025-01-01 08:00", "2025-01-01 16:00")],
                      "funding_rate": [0.0001, 0.0002, -0.0003]})

    def test_long_pays_positive_funding_in_units_of_the_stop(self):
        T = trades([("2025-01-01 07:00", "2025-01-01 09:00", 1, 1.0, 0.01)])
        np.testing.assert_allclose(sv.funding_cost_R(T, self.F), [0.02])

    def test_short_receives_positive_funding(self):
        T = trades([("2025-01-01 07:00", "2025-01-01 09:00", -1, 1.0, 0.01)])
        np.testing.assert_allclose(sv.funding_cost_R(T, self.F), [-0.02])

    def test_only_settlements_after_entry_up_to_exit_count(self):
        T = trades([("2025-01-01 00:00", "2025-01-01 16:00", 1, 0.0, 0.01),     # 08:00 and 16:00, not the one at entry
                    ("2025-01-01 09:00", "2025-01-01 10:00", 1, 0.0, 0.01)])    # none
        np.testing.assert_allclose(sv.funding_cost_R(T, self.F), [-0.01, 0.0], atol=1e-12)

    def test_funding_ms_jitter_at_entry_boundary_is_snapped(self):
        Fj = pd.DataFrame({"funding_time_ms": [ns("2025-01-01 08:00") // 1_000_000 + 3,
                                               ns("2025-01-01 16:00") // 1_000_000 + 2],
                           "funding_rate": [0.0002, 0.0001]})
        T = trades([("2025-01-01 08:00", "2025-01-01 15:00", 1, 0.0, 0.01)])    # entered at 08:00 -> must NOT pay 08:00.003
        np.testing.assert_allclose(sv.funding_cost_R(T, Fj), [0.0], atol=1e-12)

    def test_trade_beyond_the_funding_history_is_an_error(self):
        T = trades([("2025-01-02 00:00", "2025-01-02 09:00", 1, 0.0, 0.01)])
        with self.assertRaises(ValueError):
            sv.funding_cost_R(T, self.F)


class Breakeven(unittest.TestCase):
    def test_extra_cost_that_brings_mean_R_to_zero(self):
        T = trades([("2025-01-01", "2025-01-02", 1, 0.3, 0.01), ("2025-01-03", "2025-01-04", 1, 0.1, 0.02)])
        bp = sv.breakeven_extra_cost_bp(T)
        self.assertAlmostEqual(float((T.R - bp / 1e4 / T.sl_pct).mean()), 0.0, places=12)
        self.assertAlmostEqual(bp, 0.2 / 75.0 * 1e4)


class CalendarBootstrap(unittest.TestCase):
    def test_days_without_trades_are_part_of_the_calendar(self):
        R, n = sv.calendar_daily(trades([("2025-01-02", "2025-01-03 05:00", 1, 0.5, 0.01)]), "2025-01-01", "2025-01-08")
        self.assertEqual((len(R), R.sum(), n.sum(), R[2], R[6]), (7, 0.5, 1.0, 0.5, 0.0))

    def test_exit_after_the_window_is_booked_on_the_last_day(self):
        R, _ = sv.calendar_daily(trades([("2025-01-06", "2025-01-09", 1, 0.5, 0.01)]), "2025-01-01", "2025-01-08")
        self.assertEqual(R[6], 0.5)

    def test_identical_arms_have_zero_difference(self):
        T = trades([("2025-01-02", "2025-01-03", 1, 0.5, 0.01), ("2025-02-02", "2025-02-03", -1, -1.0, 0.01)])
        b = sv.paired_block_bootstrap(T, T, "2025-01-01", "2025-03-01", n_boot=200)
        self.assertEqual((b["dR_total"], b["total_lo"], b["total_hi"], b["dR_per_trade"], b["per_trade_hi"]), (0, 0, 0, 0, 0))

    def test_a_clearly_better_arm(self):
        days = pd.date_range("2025-01-01", "2025-06-01", freq="D")[:-5]
        good = trades([(str(d), str(d + pd.Timedelta(hours=1)), 1, 0.5, 0.01) for d in days])
        bad = trades([(str(d), str(d + pd.Timedelta(hours=1)), 1, -0.5, 0.01) for d in days[::2]])
        b = sv.paired_block_bootstrap(good, bad, "2025-01-01", "2025-06-01", n_boot=500)
        self.assertEqual(b["P_a_gt"], 1.0)
        self.assertGreater(b["total_lo"], 0)
        self.assertAlmostEqual(b["dR_per_trade"], 1.0)
        self.assertGreater(b["per_trade_lo"], 0.9)


class Windows(unittest.TestCase):
    def test_every_calendar_window_counts_even_without_trades(self):
        T = trades([("2025-01-02", "2025-01-02 05:00", 1, 0.5, 0.01), ("2025-01-09", "2025-01-09 05:00", 1, -1.0, 0.01)])
        W = sv.window_totals(T, "2025-01-01", "2025-01-11", days=3)
        self.assertEqual(len(W), 8)                                  # start days 01..08
        self.assertEqual(W.trades.tolist(), [1, 1, 0, 0, 0, 0, 1, 1])
        self.assertEqual(W.total_R.tolist(), [0.5, 0.5, 0, 0, 0, 0, -1.0, -1.0])


if __name__ == "__main__":
    unittest.main()

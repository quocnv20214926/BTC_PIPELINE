import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
H = 3600 * 10**9


def select_trades_ref(t, xe, max_positions, gap):
    """Bản sao luật strategy_h1.select_trades để so."""
    keep = np.zeros(len(t), bool)
    opens, last = [], -(2**62)
    for k in range(len(t)):
        opens = [x for x in opens if x >= t[k]]
        if len(opens) >= max_positions or t[k] - last < gap:
            continue
        keep[k] = True
        opens.append(xe[k])
        last = t[k]
    return keep


class TestGate(unittest.TestCase):
    def test_same_as_strategy_when_no_cap(self):
        from gate import select_gated
        rng = np.random.default_rng(0)
        t = np.sort(rng.choice(np.arange(2000) * H, 400, replace=False))
        ex = t + rng.integers(1, 12, len(t)) * H
        self.assertTrue((select_gated(t, ex, np.full(len(t), 5), H) == select_trades_ref(t, ex, 5, H)).all())

    def test_cap_blocks_only_when_busy(self):
        from gate import select_gated
        t = np.array([0, 2, 4, 20]) * H
        ex = np.array([10, 10, 10, 22]) * H
        caps = np.array([5, 1, 5, 1])
        self.assertEqual(list(select_gated(t, ex, caps, H)), [True, False, True, True])

    def test_disagree(self):
        from gate import disagree
        reg = np.array(["up", "up", "down", "down", "unclear", None], object)
        side = np.array([1, -1, 1, -1, 1, -1])
        self.assertEqual(list(disagree(reg, side)), [False, True, True, False, False, False])
        self.assertEqual(list(disagree(reg, side, "cap")), [False, True, True, False, True, False])

    def test_week_permute_keeps_counts_and_weeks(self):
        from gate import week_permute
        days = pd.date_range("2026-01-05", periods=28, freq="1D", tz="UTC")
        reg = pd.Series(["up"] * 7 + ["down"] * 7 + ["unclear"] * 7 + ["up"] * 7, index=days)
        p = week_permute(reg, np.random.default_rng(3))
        self.assertEqual(sorted(p), sorted(reg))
        for w in range(4):
            self.assertEqual(p.iloc[7 * w:7 * w + 7].nunique(), 1)


if __name__ == "__main__":
    unittest.main()

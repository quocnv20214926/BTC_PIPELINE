import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_data import closes_5m, ts  # noqa: E402


class TestEvaluate(unittest.TestCase):
    def test_aggregate_majority_and_tie(self):
        from evaluate import aggregate_runs
        R = pd.DataFrame({"day": ["2026-01-01"] * 3 + ["2026-01-02"] * 3 + ["2026-01-03"],
                          "regime": ["up", "up", "down", "up", "down", "unclear", None],
                          "confidence": [0.8, 0.6, 0.9, 0.5, 0.5, 0.5, np.nan],
                          "parse_ok": [True] * 6 + [False]})
        A = aggregate_runs(R)
        self.assertEqual(list(A.pred), ["up", "unclear", "unclear"])
        self.assertAlmostEqual(A.p_up.iloc[0], (0.8 + 0.6 + 0.05) / 3)
        self.assertAlmostEqual(A[["p_up", "p_down", "p_unclear"]].sum(1).iloc[0], 1.0)
        self.assertEqual(int(A.n_bad.iloc[2]), 1)
        self.assertFalse(A.agree.iloc[0])

    def test_metrics(self):
        from evaluate import macro_f1, metrics
        y = np.array(["up", "down", "unclear", "up"], object)
        p = np.array(["up", "up", "unclear", "down"], object)
        m = metrics(y, p, np.tile([1 / 3] * 3, (4, 1)))
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertAlmostEqual(m["dir_hit"], 1 / 3)
        self.assertAlmostEqual(m["brier"], 2 / 3)
        self.assertAlmostEqual(macro_f1(y, y), 1.0)

    def test_momentum_uses_past_only(self):
        import data
        from evaluate import momentum_baseline
        L = data.make_labels(data.daily_close(closes_5m(90)))
        D = ts("2025-02-20")
        a = momentum_baseline(L).loc[D]
        L2 = L.copy()
        L2.loc[L2.index > D, "close"] *= 5
        self.assertEqual(a, momentum_baseline(L2).loc[D])

    def test_xgb_window(self):
        from evaluate import xgb_baseline
        S = pd.DataFrame({"t": [ts("2026-01-05 10:00"), ts("2026-01-06 10:00"), ts("2026-01-08 00:00")], "side": [1, 1, -1]})
        out = xgb_baseline(pd.DatetimeIndex([ts("2026-01-08"), ts("2026-01-09"), ts("2026-01-14"), ts("2026-03-01")]), S, ts("2026-01-20"))
        self.assertEqual(list(out), ["up", "up", "down", None])

    def test_paired_identical_is_zero(self):
        from evaluate import paired
        days = pd.date_range("2026-01-01", periods=60, freq="1D", tz="UTC")
        y = np.random.default_rng(0).choice(["up", "down", "unclear"], 60)
        r = paired(days, y, y, y, n_boot=200)
        self.assertEqual((r["d_accuracy"], r["acc_lo"], r["acc_hi"]), (0.0, 0.0, 0.0))
        better = paired(days, y, y, np.roll(y, 1), n_boot=200)
        self.assertGreater(better["d_accuracy"], 0)


if __name__ == "__main__":
    unittest.main()


class TestEvaluateEndToEnd(unittest.TestCase):
    def test_runs_to_report(self):
        import json
        import tempfile
        import data
        import evaluate
        L = data.make_labels(data.daily_close(closes_5m(500, start="2024-11-01", seed=3)))
        m = "claude-haiku-4-5-20251001"
        days = pd.date_range("2025-04-01", "2026-03-01", freq="1D", tz="UTC")
        old = data.HIST
        with tempfile.TemporaryDirectory() as td:
            data.HIST = Path(td)
            d = Path(td) / "llm" / "runs" / m
            d.mkdir(parents=True)
            rng = np.random.default_rng(0)
            for arm, oracle in (("E1", 0.7), ("E0", 0.0)):
                with open(d / f"{arm}.jsonl", "w", encoding="utf-8") as f:
                    for D in days:
                        y = L.label.get(D)
                        reg = y if (y is not None and rng.random() < oracle) else rng.choice(data.LABELS)
                        f.write(json.dumps({"key": f"{D:%Y-%m-%d}|0|x", "day": f"{D:%Y-%m-%d}", "repeat": 0,
                                            "regime": reg, "confidence": 0.6, "parse_ok": True}) + "\n")
            try:
                T, C, daily = evaluate.evaluate_model(m, L, None, n_boot=100)
            finally:
                data.HIST = old
        self.assertEqual(set(T.split), {"leak", "dev", "test"})
        e1 = T[(T.split == "test") & (T.arm == "E1")].iloc[0]
        e0 = T[(T.split == "test") & (T.arm == "E0")].iloc[0]
        self.assertGreater(e1.accuracy, e0.accuracy)
        self.assertLessEqual(e1.acc_lo, e1.accuracy)
        self.assertGreaterEqual(e1.acc_hi, e1.accuracy)
        c = C[(C.split == "test") & (C.a == "E1") & (C.b == "B0_majority")].iloc[0]
        self.assertGreater(c.d_accuracy, 0)
        self.assertIsNotNone(evaluate.leak_vs_test(daily, "E1", 100))


class TestLatestOnly(unittest.TestCase):
    def test_latest_call_per_day_repeat(self):
        from evaluate import latest_only
        R = pd.DataFrame({"day": ["2026-01-01", "2026-01-01", "2026-01-01"], "repeat": [0, 0, 1],
                          "regime": ["up", "down", "up"],
                          "called_at": ["2026-11-01T00:00:00+00:00", "2026-11-02T00:00:00+00:00",
                                        "2026-11-01T00:00:00+00:00"]})
        self.assertEqual(sorted(latest_only(R).regime), ["down", "up"])

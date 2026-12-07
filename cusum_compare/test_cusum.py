"""Tests for the new code of the CUSUM experiment (no model training). Run from the BTC_PIPELINE root:
    python -m unittest cusum_compare.test_cusum -v
"""

from __future__ import annotations

import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "model_training", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cusum as cs  # noqa: E402
import experiment as ex  # noqa: E402
import modelv2 as mv2  # noqa: E402
import nn_models  # noqa: E402
import strategy_h1 as st  # noqa: E402


def ldp_reference(logc, h):
    """Pure-Python version of getTEvents (AFML snippet 2.4) on log returns, with a per-step threshold h_i."""
    ev, sp, sn = [], 0.0, 0.0
    for i in range(1, len(logc)):
        if not math.isfinite(h[i]):
            sp = sn = 0.0
            continue
        d = logc[i] - logc[i - 1]
        sp, sn = max(0.0, sp + d), min(0.0, sn + d)
        if sn < -h[i]:
            sn = 0.0
            ev.append(i)
        elif sp > h[i]:
            sp = 0.0
            ev.append(i)
    return np.array(ev)


def synth_5m(n=60_000, seed=0, start="2020-01-01", gaps=()):
    rng = np.random.default_rng(seed)
    vol = 0.002 * np.exp(0.5 * np.sin(np.arange(n) / 3000))          # slowly changing volatility
    lc = np.log(30_000) + np.cumsum(rng.normal(0, vol))
    c = np.exp(lc)
    o = np.r_[c[0], c[:-1]]
    hi = np.maximum(o, c) * (1 + rng.uniform(0, 0.001, n))
    lo = np.minimum(o, c) * (1 - rng.uniform(0, 0.001, n))
    t = pd.date_range(start, periods=n, freq="5min", tz="UTC")
    d = pd.DataFrame({"timestamp": t, "open": o, "high": hi, "low": lo, "close": c,
                      "volume": rng.uniform(1, 10, n), "taker_buy_volume": rng.uniform(0, 1, n), "trades": rng.integers(1, 99, n).astype(float)})
    if gaps:
        d = d.drop(index=list(gaps)).reset_index(drop=True)
    return d


class TestCusumFilter(unittest.TestCase):
    def test_matches_reference(self):
        rng = np.random.default_rng(1)
        lc = np.cumsum(rng.normal(0, 0.003, 20_000))
        h = np.full(len(lc), 0.01)
        h[:50] = np.nan
        h[5000:5100] = 0.02
        ev = cs.cusum_events(lc, h, np.zeros(len(lc), bool))
        np.testing.assert_array_equal(np.flatnonzero(ev), ldp_reference(lc, h))

    def test_break_resets(self):
        lc = np.r_[np.zeros(10), np.linspace(0, 0.009, 10), np.full(10, 0.009) + np.linspace(0, 0.009, 10)]
        h = np.full(len(lc), 0.01)
        brk = np.zeros(len(lc), bool)
        self.assertTrue(cs.cusum_events(lc, h, brk).any())
        brk[20] = True                                              # gap: the earlier accumulation is discarded
        self.assertFalse(cs.cusum_events(lc, h, brk).any())

    def test_threshold_uses_past_only(self):
        d = synth_5m(20_000)
        t5 = cs._t5_ns(d)
        lc = np.log(d.close.to_numpy())
        brk = cs.breaks_5m(t5)
        spec = cs.CusumSpec(sigma_span_hours=24)
        h_full = cs.thresholds(lc, brk, spec, 1.0)
        lc2 = lc.copy()
        lc2[15_000:] += 0.5                                          # change the future
        h_mod = cs.thresholds(lc2, brk, spec, 1.0)
        np.testing.assert_array_equal(h_full[:15_001], h_mod[:15_001])   # h_i depends only on returns up to i-1


class TestCusumBars(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d5 = synth_5m(80_000, gaps=range(40_000, 40_030))
        cls.spec = cs.CusumSpec(sigma_span_hours=24, calib_start="2020-01-01", calib_end="2020-05-01")
        cls.cb = cs.build(cls.d5, cls.spec, log=lambda *a: None)

    def test_calibration_hits_target(self):
        self.assertAlmostEqual(self.cb.calib["bars_per_day_calib"], 24.0, delta=0.25)
        self.assertEqual(self.cb.K, int(round(8 * 60 / self.cb.calib["mean_bar_minutes_calib"])))

    def test_aggregate_invariants(self):
        B, d = self.cb.bars, self.d5
        for j in np.random.default_rng(0).choice(len(B), 300, replace=False):
            a, b = B.first5[j], B.last5[j]
            seg = d.iloc[a:b + 1]
            self.assertEqual(B.open[j], seg.open.iloc[0])
            self.assertEqual(B.close[j], seg.close.iloc[-1])
            self.assertEqual(B.high[j], seg.high.max())
            self.assertEqual(B.low[j], seg.low.min())
            self.assertAlmostEqual(B.volume[j], seg.volume.sum(), places=6)
            self.assertAlmostEqual(B.taker_buy_volume[j], seg.taker_buy_volume.sum(), places=6)
        self.assertTrue((B.first5.to_numpy()[1:] == B.last5.to_numpy()[:-1] + 1).all())   # contiguous, non-overlapping
        self.assertTrue(self.cb.event5[B.last5.to_numpy()].all())                          # the bar closes exactly at the event
        self.assertTrue(B.timestamp.is_monotonic_increasing and B.timestamp.is_unique)

    def test_close_time_convention(self):
        B = self.cb.bars
        t5 = self.cb.t5
        np.testing.assert_array_equal(B.close_time.astype("int64").to_numpy(), t5[B.last5.to_numpy()] + cs.STEP_5M)
        # timestamp + 60' = close time (funding / simulation); timestamp + 55' = open of the last 5m candle (positioning table)
        np.testing.assert_array_equal((B.timestamp + pd.Timedelta(minutes=55)).astype("int64").to_numpy(),
                                      t5[B.last5.to_numpy()])

    def test_gap_flag(self):
        B, t5 = self.cb.bars, self.cb.t5
        gap_at = int(np.flatnonzero(np.diff(t5) != cs.STEP_5M)[0]) + 1        # first 5m candle after the gap
        hit = B[(B.first5 <= gap_at) & (B.last5 >= gap_at)]
        self.assertTrue(len(hit) == 0 or (hit.gap_flag == 1).all())
        nxt = B[B.first5 >= gap_at].iloc[0]
        self.assertTrue(nxt.gap_flag == 1 or nxt.first5 > gap_at)
        self.assertLess(B.gap_flag.mean(), 0.01)

    def test_no_lookahead_prefix(self):
        spec = replace(self.spec, h_mult=self.cb.h_mult)
        cut = 60_000
        full = cs.build(self.d5, spec, log=lambda *a: None).bars
        part = cs.build(self.d5.iloc[:cut].reset_index(drop=True), spec, log=lambda *a: None).bars
        cols = ["timestamp", "open", "high", "low", "close", "volume", "first5", "last5", "gap_flag"]
        pd.testing.assert_frame_equal(full[cols].iloc[:len(part)].reset_index(drop=True), part[cols].reset_index(drop=True))
        self.assertGreater(len(part), 0.6 * len(full))


class TestExecution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d5 = synth_5m(30_000, seed=3)
        cls.D = SimpleNamespace(d5=d5)
        rng = np.random.default_rng(4)
        t = cs._t5_ns(d5)
        hours = np.unique(t[(t % cs.NS_HOUR) == 0])[30:-30]
        pick = np.sort(rng.choice(hours, 400, replace=False)) - cs.NS_HOUR      # t_ns = open of the signal 1h candle
        cls.rows = pd.DataFrame({"t_ns": pick, "side": rng.choice([-1, 1], len(pick)),
                                 "b": rng.uniform(0.004, 0.02, len(pick)), "sample": np.arange(len(pick))})

    def test_simulate_var_equals_production(self):
        for em in ("next_open", "limit_pullback"):
            cfg = replace(st.StrategyConfig(), entry_mode=em)
            for end in (None, int(self.rows.t_ns.iloc[300])):
                D1 = SimpleNamespace(d5=self.D.d5)
                D2 = SimpleNamespace(d5=self.D.d5)
                a = st.simulate(D1, self.rows, cfg, end)
                b = ex.simulate_var(D2, self.rows, cfg, end, ex.hold_bars_time)
                pd.testing.assert_frame_equal(a, b)
                self.assertGreater(len(a), 250)

    def test_hold_bars_cusum(self):
        last5 = np.arange(9, 30_000, 12)                                   # fake 1h bars: last 5m candle = 9, 21, ...
        D = SimpleNamespace(d5=self.D.d5, bar_last5=last5,
                            ds=SimpleNamespace(decision_idx=np.arange(len(last5))))
        S = pd.DataFrame({"sample": [0, 5, len(last5) - 3]})
        start = np.array([last5[0] + 1, last5[5] + 1, last5[-3] + 1])
        mb = ex.hold_bars_cusum(D, S, start, None, K=8)
        self.assertEqual(start[0] + mb[0] - 1, last5[9])                   # through the end of bar t + K + 1
        self.assertEqual(start[1] + mb[1] - 1, last5[14])
        self.assertEqual(start[2] + mb[2] - 1, len(self.D.d5) - 1)          # end of data -> through the last candle


class TestPatches(unittest.TestCase):
    def test_masked_fold_split(self):
        n = 6 * 365 * 24
        ts = pd.Timestamp("2020-01-01", tz="UTC").value + np.arange(n, dtype=np.int64) * cs.NS_HOUR
        ds = SimpleNamespace(timestamp_ns=ts, label_end_ns=ts + 8 * cs.NS_HOUR)
        D = SimpleNamespace(ds=ds)
        mask = np.random.default_rng(0).random(n) < 0.6
        cfg = st.StrategyConfig()
        f = ex._masked_fold_split(mask)
        for q in (pd.Period("2022Q1", "Q"), pd.Period("2025Q2", "Q")):
            a, b = st.fold_split(D, q, cfg), f(D, q, cfg)
            for k in ("train", "es", "cal", "test", "window"):
                self.assertTrue(mask[b[k]].all())
                np.testing.assert_array_equal(b[k], a[k][mask[a[k]]])
            self.assertLess(ds.label_end_ns[b["train"]].max(), ds.timestamp_ns[b["es"]].min())
            self.assertLess(ds.label_end_ns[b["es"]].max(), ds.timestamp_ns[b["cal"]].min())
            self.assertLess(ds.label_end_ns[np.r_[b["train"], b["es"], b["cal"]]].max(), b["test_start_ns"])

    def test_patches_restored(self):
        arm = SimpleNamespace(mask=np.ones(3, bool), rows_per_day=15.0, hold="bars", K=8, seq_gap_hours=4.0)
        with ex.arm_patches(arm):
            self.assertEqual(st.BPD, 15.0)
            self.assertIsNot(st.fold_split, ex._ORIG["fold_split"])
            self.assertIsNot(st.simulate, ex._ORIG["simulate"])
            self.assertEqual(nn_models.H_NS, 4 * cs.NS_HOUR)
        self.assertEqual(st.BPD, 24)
        self.assertIs(st.fold_split, ex._ORIG["fold_split"])
        self.assertIs(st.simulate, ex._ORIG["simulate"])
        self.assertEqual(nn_models.H_NS, cs.NS_HOUR)

    def test_gap_column(self):
        df = pd.DataFrame({"timestamp": pd.to_datetime([0, 3600e9, 9000e9], utc=True), "gap_flag": [0, 0, 1]})
        with ex._gap_column():
            np.testing.assert_array_equal(mv2.gap_flags(df, 60), [0, 0, 1])
        np.testing.assert_array_equal(mv2.gap_flags(df, 60), [0, 0, 1])                # a 2.5h step is also a gap
        self.assertIs(mv2.gap_flags, ex._ORIG["gap_flags"])

    def test_bootstrap_identical_arms(self):
        rng = np.random.default_rng(0)
        t = np.sort(rng.integers(0, 600, 800)) * cs.NS_DAY + pd.Timestamp("2025-01-01", tz="UTC").value
        T = {s: pd.DataFrame({"t_ns": t, "R": rng.normal(0.1, 1, len(t))}) for s in ("1", "2", "ens")}
        r = ex.paired_bootstrap(T, T, n_boot=300)
        self.assertEqual(r["R/trade ens"]["diff (B-A)"], 0.0)
        self.assertEqual(r["seed mean"]["CI 97.5%"], 0.0)


if __name__ == "__main__":
    unittest.main()

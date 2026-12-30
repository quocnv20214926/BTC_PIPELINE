import csv
import tempfile
import unittest
from pathlib import Path
from assistant import charts

H = 3_600_000
T0 = 1_700_000_000_000 // H * H


def candles(n, start=T0, base=100.0):
    return [[start + i * H, base + i, base + i + 2, base + i - 1, base + i + 1] for i in range(n)]


class Curve(unittest.TestCase):
    def test_curve_stats(self):
        tr = [{"exit_ms": T0 + 1 * H, "R": 1.0}, {"exit_ms": T0 + 2 * H, "R": -1.0}, {"exit_ms": T0 + 3 * H, "R": -1.0},
              {"exit_ms": T0 + 4 * H, "R": 2.0}]
        c = charts.curve_stats(tr)
        self.assertEqual([p[1] for p in c["points"]], [1.0, 0.0, -1.0, 1.0])
        self.assertEqual(c["max_dd"], 2.0)
        self.assertEqual(c["stats"]["total_r"], 1.0)
        self.assertEqual(c["stats"]["n_trades"], 4)
        self.assertEqual(c["stats"]["win_rate_pct"], 50.0)
        self.assertAlmostEqual(c["stats"]["r_over_dd"], 0.5)
        self.assertEqual((c["dd_from_ms"], c["dd_to_ms"]), (T0 + 1 * H, T0 + 3 * H))

    def test_rdd_series_ignores_tiny_drawdowns(self):
        tr = [{"exit_ms": T0 + 1 * H, "R": 5.0}, {"exit_ms": T0 + 2 * H, "R": -0.1}, {"exit_ms": T0 + 3 * H, "R": -1.5}]
        c = charts.curve_stats(tr)
        self.assertEqual(c["rdd"][1][1], 0.0)                      # drawdown of 0.1R < 1R
        self.assertAlmostEqual(c["rdd"][2][1], 3.4 / 1.6, places=3)

    def test_empty(self):
        c = charts.curve_stats([])
        self.assertEqual(c["points"], [])
        self.assertEqual(c["stats"]["n_trades"], 0)


class Equity(unittest.TestCase):
    def test_compounding_risk_on_entry_equity(self):
        tr = [{"entry_ms": T0, "exit_ms": T0 + H, "R": 1.0}, {"entry_ms": T0 + 2 * H, "exit_ms": T0 + 3 * H, "R": -1.0}]
        e = charts.equity_stats(tr, 0.01)
        self.assertAlmostEqual(e["points"][0][1], 1.0, places=6)            # +1R = +1% of the account
        self.assertAlmostEqual(e["points"][1][1], -0.01, places=6)          # trade 2 risks 1% x 1.01
        self.assertAlmostEqual(e["max_dd_pct"], 1.0, places=2)              # (1.01 - 0.9999) / 1.01
        self.assertAlmostEqual(e["stats"]["return_pct"], -0.01, places=6)

    def test_overlapping_trades_use_entry_equity(self):
        tr = [{"entry_ms": T0, "exit_ms": T0 + 2 * H, "R": 1.0}, {"entry_ms": T0 + H, "exit_ms": T0 + 3 * H, "R": 1.0}]
        e = charts.equity_stats(tr, 0.01)
        self.assertAlmostEqual(e["points"][1][1], 2.0, places=6)            # both risk 1% x 1.0, no stacking

    def test_ratio_series_waits_for_1pct_drawdown(self):
        tr = [{"entry_ms": T0, "exit_ms": T0 + H, "R": 5.0}, {"entry_ms": T0 + 2 * H, "exit_ms": T0 + 3 * H, "R": -0.1}]
        e = charts.equity_stats(tr, 0.01)
        self.assertEqual(e["rdd"][1][1], 0.0)

    def test_empty(self):
        e = charts.equity_stats([], 0.01)
        self.assertEqual(e["points"], [])
        self.assertEqual(e["stats"]["n_trades"], 0)



class Loaders(unittest.TestCase):
    def test_load_backtest_merges_files_and_parses(self):
        d = Path(tempfile.mkdtemp())
        cols = "signal_time,entry_time,exit_time,side_name,side,entry,exit,b,maker,result,R"
        (d / "recent").mkdir()
        (d / "backtest_trades.csv").write_text(cols + "\n2025-01-07 15:00:00+00:00,2025-01-07 16:00:00+00:00,2025-01-07 17:35:00+00:00,short,-1,97974.8,96793.6,0.012,True,TP,0.94\n")
        (d / "recent" / "trades.csv").write_text(cols + "\n2026-10-08 17:00:00+00:00,2026-10-08 18:10:00+00:00,2026-10-08 18:25:00+00:00,short,-1,80550.1,81432.7,0.011,False,SL,-1.09\n")
        tr = charts.load_backtest(d)
        self.assertEqual([t["result"] for t in tr], ["TP", "SL"])
        self.assertEqual(tr[0]["side"], -1)
        self.assertAlmostEqual(tr[1]["R"], -1.09)
        self.assertLess(tr[0]["entry_ms"], tr[0]["exit_ms"])

    def test_malformed_csv_rows_are_skipped(self):
        d = Path(tempfile.mkdtemp())
        p = d / "c.csv"
        p.write_text("open_time_ms,open_time_utc,open,high,low,close\n\n%d,,1,2,0.5,1.5\nabc,,1\n" % T0, encoding="utf-8")
        self.assertEqual(len(charts.CandleSource(p).hourly(T0, T0 + H)), 1)

    def test_missing_files_give_empty(self):
        self.assertEqual(charts.load_backtest(Path(tempfile.mkdtemp())), [])

    def test_candle_source_csv_then_db(self):
        d = Path(tempfile.mkdtemp())
        p = d / "c.csv"
        with p.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["open_time_ms", "open_time_utc", "open", "high", "low", "close"])
            for i in range(24):           # 24 5m candles = 2 hours
                w.writerow([T0 + i * 300_000, "", 10 + i, 12 + i, 9 + i, 11 + i])
        class Db:
            def candles_1m(self, since_ms): return [r for r in [[T0 + 2 * H, 50, 60, 40, 55], [T0 + 2 * H + 60_000, 55, 70, 50, 65]] if r[0] >= since_ms]
        src = charts.CandleSource(p, Db())
        rows = src.hourly(T0, T0 + 3 * H)
        self.assertEqual([r[0] for r in rows], [T0, T0 + H, T0 + 2 * H])
        self.assertEqual(rows[0][1], 10.0)
        self.assertEqual((rows[2][2], rows[2][3], rows[2][4]), (70, 40, 65))   # 2 1m candles merged into 1h


def write_5m(n, start=T0):
    d = Path(tempfile.mkdtemp())
    p = d / "c.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["open_time_ms", "open_time_utc", "open", "high", "low", "close"])
        for i in range(n):
            w.writerow([start + i * 300_000, "", 100 + i, 103 + i, 99 + i, 101 + i])
    return p


class Timeframes(unittest.TestCase):
    def test_range_aggregates_5m_to_15m(self):
        rows = charts.CandleSource(write_5m(12)).range("15m", T0, T0 + H)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0], [T0, 100.0, 105.0, 99.0, 103.0])          # first open, max high, min low, last close
        self.assertEqual(rows[1][0], T0 + 900_000)

    def test_range_5m_is_raw_and_limit_keeps_latest(self):
        src = charts.CandleSource(write_5m(30))
        self.assertEqual(len(src.range("5m", T0, T0 + 3 * H)), 30)
        r = src.range("5m", T0, T0 + 3 * H, limit=10)
        self.assertEqual(len(r), 10)
        self.assertEqual(r[-1][0], T0 + 29 * 300_000)

    def test_range_1d_and_4h_buckets_align_to_utc(self):
        src = charts.CandleSource(write_5m(12 * 24 * 3))      # 3 days
        d = src.range("1d", T0, T0 + 3 * charts.DAY)
        self.assertTrue(all(r[0] % charts.DAY == 0 for r in d))
        h4 = src.range("4h", T0, T0 + 3 * charts.DAY)
        self.assertTrue(all(r[0] % (4 * H) == 0 for r in h4))

    def test_unknown_timeframe_raises(self):
        with self.assertRaises(ValueError):
            charts.CandleSource(write_5m(3)).range("7m", T0, T0 + H)

    def test_db_tail_not_duplicated_over_csv(self):
        class Db:
            def candles_1m(self, since_ms): return [[T0 + 11 * 300_000, 1, 1, 1, 1], [T0 + 12 * 300_000, 7, 9, 6, 8]]
        rows = charts.CandleSource(write_5m(12), Db()).range("5m", T0, T0 + 2 * H)
        self.assertEqual(len(rows), 13)
        self.assertEqual(rows[11][4], 112.0)   # the DB row with the same timestamp as the CSV is dropped
        self.assertEqual(rows[12], [T0 + 12 * 300_000, 7, 9, 6, 8])

    def test_last_ms_and_pick_tf(self):
        src = charts.CandleSource(write_5m(12))
        self.assertEqual(src.last_ms(), T0 + 11 * 300_000)
        self.assertEqual(charts.pick_tf(1), "5m")
        self.assertEqual(charts.pick_tf(90), "4h")
        self.assertEqual(charts.pick_tf(360), "1d")


class Levels(unittest.TestCase):
    def test_backtest_levels_symmetric_from_exit(self):
        tp = charts.trade_levels({"side": 1, "entry": 100.0, "exit": 101.2, "result": "TP", "b": 0.012})
        self.assertAlmostEqual(tp["tp"], 101.2)
        self.assertAlmostEqual(tp["sl"], 98.8)
        sl = charts.trade_levels({"side": -1, "entry": 100.0, "exit": 101.0, "result": "SL", "b": 0.01})
        self.assertAlmostEqual(sl["sl"], 101.0)
        self.assertAlmostEqual(sl["tp"], 99.0)
        to = charts.trade_levels({"side": 1, "entry": 100.0, "exit": 100.3, "result": "TIMEOUT", "b": 0.02})
        self.assertAlmostEqual(to["tp"], 102.0)
        self.assertAlmostEqual(to["sl"], 98.0)

    def test_explicit_levels_win(self):
        t = charts.trade_levels({"side": 1, "entry": 100.0, "tp": 103.0, "sl": 97.0, "result": "OPEN"})
        self.assertEqual((t["tp"], t["sl"]), (103.0, 97.0))


class ViewData(unittest.TestCase):
    def test_build_view_filters_window_and_has_levels(self):
        tr = [{"entry_ms": T0 + 3 * H, "exit_ms": T0 + 5 * H, "side": 1, "entry": 103.0, "exit": 105.0, "R": 0.9, "result": "TP", "b": 0.02},
              {"entry_ms": T0 - 9 * H, "exit_ms": T0 - 8 * H, "side": 1, "entry": 1.0, "exit": 2.0, "R": 1, "result": "TP", "b": 0.01}]
        out = charts.build_view(tr, T0, T0 + 47 * H, risk=0.02)
        self.assertEqual(len(out["trades"]), 1)
        self.assertIn("tp", out["trades"][0])
        self.assertIn("sl", out["trades"][0])
        self.assertEqual(out["curve"]["stats"]["n_trades"] if "stats" in out["curve"] else out["curve"]["pct"]["stats"]["n_trades"], 1)
        self.assertEqual(out["from_ms"], T0)


if __name__ == "__main__":
    unittest.main()

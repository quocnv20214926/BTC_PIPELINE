import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from assistant.config import Settings
from assistant.server import create_app
from assistant.store import MemoryStore
from assistant_samples import SIG, TR

H = 3_600_000


def mk(**kw):
    t0 = TR["hour_open_ms"] // H * H
    cs = [[t0 - (200 - i) * H, 100.0 + i, 102.0 + i, 99.0 + i, 101.0 + i] for i in range(210)]
    st = MemoryStore(trades=[TR], signals=[SIG], candles=cs, state={"equity": 1.05, "last_entry_hour_ms": None})
    return TestClient(create_app(st, Settings(api_key="", account_usdt=10000, candles_csv=Path("/nonexistent.csv"), **kw))), st


class Views(unittest.TestCase):
    def test_signals_have_volume_tp_sl_and_reason(self):
        c, _ = mk()
        s = c.get("/api/signals?limit=3").json()
        self.assertEqual(len(s), 1)
        s = s[0]
        self.assertEqual(s["side"], "LONG")
        self.assertEqual(s["tp"], 101210.0)
        self.assertEqual(s["sl"], 98810.0)
        # closed trade: equity at entry = 1.05 / (1 + 0.01 x 0.93) = 1.04033; risk 1% x 10000 = 104.03 USD; SL is 1.2% away
        # => notional 8669.4 USD => 0.08669 BTC at the entry price 100010
        self.assertAlmostEqual(s["notional_usd"], 8669.4, delta=1.0)
        self.assertAlmostEqual(s["volume_btc"], 0.08668, places=4)
        self.assertAlmostEqual(s["position_pct_equity"], 100 * 0.01 / 0.012, places=1)   # position / equity = risk / b
        self.assertTrue(s["why"])
        self.assertEqual(s["why_mode"], "template")
        self.assertTrue(s["features"])

    def test_overview(self):
        c, _ = mk()
        o = c.get("/api/overview").json()
        self.assertEqual(o["equity"], 1.05)
        self.assertEqual(o["account_usdt"], 10000)
        self.assertEqual(o["open_exposure_pct"], 0.0)       # the only trade is closed
        self.assertIsNotNone(o["price"])
        self.assertEqual(o["trades_total"], 1)

    def test_open_exposure_sums_open_positions(self):
        t2 = {**TR, "trade_id": "t2abcdef", "hour_open_ms": TR["hour_open_ms"] + 3 * H, "status": "OPEN", "r_net": None,
              "exit_price": None, "exit_ms": None, "exit_close_ms": None, "b_pct": 0.02, "equity_after": None}
        st = MemoryStore(trades=[TR, t2], signals=[SIG], state={"equity": 1.0})
        o = TestClient(create_app(st, Settings(api_key="", candles_csv=Path("/nonexistent.csv")))).get("/api/overview").json()
        self.assertAlmostEqual(o["open_exposure_pct"], 50.0, places=1)     # 1% / 2%

    def test_chart_paper_and_bad_tab(self):
        c, _ = mk()
        j = c.get("/api/chart?tab=paper").json()
        self.assertNotIn("candles", j)
        self.assertIn("curve", j)
        self.assertEqual(j["tab"], "paper")
        self.assertIn(j["tf"], ("5m", "15m", "1h", "4h", "1d"))
        self.assertEqual(c.get("/api/chart?tab=999").status_code, 400)
        b = c.get("/api/chart?tab=90").json()
        self.assertEqual(b["tab"], "90")
        self.assertIn("stats", b["curve"])

    def test_candles_endpoint_timeframes_and_validation(self):
        c, _ = mk()
        t0 = TR["hour_open_ms"] // H * H
        r = c.get(f"/api/candles?tf=1h&from={t0 - 5 * H}&to={t0}").json()
        self.assertEqual(r["tf"], "1h")
        self.assertEqual(len(r["candles"]), 6)
        self.assertEqual(r["candles"][0]["time"], (t0 - 5 * H) // 1000)           # seconds, per the charting library convention
        self.assertEqual(set(r["candles"][0]), {"time", "open", "high", "low", "close"})
        self.assertEqual(c.get("/api/candles?tf=7m&from=0&to=1").status_code, 400)
        self.assertEqual(c.get("/api/candles?tf=1h&from=10&to=5").status_code, 400)

    def test_chart_trades_have_levels_for_boxes(self):
        c, _ = mk()
        j = c.get("/api/chart?tab=90").json()
        for t in j["trades"]:
            self.assertTrue({"entry_ms", "exit_ms", "side", "entry", "tp", "sl", "result", "R"} <= set(t))

    def test_signal_explain_cached_after_warm(self):
        c, st = mk()
        c.get("/api/trades/latest/explain")
        self.assertIn(TR["trade_id"], st.explanations)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import pandas as pd

from assistant import tools
from assistant_eval import build_fixtures as bf, data

CLOSED = ("TP", "SL", "TIMEOUT")


def fake_trades(n=200):
    t = pd.date_range("2025-01-01", periods=n, freq="7h", tz="UTC")
    res = np.array(["TP", "SL", "time out"])[np.arange(n) % 3]
    side = np.array(["long", "short"])[(np.arange(n) // 3) % 2]
    return pd.DataFrame({"signal_time": t, "result": res, "side_name": side})


class Select(unittest.TestCase):
    def test_select_is_balanced_and_deterministic(self):
        c, o = bf.select(fake_trades(), seed=0)
        self.assertEqual((len(c), len(o)), (30, 2))
        self.assertEqual(c.groupby(["status", "side_name"]).size().tolist(), [5] * 6)
        self.assertTrue(c.equals(bf.select(fake_trades(), seed=0)[0]))
        self.assertTrue(o.signal_time.min() > c.signal_time.max())


class Fixture(unittest.TestCase):
    def test_fixture_loads_into_assistant(self):
        fx = data.load()
        self.assertEqual(sum(t["status"] in CLOSED for t in fx["trades"]), 30)
        self.assertEqual(sorted(t["status"] for t in fx["trades"] if t["status"] not in CLOSED), ["OPEN", "PENDING"])
        a = data.make_assistant()
        with data.frozen_clock(fx["now_ms"]):
            p = tools.run(a, "performance", {"period": "all"})
        self.assertEqual(p["closed_trades"], 30)
        self.assertIsNotNone(tools.run(a, "get_trade", {"ref": "latest"})["explanation"])

    def test_clock_is_restored(self):
        before = tools.now_ms
        with data.frozen_clock(123):
            self.assertEqual(tools.now_ms(), 123)
        self.assertIs(tools.now_ms, before)

    def test_eval_settings(self):
        self.assertFalse(data.eval_settings(None).llm_enabled)
        s = data.eval_settings("medium")
        self.assertEqual((s.model_chat, s.model_explain, s.reasoning_effort), ("gpt-5.6-luna", "gpt-5.6-luna", "medium"))
        self.assertTrue(s.llm_enabled)
        self.assertEqual((s.daily_token_budget, s.rate_per_min, s.rate_per_day), (10**12, 10**9, 10**9))


if __name__ == "__main__":
    unittest.main()

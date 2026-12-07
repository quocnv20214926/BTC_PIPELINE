"""Offline demo: replay one traded hour and one hour that did not qualify from the walk-forward record."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model_training"))

import demo_replay as dr  # noqa: E402


def hour(ts, p_touch, p_up, signal):
    return {"timestamp": ts, "close": 100.0, "b": 0.012, "p_touch": p_touch, "p_up": p_up, "conf": abs(p_up - 0.5),
            "side": 1 if p_up > 0.5 else -1, "thr_touch": 0.6, "thr_long": 0.1, "thr_short": 0.1, "signal": signal}


class Replay(unittest.TestCase):
    W = pd.DataFrame([hour("2025-01-01 00:00:00+00:00", 0.7, 0.75, True), hour("2025-01-01 01:00:00+00:00", 0.7, 0.52, False),
                      hour("2025-01-01 02:00:00+00:00", 0.8, 0.30, True), hour("2025-01-01 03:00:00+00:00", 0.3, 0.55, False)])
    T = pd.DataFrame([{"signal_time": "2025-01-01 00:00:00+00:00", "result": "SL", "R": -1.05, "side_name": "long"}])

    def test_takes_the_latest_traded_signal_whatever_its_result(self):
        traded, _ = dr.pick(self.W, self.T)
        self.assertEqual((traded["timestamp"], traded["trade"]["result"]), ("2025-01-01 00:00:00+00:00", "SL"))

    def test_quiet_hour_passed_touch_but_not_direction(self):
        _, quiet = dr.pick(self.W, self.T)
        self.assertEqual(quiet["timestamp"], "2025-01-01 01:00:00+00:00")

    def test_reasons_come_from_the_assistant_code(self):
        traded, quiet = dr.pick(self.W, self.T)
        self.assertEqual(dr.explain(traded)["reason"], "signal given")
        self.assertIn("direction score is not strong enough", dr.explain(quiet)["reason"])


if __name__ == "__main__":
    unittest.main()

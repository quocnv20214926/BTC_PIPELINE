import re
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_data import TestOfficial, closes_5m, ts  # noqa: E402


def ctx():
    import data
    import prompts
    c = data.daily_close(closes_5m(120, start="2025-09-01"))
    secs = data.parse_digest(TestOfficial.MD)
    N = pd.DataFrame({"t": [ts("2025-11-09 10:00"), ts("2025-11-10 00:00"), ts("2025-10-01")],
                      "cat": ["a", "a", "a"], "prio": 0, "text": ["- PAST_ITEM", "- AT_D_ITEM", "- OLD_ITEM"]})
    return prompts.Context(closes=c, official=lambda D: secs, coindesk=N)


class TestPrompts(unittest.TestCase):
    D = ts("2025-11-10")

    def test_e1_has_official_only(self):
        import prompts
        _, u = prompts.build_prompt("E1", self.D, ctx())
        self.assertIn("Speech by Governor Cook", u)
        self.assertIn("Nonfarm payrolls", u)
        self.assertNotIn("PAST_ITEM", u)
        self.assertNotIn("Return: last 1 day", u)
        self.assertIn("2025-11-10 00:00 UTC", u)

    def test_e2_window(self):
        import prompts
        _, u = prompts.build_prompt("E2", self.D, ctx())
        self.assertIn("PAST_ITEM", u)
        self.assertNotIn("AT_D_ITEM", u)
        self.assertNotIn("OLD_ITEM", u)

    def test_e0_price_only(self):
        import prompts
        _, u = prompts.build_prompt("E0", self.D, ctx())
        self.assertIn("Return: last 1 day", u)
        self.assertNotIn("Governor", u)

    def test_e5_shuffle_same_content_different_order(self):
        import prompts
        C = ctx()
        us = [prompts.build_prompt("E5", self.D, C, r)[1] for r in range(6)]
        key = lambda u: sorted(re.findall(r"^- \[.*$", u, flags=re.M))  # noqa: E731
        self.assertTrue(all(key(u) == key(us[0]) for u in us))
        self.assertGreater(len(set(us)), 1)
        self.assertEqual(us[0], prompts.build_prompt("E5", self.D, C, 0)[1])   # lặp lại được

    def test_e6_no_absolute_dates(self):
        import prompts
        _, u = prompts.build_prompt("E6", self.D, ctx())
        self.assertIsNone(re.search(r"20[12]\d", u))
        self.assertIn("day D", u)

    def test_parse(self):
        from prompts import parse_response
        p = parse_response('Here: {"regime": "Up", "confidence": 1.4, "drivers": ["a","b","c","d"]}')
        self.assertEqual((p["regime"], p["confidence"], len(p["drivers"]), p["parse_ok"]), ("up", 1.0, 3, True))
        self.assertFalse(parse_response("I think it goes up")["parse_ok"])
        self.assertFalse(parse_response('{"regime": "sideways"}')["parse_ok"])
        q = parse_response('```json\n{"regime": "unclear", "confidence": "n/a"}\n```')
        self.assertEqual((q["regime"], q["confidence"]), ("unclear", None))

    def test_available(self):
        import prompts
        C = ctx()
        self.assertTrue(prompts.available("E2", self.D, C))
        self.assertFalse(prompts.available("E2", ts("2025-11-20"), C))     # dữ liệu tin đã hết


if __name__ == "__main__":
    unittest.main()

"""Test phần dữ liệu cho thử nghiệm LLM. Chạy: python -m unittest discover -s llm_branch/llm -p "test_*.py" """

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def closes_5m(days=80, start="2025-01-01", seed=0, drift=0.0):
    idx = pd.date_range(start, periods=days * 288, freq="5min", tz="UTC")
    r = np.random.default_rng(seed).normal(drift, 0.001, len(idx))
    return pd.Series(100 * np.exp(np.cumsum(r)), index=idx)


class TestLabels(unittest.TestCase):
    def test_daily_close_is_last_bar_before_midnight(self):
        from data import daily_close
        s = closes_5m(5)
        c = daily_close(s)
        D = ts("2025-01-03")
        self.assertAlmostEqual(c.loc[D], s[s.index < D].iloc[-1])

    def test_label_uses_future_7d_and_past_sigma(self):
        from data import daily_close, make_labels
        c = daily_close(closes_5m(80))
        L = make_labels(c, k=0.5)
        D = ts("2025-02-15")
        r7 = np.log(c.loc[D + pd.Timedelta(days=7)] / c.loc[D])
        lr = np.log(c).diff()
        sig = lr[lr.index <= D].iloc[-30:].std() * np.sqrt(7)
        self.assertAlmostEqual(L.loc[D, "r7"], r7)
        self.assertAlmostEqual(L.loc[D, "sigma7"], sig)
        z = r7 / sig
        exp = "up" if z > 0.5 else ("down" if z < -0.5 else "unclear")
        self.assertEqual(L.loc[D, "label"], exp)
        self.assertTrue(pd.isna(L["label"].iloc[-1]))          # 7 ngày cuối chưa có nhãn

    def test_price_block_has_no_absolute_level_and_no_future(self):
        from data import daily_close, price_block
        s = closes_5m(80)
        c = daily_close(s)
        D = ts("2025-02-15")
        a = price_block(c, D)
        c2 = c.copy()
        c2[c2.index > D] *= 3                                  # đổi tương lai -> khối giá không đổi
        self.assertEqual(a, price_block(c2, D))
        self.assertNotIn(f"{c.loc[D]:.0f}", a)


class TestOfficial(unittest.TestCase):
    MD = """# Bản tin cho ngày 2025-11-10 (tin từ 2025-11-03 đến trước 2025-11-10 00:00 UTC)

## Fed

- [2025-11-04 04:59 UTC] (fed_speech_other) Speech by Governor Cook on the economic outlook
  November 03, 2025 The Economic Outlook. In 2025 inflation fell; Sept. data and October 2025 were weak.
- [2025-11-08 04:59 UTC] (fomc_decision) Federal Reserve issues FOMC statement
  text two

## Số liệu kinh tế Mỹ

- [2025-11-07 13:30 UTC] (us_labor) Nonfarm payrolls 2025-10: +119 so với kỳ trước

## Tin crypto (CoinDesk)

(không có tin)
"""

    def test_parse_drops_coindesk_and_header(self):
        from data import parse_digest
        S = parse_digest(self.MD)
        self.assertEqual([n for n, _ in S], ["Fed", "Số liệu kinh tế Mỹ"])
        self.assertEqual(len(S[0][1]), 2)

    def test_mask_dates(self):
        import re
        from data import mask_dates
        out = mask_dates(self.MD, ts("2025-11-10"))
        self.assertIsNone(re.search(r"20[12]\d", out), out)
        self.assertIsNone(re.search(r"\b(November|October|Sept)\b", out), out)
        self.assertIn("[D-6 04:59 UTC]", out)
        self.assertIn("Nonfarm payrolls [tháng T-1]", out)


class TestNewsWindows(unittest.TestCase):
    def test_select_window_and_caps(self):
        from data import select_news
        D = ts("2025-03-10")
        rows = []
        for h in range(200):
            rows.append({"t": D - pd.Timedelta(hours=h), "cat": f"c{h % 3}", "prio": 0, "text": f"x{h}"})
        rows.append({"t": D, "cat": "c0", "prio": 9, "text": "AT_D"})
        rows.append({"t": D - pd.Timedelta(days=7, minutes=1), "cat": "c0", "prio": 9, "text": "OLD"})
        N = pd.DataFrame(rows)
        sel = select_news(N, D, n=10, per_cat=4)
        self.assertEqual(len(sel), 10)
        self.assertTrue((sel.t < D).all() and (sel.t >= D - pd.Timedelta(days=7)).all())
        self.assertLessEqual(sel.cat.value_counts().max(), 4)
        self.assertTrue(sel.t.is_monotonic_increasing)
        N.loc[5, "prio"] = 5
        self.assertIn("x5", list(select_news(N, D, n=3, per_cat=4).text))


if __name__ == "__main__":
    unittest.main()

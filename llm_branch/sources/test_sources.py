"""Test các hàm thuần của script lấy dữ liệu. Chạy: python -m unittest discover -s llm_branch/sources -p "test_*.py" """

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


class TestFredVintage(unittest.TestCase):
    def test_change_uses_same_vintage_across_benchmark(self):
        """NFP 01/2025: công bố 2025-02-07 cùng đợt điều chỉnh năm -> kỳ 12/2024 đổi mức trong CÙNG ngày.
        Thay đổi phải tính với mức kỳ trước theo bản ngày 2025-02-07 (+143), không phải bản cũ (-467)."""
        from collect_fred import changes_same_vintage
        first = pd.DataFrame({"period": ["2024-12-01", "2025-01-01"], "release_date": ["2025-01-10", "2025-02-07"],
                              "value": [159486.0, 159069.0]})
        allv = pd.DataFrame({
            "period":         ["2024-11-01", "2024-12-01", "2024-12-01", "2025-01-01"],
            "realtime_start": ["2024-12-06", "2025-01-10", "2025-02-07", "2025-02-07"],
            "realtime_end":   ["9999-12-31", "2025-02-06", "9999-12-31", "9999-12-31"],
            "value":          [159238.0,     159486.0,     158926.0,     159069.0]})
        ch = changes_same_vintage(first, allv, "diff")
        self.assertAlmostEqual(ch.iloc[1], 143.0)
        self.assertAlmostEqual(ch.iloc[0], 248.0)                      # 159486 - 159238 (bản ngày 2025-01-10)

    def test_pct_and_missing_prior(self):
        from collect_fred import changes_same_vintage
        first = pd.DataFrame({"period": ["2025-01-01"], "release_date": ["2025-02-12"], "value": [101.0]})
        allv = pd.DataFrame({"period": ["2024-12-01", "2025-01-01"], "realtime_start": ["2025-01-15", "2025-02-12"],
                             "realtime_end": ["9999-12-31", "9999-12-31"], "value": [100.0, 101.0]})
        self.assertAlmostEqual(changes_same_vintage(first, allv, "pct").iloc[0], 1.0)
        none = pd.DataFrame({"period": ["2025-01-01"], "realtime_start": ["2025-02-12"],
                             "realtime_end": ["9999-12-31"], "value": [101.0]})
        self.assertTrue(pd.isna(changes_same_vintage(first, none, "pct").iloc[0]))


class TestFredSeries(unittest.TestCase):
    def test_no_level_only_series(self):
        """I6: mọi chuỗi phải có thay đổi so với kỳ trước (không còn 'level')."""
        from collect_fred import SERIES
        self.assertEqual([k for k, v in SERIES.items() if v[2] == "level"], [])
        self.assertEqual(SERIES["UNRATE"][2], "pp")

    def test_pp_and_diff1_changes(self):
        from collect_fred import changes_same_vintage
        first = pd.DataFrame({"period": ["2025-01-01"], "release_date": ["2025-02-07"], "value": [4.0]})
        allv = pd.DataFrame({"period": ["2024-12-01"], "realtime_start": ["2025-01-10"],
                             "realtime_end": ["9999-12-31"], "value": [4.1]})
        self.assertAlmostEqual(changes_same_vintage(first, allv, "pp").iloc[0], -0.1)
        self.assertAlmostEqual(changes_same_vintage(first, allv, "diff1").iloc[0], -0.1)


if __name__ == "__main__":
    unittest.main()

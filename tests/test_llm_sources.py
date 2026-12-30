"""Pure functions of the news collectors."""

from __future__ import annotations

import paths  # noqa: F401
import unittest

import pandas as pd



class TestFredVintage(unittest.TestCase):
    def test_change_uses_same_vintage_across_benchmark(self):
        """NFP 01/2025 came out on 2025-02-07 together with the yearly revision, which changed the level of 12/2024 on the SAME day.
        The change must use the previous level of the 2025-02-07 release (+143), not the older one (-467)."""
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
        self.assertAlmostEqual(ch.iloc[0], 248.0)                      # 159486 - 159238 (release of 2025-01-10)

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
        """Every series has a change from the previous period (no 'level')."""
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

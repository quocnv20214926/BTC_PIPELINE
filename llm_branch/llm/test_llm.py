"""Chạy: python -m unittest discover -s llm_branch/llm -p "test_*.py" """

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class TestConfig(unittest.TestCase):
    def test_main_model_is_haiku45_ref_is_haiku55(self):
        import config
        self.assertEqual(config.DEFAULT_MODEL, "claude-haiku-4-5-20251001")
        self.assertEqual(config.DEFAULT_REF_MODEL, "claude-haiku-5-5")

    def test_haiku45_splits(self):
        import config
        m = "claude-haiku-4-5-20251001"
        self.assertEqual(config.split_of("2025-08-31", m), "leak")
        self.assertEqual(config.split_of("2025-09-01", m), "dev")
        self.assertEqual(config.split_of("2025-12-31", m), "dev")
        self.assertEqual(config.split_of("2026-01-01", m), "test")

    def test_haiku55_only_after_its_cutoff(self):
        import config
        m = "claude-haiku-5-5"
        self.assertEqual(config.split_of("2026-07-31", m), "leak")
        self.assertEqual(config.split_of("2026-08-01", m), "test")

    def test_unknown_model_refused(self):
        import config
        with self.assertRaises(KeyError):
            config.split_of("2026-01-01", "some-other-model")


class TestProbeParse(unittest.TestCase):
    def test_only_bare_number_counts(self):
        """Câu từ chối hay câu có ngày tháng không được tính là giá đoán (trước đây '2024' bị lấy làm giá)."""
        import math
        from check_llm import parse_price
        self.assertEqual(parse_price("62850"), 62850.0)
        self.assertEqual(parse_price("$103,300.50"), 103300.5)
        self.assertTrue(math.isnan(parse_price("I don't have access to data beyond April 2024.")))
        self.assertTrue(math.isnan(parse_price("December 15, 2025: unknown")))

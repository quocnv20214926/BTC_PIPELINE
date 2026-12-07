"""Chạy: python -m unittest discover -s llm_branch/llm -p "test_*.py" """

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class TestConfig(unittest.TestCase):
    def test_main_model_is_gpt_luna_without_reference(self):
        import config
        self.assertEqual(config.PROVIDER, "openai")
        self.assertEqual(config.DEFAULT_MODEL, "gpt-5.6-luna")
        self.assertEqual(config.DEFAULT_REF_MODEL, "")

    def test_luna_splits_start_after_its_knowledge_cutoff(self):
        import config
        m = "gpt-5.6-luna"
        self.assertEqual(config.split_of("2026-03-31", m), "leak")
        self.assertEqual(config.split_of("2026-04-01", m), "dev")
        self.assertEqual(config.split_of("2026-07-31", m), "dev")
        self.assertEqual(config.split_of("2026-08-01", m), "test")

    def test_api_key_is_openai(self):
        import os
        from unittest import mock
        import config
        with mock.patch.object(config, "load_env"), mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "a"}, clear=True):
            with self.assertRaises(SystemExit):
                config.api_key()
            os.environ["OPENAI_API_KEY"] = "sk-x"
            self.assertEqual(config.api_key(), "sk-x")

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


class TestClient(unittest.TestCase):
    def fake(self, text="{}", status="completed"):
        from types import SimpleNamespace as NS
        seen = []

        def create(**kw):
            seen.append(kw)
            return NS(output_text=f" {text} ", status=status, usage=NS(input_tokens=9, output_tokens=3))
        return NS(responses=NS(create=create)), seen

    def test_request_and_usage(self):
        import client
        import config
        api, seen = self.fake("up")
        txt, usage = client.call(api, "gpt-5.6-luna", "SYS", "USER")
        self.assertEqual(txt, "up")
        self.assertEqual(usage, {"input_tokens": 9, "output_tokens": 3, "stop_reason": "completed",
                                 "reasoning_effort": config.REASONING_EFFORT})
        kw = seen[0]
        self.assertEqual((kw["model"], kw["instructions"], kw["input"]), ("gpt-5.6-luna", "SYS", "USER"))
        self.assertEqual(kw["reasoning"], {"effort": config.REASONING_EFFORT})
        self.assertEqual(kw["max_output_tokens"], config.MAX_TOKENS)
        self.assertFalse(kw["store"])

    def test_no_system_prompt(self):
        import client
        api, seen = self.fake()
        client.call(api, "gpt-5.6-luna", None, "USER")
        self.assertNotIn("instructions", seen[0])

    def test_non_openai_model_is_refused_before_calling(self):
        """An old LLM_MODEL=claude-... line in .env must not be sent to OpenAI."""
        import client
        api, seen = self.fake()
        with self.assertRaises(SystemExit):
            client.call(api, "claude-haiku-4-5-20251001", "S", "U")
        self.assertEqual(seen, [])


class TestProbeParse(unittest.TestCase):
    def test_only_bare_number_counts(self):
        """Câu từ chối hay câu có ngày tháng không được tính là giá đoán (trước đây '2024' bị lấy làm giá)."""
        import math
        from check_llm import parse_price
        self.assertEqual(parse_price("62850"), 62850.0)
        self.assertEqual(parse_price("$103,300.50"), 103300.5)
        self.assertTrue(math.isnan(parse_price("I don't have access to data beyond April 2024.")))
        self.assertTrue(math.isnan(parse_price("December 15, 2025: unknown")))

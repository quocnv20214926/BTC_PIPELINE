import unittest
from assistant import explain
from assistant.config import Settings
from assistant.llm import FakeLLM, LLMResult
from assistant.store import MemoryStore
from assistant_samples import SIG, TR


def store():
    return MemoryStore(trades=[TR], signals=[SIG])


class Explain(unittest.TestCase):
    def test_template_mode_without_key(self):
        rec = explain.explain_trade(store(), Settings(api_key=""), None, "t1abcdef")
        self.assertEqual(rec["mode"], "template")
        self.assertIn("LONG", rec["text"])
        self.assertIn("62", rec["text"])

    def test_llm_answer_used_when_numbers_grounded(self):
        llm = FakeLLM([LLMResult(text="LONG trade because the touch probability is 62% and the up probability is 58%.", tokens_in=10, tokens_out=5)])
        rec = explain.explain_trade(store(), Settings(api_key="k"), llm, "t1abcdef")
        self.assertEqual(rec["mode"], "llm")
        self.assertTrue(rec["checks"]["numbers_ok"])

    def test_invented_number_falls_back_to_template(self):
        llm = FakeLLM([LLMResult(text="Win probability 91%.", tokens_in=1, tokens_out=1)])
        rec = explain.explain_trade(store(), Settings(api_key="k"), llm, "t1abcdef")
        self.assertEqual(rec["mode"], "template")
        self.assertFalse(rec["checks"]["numbers_ok"])

    def test_profit_promise_falls_back(self):
        llm = FakeLLM([LLMResult(text="Guaranteed profit, probability 62%.", tokens_in=1, tokens_out=1)])
        rec = explain.explain_trade(store(), Settings(api_key="k"), llm, "t1abcdef")
        self.assertEqual(rec["mode"], "template")

    def test_cached_and_budget(self):
        s = store()
        llm = FakeLLM([LLMResult(text="LONG, touch probability 62%.", tokens_in=1, tokens_out=1)])
        a = explain.explain_trade(s, Settings(api_key="k"), llm, "t1abcdef")
        b = explain.explain_trade(s, Settings(api_key="k"), llm, "t1abcdef")
        self.assertEqual(a["text"], b["text"])
        self.assertEqual(llm.calls, 1)
        s2 = store()
        s2.add_usage(10**9, 0)
        r = explain.explain_trade(s2, Settings(api_key="k", daily_token_budget=100), FakeLLM([]), "t1abcdef")
        self.assertEqual(r["mode"], "template")

    def test_unknown_trade(self):
        self.assertIsNone(explain.explain_trade(store(), Settings(), None, "zzzzzzzz"))


if __name__ == "__main__":
    unittest.main()

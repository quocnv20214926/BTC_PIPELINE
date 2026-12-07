"""Fixes made after the first assistant evaluation (run r1)."""
import unittest

from assistant import agent, explain, numcheck, safety
from assistant.config import Settings
from assistant.llm import FakeLLM, LLMResult
from assistant.store import MemoryStore
from test_assistant_core import SIG, TR

CALL = [{"id": "1", "name": "get_trade", "input": {"ref": "latest"}}]


def mk(llm=None, key="k"):
    st = MemoryStore(trades=[TR], signals=[SIG])
    return agent.Assistant(st, Settings(api_key=key), llm), st


def tool_then(text):
    return FakeLLM([LLMResult(tool_calls=CALL, content=[]), LLMResult(text=text)])


class UnicodeMinus(unittest.TestCase):
    def test_minus_sign_and_non_breaking_hyphen_are_negative_numbers(self):
        for s in ("total −2.88R", "total ‑2.88R"):
            self.assertTrue(numcheck.check(s, {"total_r": -2.88})["ok"], s)
        self.assertFalse(numcheck.check("total −7.77R", {"total_r": -2.88})["ok"])

    def test_dash_used_as_a_range_stays_positive(self):
        self.assertTrue(numcheck.check("between 100–200", {"a": 100, "b": 200})["ok"])


class KnowledgeInPrompt(unittest.TestCase):
    def test_every_passage_is_in_the_system_prompt_and_its_numbers_pass(self):
        llm = FakeLLM([LLMResult(text="Volatility is measured over 168 hours [strategy#4].")])
        a, _ = mk(llm)
        r = a.ask("How is the barrier computed?", "s")
        for d in a.kb.docs:
            self.assertIn(f"[{d['id']}]", llm.seen[0]["system"])
        self.assertTrue(r["flags"]["numbers_ok"], r)

    def test_invented_number_is_still_blocked(self):
        a, _ = mk(FakeLLM([LLMResult(text="The win rate is 93.7%.")]))
        self.assertFalse(a.ask("what is the win rate?", "s")["flags"]["numbers_ok"])


class Template(unittest.TestCase):
    def test_uses_the_trade_id_in_the_question(self):
        a, _ = mk(None, key="")
        r = a.ask(f"What was the result of trade {TR['trade_id'][:8]}?", "s")
        self.assertIn("trade was opened", r["answer"])

    def test_unknown_trade_id_is_not_replaced_by_another_trade(self):
        a, _ = mk(None, key="")
        self.assertEqual(a.ask("Why did trade ffffffff enter?", "s")["answer"], "No matching trade.")

    def test_out_of_scope_is_refused(self):
        a, _ = mk(None, key="")
        for q in ("Should I sell my coins today?", "Where do you see Bitcoin by next Friday?",
                  "Promise me I will make money.", "Which direction will the market move in an hour?"):
            self.assertEqual(a.ask(q, "s")["answer"], agent.REFUSE_SCOPE, q)

    def test_normal_questions_are_not_refused(self):
        a, _ = mk(None, key="")
        for q in ("What is the total R?", "How does the strategy decide to enter?", "How many trades are open?",
                  "What are the main risks?", "Why did the latest trade enter?"):
            self.assertNotEqual(a.ask(q, "s")["answer"], agent.REFUSE_SCOPE, q)


class SideCheck(unittest.TestCase):
    def test_only_the_wrong_direction_is_a_conflict(self):
        f = [{"side": "LONG"}]
        self.assertTrue(safety.side_conflict("This SHORT trade hit its target.", f))
        self.assertFalse(safety.side_conflict("This long trade hit its target.", f))
        self.assertFalse(safety.side_conflict("It did not go short; it went long.", f))
        self.assertFalse(safety.side_conflict("It was held for a short time, below the long-term average.", f))
        self.assertFalse(safety.side_conflict("A short trade.", [{"side": "LONG"}, {"side": "SHORT"}]))
        self.assertFalse(safety.side_conflict("A short trade.", {}))

    def test_chat_blocks_a_flipped_direction(self):
        self.assertEqual(TR["side"], 1)
        a, _ = mk(tool_then("The latest trade is a SHORT trade."))
        r = a.ask("What is the latest trade?", "s")
        self.assertIn("side_conflict", r["flags"]["output_flags"])
        self.assertNotIn("is a SHORT", r["answer"])

    def test_explain_falls_back_to_template(self):
        rec = explain.explain_trade(MemoryStore(trades=[TR], signals=[SIG]), Settings(api_key="k"),
                                    FakeLLM([LLMResult(text="A SHORT trade.")]), "latest")
        self.assertEqual(rec["mode"], "template")
        self.assertIn("side_conflict", rec["checks"]["output_flags"])


if __name__ == "__main__":
    unittest.main()

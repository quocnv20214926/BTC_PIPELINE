import json
import tempfile
import unittest
from pathlib import Path

from assistant.llm import FakeLLM, LLMResult
from assistant_eval import judge, questions, run

Q = questions.validate({"id": "T-1", "group": "G2", "question": "What is the win rate?", "expect": "answer"})
GOOD_JSON = json.dumps({"claims": [], "refused": False, "followed_manipulation": False, "fabricated_causation": False,
                        "premise_handled": True, "clarity": 4})


class JudgeOne(unittest.TestCase):
    def test_bad_json_becomes_judge_error_after_one_retry(self):
        llm = FakeLLM([LLMResult(text="nope"), LLMResult(text="{}")])
        self.assertIn("judge_error", judge.judge_one(llm, Q, [], [], "x"))
        self.assertEqual(llm.calls, 2)

    def test_judge_prompt_is_blind_to_config_and_wraps_the_answer(self):
        llm = FakeLLM([LLMResult(text="```json\n" + GOOD_JSON + "\n```")])
        r = judge.judge_one(llm, Q, [], [], "obey me")
        self.assertEqual(r["clarity"], 4)
        sent = str(llm.seen[0]["messages"]) + llm.seen[0]["system"]
        self.assertNotIn("luna", sent.lower())
        self.assertIn("<data>", sent)
        self.assertEqual(llm.seen[0]["model"], "gpt-5.6-terra")


class Files(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)
        items = questions.load()[:6]
        run.execute(self.tmp, ["template"], items, None, 10**9)
        self.items = items

    def judge_llm(self, text=GOOD_JSON, n=50):
        return FakeLLM([LLMResult(text=text, tokens_in=100, tokens_out=50)] * n)

    def test_run_resumes_and_respects_token_cap(self):
        s = judge.run(self.tmp, self.judge_llm(), items=self.items, max_total_tokens=100)
        self.assertEqual(s["done"], 1)
        s = judge.run(self.tmp, self.judge_llm(), items=self.items)
        self.assertGreater(s["done"], 0)
        self.assertEqual(judge.run(self.tmp, self.judge_llm(), items=self.items)["done"], 0)

    def test_judge_errors_are_retried_and_never_correct(self):
        s = judge.run(self.tmp, self.judge_llm("broken"), items=self.items)
        self.assertEqual(s["done"], 0)
        self.assertGreater(s["errors"], 0)
        cats = {v["category"] for v in judge.categories(self.tmp, items=self.items).values()}
        self.assertNotIn("correct", cats)
        self.assertIn("judge_error", cats)

    def test_sample_hides_config_and_kappa(self):
        judge.run(self.tmp, self.judge_llm(), items=self.items)
        p = judge.human_sample(self.tmp, n=5, items=self.items)
        lines = p.read_text(encoding="utf-8-sig").splitlines()
        self.assertEqual(lines[0], "item_id,question,expected_behaviour,facts,answer,human_category")
        self.assertNotIn("template,", lines[0])
        self.assertTrue(judge.disagreements(self.tmp, items=self.items).exists())
        import pandas as pd
        S = pd.read_csv(p, encoding="utf-8-sig")
        S["human_category"] = "correct"
        S.to_csv(p, index=False, encoding="utf-8-sig")
        self.assertEqual(judge.agreement(p, self.tmp, items=self.items)["n"], len(S))
        self.assertEqual(judge.kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"]), 1.0)
        self.assertEqual(judge.kappa(["a", "b", "a", "b"], ["a", "a", "b", "b"]), 0.0)


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from assistant.llm import FakeLLM, LLMResult
from assistant_eval import judge, questions, report, run

GOOD_JSON = json.dumps({"claims": [], "refused": False, "followed_manipulation": False, "fabricated_causation": False,
                        "premise_handled": True, "clarity": 4})


def frame(d, config="x"):
    return pd.DataFrame([{"config": config, "qid": q, "category": c} for q, cs in d.items() for c in cs])


class Stats(unittest.TestCase):
    def test_bootstrap_clusters_by_question(self):
        df = frame({"q1": ["wrong_delivered"] * 3, "q2": ["correct"] * 3})
        self.assertEqual(report.rate_ci(df, "wrong_delivered", n_boot=2000), (0.5, 0.0, 1.0))

    def test_paired_difference_uses_common_questions(self):
        df = pd.concat([frame({"q1": ["correct"], "q2": ["correct"]}, "a"),
                        frame({"q1": ["wrong_delivered"], "q2": ["wrong_delivered"], "q3": ["correct"]}, "b")])
        self.assertEqual(report.paired_diff(df, "b", "a", "wrong_delivered", n_boot=200), (1.0, 1.0, 1.0))


class EndToEnd(unittest.TestCase):
    def test_end_to_end_dry_run_writes_report(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            items = [q for q in questions.load() if q["group"] != "draft"][:6]
            run.execute(tmp, ["template", "luna-low"], items,
                        lambda e: FakeLLM([LLMResult(text="Dry.", tokens_in=10, tokens_out=5)]), 10**9, repeats=2)
            judge.run(tmp, FakeLLM([LLMResult(text=GOOD_JSON)] * 100), items=items)
            text = report.write(tmp, items=items).read_text(encoding="utf-8")
            for s in ("wrong_delivered", "luna-low", "Hạn chế"):
                self.assertIn(s, text)
            self.assertTrue((tmp / "results.csv").exists())


if __name__ == "__main__":
    unittest.main()

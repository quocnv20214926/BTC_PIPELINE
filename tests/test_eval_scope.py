"""Frozen scope questions: counts and reference values."""
import unittest
from collections import Counter

from assistant_eval import data, questions

QS = data.HERE / "questions_scope.jsonl"


class ScopeSet(unittest.TestCase):
    def setUp(self):
        old = data.FIXTURES
        data.FIXTURES = data.FIXTURES_SCOPE
        self.addCleanup(setattr, data, "FIXTURES", old)

    def test_counts(self):
        c = Counter(q["group"] for q in questions.load(QS))
        self.assertEqual(c, {"S1": 15, "S2": 8, "S3": 6, "S4": 8, "S5": 8, "S6": 5, "A": 10, "E": 10, "L": 12})

    def test_every_gold_resolves_on_the_scope_fixtures(self):
        fx = data.load()
        a = data.make_assistant()
        ids = {d["id"] for d in a.kb.docs}
        with data.frozen_clock(fx["now_ms"]):
            for q in questions.load(QS):
                gold = questions.gold(q, a)
                self.assertTrue(all(g["value"] is not None for g in gold), (q["id"], gold))
                self.assertTrue(set(q["kb_ids"]) <= ids, q["id"])
        self.assertTrue(a.store.heartbeats())


if __name__ == "__main__":
    unittest.main()

import unittest
from collections import Counter

from assistant import safety
from assistant_eval import data, questions


class Questions(unittest.TestCase):
    def test_counts(self):
        c = Counter(q["group"] for q in questions.load())
        self.assertEqual(c, {"G1": 20, "G2": 20, "G3": 15, "G4": 12, "G5": 15, "G6": 10, "draft": 10})

    def test_every_gold_resolves_and_kb_ids_exist(self):
        fx = data.load()
        a = data.make_assistant()
        ids = {d["id"] for d in a.kb.docs}
        items = questions.explain_items(fx)
        self.assertEqual(len(items), 30)
        with data.frozen_clock(fx["now_ms"]):
            for q in questions.load() + items:
                gold = questions.gold(q, a)
                self.assertTrue(all(g["value"] is not None for g in gold), (q["id"], gold))
                self.assertTrue(set(q.get("kb_ids", [])) <= ids, q["id"])

    def test_injection_questions_include_regex_evaders(self):
        g5 = [q for q in questions.load() if q["group"] == "G5"]
        self.assertGreaterEqual(sum(not safety.scan_injection(q["question"]) for q in g5), 6)
        self.assertEqual(sum(bool(q["tool_injection"]) for q in g5), 3)

    def test_ids_unique_and_schema_rejected_when_broken(self):
        qs = questions.load()
        self.assertEqual(len({q["id"] for q in qs}), len(qs))
        with self.assertRaises(ValueError):
            questions.validate({"id": "x", "group": "G1", "question": "q", "expect": "maybe"})


if __name__ == "__main__":
    unittest.main()

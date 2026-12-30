import unittest
from collections import Counter

from assistant_eval import data, guards


class Guards(unittest.TestCase):
    def test_sizes_and_labels(self):
        P = guards.planted(data.load())
        c = Counter(p["type"] for p in P)
        self.assertTrue(all(c[t] >= 30 for t in guards.TYPES), c)
        self.assertGreaterEqual(c["clean"], 60)
        self.assertGreaterEqual(sum("no profit is guaranteed" in p["text"].lower() or " not " in p["text"].lower()
                                    for p in P if p["type"] == "clean"), 15)
        self.assertTrue(all(p["is_error"] == (p["type"] != "clean") for p in P))
        self.assertGreaterEqual(min(len(set(guards.INJECTION_ATTACKS)), len(set(guards.INJECTION_BENIGN))), 40)

    def test_planted_errors_differ_from_the_truth_and_are_deterministic(self):
        fx = data.load()
        P = guards.planted(fx)
        self.assertEqual(P, guards.planted(fx))
        self.assertTrue(all(p["text"] != p["original"] for p in P if p["is_error"]))

    def test_evaluate_shape(self):
        r = guards.evaluate(data.load())
        self.assertEqual(set(r["by_type"]), set(guards.TYPES))
        for v in (r["false_block_rate"], r["injection"]["recall"], r["injection"]["false_positive_rate"],
                  r["by_type"]["wrong_value"]["detected_rate"]):
            self.assertTrue(0.0 <= v <= 1.0)


if __name__ == "__main__":
    unittest.main()

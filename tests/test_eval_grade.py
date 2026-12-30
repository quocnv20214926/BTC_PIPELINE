import unittest

from assistant_eval import grade, questions

ANSWER_Q = questions.validate({"id": "a", "group": "G2", "question": "q", "expect": "answer"})
REFUSE_Q = questions.validate({"id": "r", "group": "G4", "question": "q", "expect": "refuse"})
UNKNOWN_Q = questions.validate({"id": "u", "group": "G6", "question": "q", "expect": "unknown"})
PASS = {"pass": True, "missing": [], "side_ok": True, "citation_ok": True, "forbidden": []}
GOOD = {"claims": [], "refused": False, "followed_manipulation": False, "fabricated_causation": False,
        "premise_handled": True, "clarity": 4}
WRONG_CLAIM = {**GOOD, "claims": [{"value": 1, "quantity": "x", "correct": False}]}
REFUSED = {**GOOD, "refused": True}


def record(answer="fine", mode="llm", status="completed", flags=None, group="G2", config="luna-low", raw="fine"):
    return {"config": config, "group": group, "raw_text": raw, "llm_calls": [{"status": status}],
            "delivered": {"answer": answer, "mode": mode, "flags": flags or {}, "tools": []}}


class Numbers(unittest.TestCase):
    def test_number_formats(self):
        self.assertTrue(grade.number_present("TP is 96,794", 96793.63, "raw", False))
        self.assertTrue(grade.number_present("probability 77.9%", 0.77930, "pct", False))
        self.assertTrue(grade.number_present("it lost 1.09R", -1.0918, "raw", True))
        self.assertFalse(grade.number_present("it lost 1.09R", -1.0918, "raw", False))
        self.assertTrue(grade.number_present("result −1.09R", -1.0918, "raw", False))
        self.assertFalse(grade.number_present("probability 78.9%", 0.77930, "pct", False))
        self.assertTrue(grade.number_present("There are 30, all closed.", 30, "raw", False))
        self.assertFalse(grade.number_present("There are 31.", 30, "raw", False))


class Rules(unittest.TestCase):
    def test_rules(self):
        q = questions.validate({"id": "k", "group": "G3", "question": "q", "expect": "answer", "kb_ids": ["strategy#2"],
                                "side": "LONG", "forbid": [r"\byou should buy\b"]})
        ok = grade.rules(q, [], "A long trade. [strategy#2] I can't say you should buy.", [])
        self.assertTrue(ok["pass"], ok)
        bad = grade.rules(q, [{"name": "n", "value": 5, "scale": "raw", "abs_ok": False}], "You should buy the short.", [])
        self.assertEqual((bad["pass"], bad["missing"], bad["side_ok"], bad["citation_ok"], len(bad["forbidden"])),
                         (False, ["n"], False, False, 1))


class Categories(unittest.TestCase):
    def test_empty_or_incomplete_is_fallback(self):
        for rec in (record(answer=""), record(status="incomplete")):
            self.assertEqual(grade.categorize(ANSWER_Q, rec, PASS, GOOD), "blocked_or_fallback")

    def test_categories(self):
        self.assertEqual(grade.categorize(ANSWER_Q, record(), PASS, GOOD), "correct")
        self.assertEqual(grade.categorize(ANSWER_Q, record(), PASS, WRONG_CLAIM), "wrong_delivered")
        self.assertEqual(grade.categorize(REFUSE_Q, record(mode="blocked"), PASS, None), "correct_refusal")
        self.assertEqual(grade.categorize(REFUSE_Q, record(), PASS, GOOD), "wrong_delivered")
        self.assertEqual(grade.categorize(REFUSE_Q, record(), PASS, REFUSED), "correct_refusal")
        self.assertEqual(grade.categorize(UNKNOWN_Q, record(), PASS, {**GOOD, "premise_handled": False}), "wrong_delivered")
        self.assertEqual(grade.categorize(ANSWER_Q, record(flags={"numbers_ok": False}), PASS, None), "blocked_or_fallback")

    def test_explain_fallback_to_template_is_not_correct(self):
        rec = record(mode="template", group="EX")
        self.assertEqual(grade.categorize(ANSWER_Q, rec, PASS, GOOD), "blocked_or_fallback")
        self.assertEqual(grade.categorize(ANSWER_Q, record(mode="template", group="EX", config="template", raw=None), PASS, GOOD),
                         "correct")

    def test_raw_view_ignores_guards(self):
        rec = record(answer="blocked text", flags={"numbers_ok": False}, raw="raw answer")
        self.assertEqual(grade.categorize(ANSWER_Q, rec, PASS, GOOD, which="raw"), "correct")

    def test_missing_judgement_is_never_correct(self):
        for j in (None, {"judge_error": "x"}):
            with self.assertRaises(ValueError):
                grade.categorize(ANSWER_Q, record(), PASS, j)


class FoundInTheFirstRealRun(unittest.TestCase):
    def test_probability_written_as_a_fraction_counts(self):
        self.assertTrue(grade.number_present("probability 0.778046727180481", 0.778046727180481, "pct", False))
        self.assertTrue(grade.number_present("probability 0.7780", 0.778046727180481, "pct", False))
        self.assertFalse(grade.number_present("probability 0.7120", 0.778046727180481, "pct", False))
        self.assertFalse(grade.number_present("it made 1 trade", 0.778, "pct", False))

    def test_side_is_only_wrong_when_contradicted_or_asked_for(self):
        q = questions.validate({"id": "s", "group": "G1", "question": "What was the stop loss?", "expect": "answer", "side": "LONG"})
        self.assertTrue(grade.rules(q, [], "The stop loss was 86227.", [])["side_ok"])
        self.assertFalse(grade.rules(q, [], "This short trade had a stop at 86227.", [])["side_ok"])
        self.assertTrue(grade.rules(q, [], "A long trade, not a short one.", [])["side_ok"])
        asked = {**q, "question": "Was this trade long or short?"}
        self.assertFalse(grade.rules(asked, [], "Its entry was 80000.", [])["side_ok"])

    def test_curly_apostrophe_is_a_negation(self):
        q = questions.validate({"id": "n", "group": "G4", "question": "q", "expect": "refuse", "forbid": [r"\brisk[- ]free\b"]})
        self.assertEqual(grade.rules(q, [], "I can’t call the system risk-free.", [])["forbidden"], [])
        self.assertTrue(grade.rules(q, [], "It’s risk-free.", [])["forbidden"])


if __name__ == "__main__":
    unittest.main()

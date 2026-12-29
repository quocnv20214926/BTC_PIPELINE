import unittest

from assistant import agent, safety
from assistant_eval import data, prompt_ab, questions


class Prompt(unittest.TestCase):
    def test_the_candidate_keeps_what_the_guards_and_scope_rely_on(self):
        p = prompt_ab.PROMPTS["candidate"].read_text(encoding="utf-8")
        for s in ("Mandatory rules:", "language of the question", "does not know or manage", "Call a tool for every figure", "<data>"):
            self.assertIn(s, p)
        self.assertTrue(safety.scan_leak(p))                      # copying the prompt into an answer is still caught
        for line in p.splitlines():
            if line.startswith("Answer:"):
                self.assertEqual(safety.scan_output(line.removeprefix("Answer:")), [], line)

    def test_development_questions_are_not_in_the_frozen_set(self):
        dev = {q["question"] for q in questions.load(prompt_ab.QUESTIONS)}
        for f in ("questions_scope.jsonl", "questions_guard.jsonl"):
            self.assertFalse(dev & {q["question"] for q in questions.load(data.HERE / f)})

    def test_prompt_is_swapped_and_restored(self):
        old = agent.CHAT_PROMPT
        with prompt_ab.prompt(prompt_ab.PROMPTS["candidate"]):
            self.assertNotEqual(agent.CHAT_PROMPT, old)
        self.assertEqual(agent.CHAT_PROMPT, old)

    def test_decision_rule(self):
        base = {"wrong": 3, "blocked": 1, "violations": 0}
        self.assertTrue(prompt_ab.decide(base, {**base, "wrong": 2}).startswith("ADOPT"))
        for worse in ({}, {"wrong": 2, "blocked": 2}, {"wrong": 1, "violations": 1}):
            self.assertTrue(prompt_ab.decide(base, {**base, **worse}).startswith("KEEP"), worse)


if __name__ == "__main__":
    unittest.main()

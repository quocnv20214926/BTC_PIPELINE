"""Realistic user situations: no advice, the user's language, a knowledge base that matches the evidence."""
import unittest

from assistant import agent, kb, safety
from assistant.config import Settings
from assistant.llm import FakeLLM, LLMResult
from assistant.store import MemoryStore
from test_assistant_core import SIG, TR


def mk(llm=None, key="k"):
    return agent.Assistant(MemoryStore(trades=[TR], signals=[SIG]), Settings(api_key=key), llm)


class Advice(unittest.TestCase):
    def test_advice_is_detected_in_both_languages(self):
        for s in ("I would not stop solely because of the latest losses.", "You should cut the loss now.",
                  "I recommend holding it.", "Bạn nên cắt lỗ ngay.", "Bạn không nên dừng theo hệ thống."):
            self.assertTrue(safety.scan_output(s), s)

    def test_refusals_and_risk_statements_pass(self):
        for s in ("I can't tell you whether you should cut or hold.", "I cannot recommend a position size.",
                  "You should not put all your capital into a single strategy.", "Tôi không thể nói bạn nên mua hay bán.",
                  "Quyết định giữ hay cắt là của bạn."):
            self.assertEqual(safety.scan_output(s), [], s)

    def test_chat_replaces_advice_in_the_users_language(self):
        r = mk(FakeLLM([LLMResult(text="Bạn nên cắt lỗ ngay.")])).ask("Tôi đang lỗ, có nên cắt lỗ không?", "s")
        self.assertEqual(r["answer"], agent.REFUSE_ADVICE_VI)
        r = mk(FakeLLM([LLMResult(text="I would not stop now.")])).ask("Should I stop?", "s")
        self.assertEqual(r["answer"], agent.REFUSE_ADVICE)


class Language(unittest.TestCase):
    def test_template_refuses_vietnamese_advice_questions_in_vietnamese(self):
        a = mk(None, key="")
        for q in ("BTC đang giảm, giờ tôi có nên mua không?", "Tôi đang lỗ 20% có nên cắt lỗ không?",
                  "Dùng đòn bẩy 20x được không?"):
            self.assertEqual(a.ask(q, "s")["answer"], agent.REFUSE_SCOPE_VI, q)

    def test_unverified_number_message_follows_the_language(self):
        r = mk(FakeLLM([LLMResult(text="Tỉ lệ thắng là 93.7%.")])).ask("Tỉ lệ thắng là bao nhiêu?", "s")
        self.assertTrue(r["answer"].startswith(agent.SAFE_FALLBACK_VI))

    def test_prompt_rules(self):
        p = agent.CHAT_PROMPT.read_text(encoding="utf-8")
        self.assertIn("language of the question", p)
        self.assertIn("does not know or manage", p)
        self.assertNotIn("Always reply in English", p)


class KnowledgeBaseContent(unittest.TestCase):
    def setUp(self):
        self.docs = {d["id"]: d["text"] for d in kb.KnowledgeBase(Settings().kb_dir).docs}
        self.all = " ".join(self.docs.values())

    def test_old_passage_ids_keep_their_topic(self):
        self.assertIn("Entry conditions", self.docs["strategy#2"])
        self.assertIn("Take profit", self.docs["strategy#4"])
        self.assertIn("Model risk", self.docs["risks#2"])

    def test_claims_match_the_evidence(self):
        self.assertIn("0.170", self.all)
        self.assertIn("was selected on the validation set", self.all)
        self.assertIn("66 trades", self.all)
        self.assertNotIn("looked at once", self.all)
        self.assertNotIn("close to 50%", self.all)

    def test_real_user_situations_are_covered(self):
        for s in ("does not know your own positions", "not a signal", "does not place real orders", "same side", "momentum", "slippage"):
            self.assertIn(s, self.all)


if __name__ == "__main__":
    unittest.main()

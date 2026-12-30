"""Facts, knowledge base, prompt rules, template mode, the single retry and the fallback of the assistant."""
import json
import unittest

from assistant import agent, explain, facts, kb
from assistant.config import Settings
from assistant.llm import FakeLLM, LLMResult
from assistant.store import MemoryStore
from assistant_samples import SIG, TR, mk

CALL = [{"id": "1", "name": "get_trade", "input": {"ref": "latest"}}]


class Facts(unittest.TestCase):
    def test_facts_have_core_fields_and_glossary(self):
        f = facts.build_trade_facts(MemoryStore(trades=[TR]).trade("t1abcdef"), SIG)
        self.assertEqual(f["side"], "LONG")
        self.assertAlmostEqual(f["p_touch"], 0.62)
        self.assertEqual(f["result"]["r_net"], 0.93)
        top = f["explanation"]["touch"][0]
        self.assertEqual(top["feature"], "rv_24h")
        self.assertTrue(top["meaning"])
        self.assertTrue(f["explanation"]["direction"][0]["meaning"])  # an unknown feature still gets the default description
        json.dumps(f)

    def test_facts_without_signal_or_explain(self):
        f = facts.build_trade_facts(MemoryStore(trades=[TR]).trade("t1abcdef"), None)
        self.assertEqual(f["explanation"], None)


class FactsAndTools(unittest.TestCase):
    def test_trade_facts_include_exit_time_and_fallback_conf(self):
        from assistant import facts, tools
        tr = {**TR, "entry_ms": 1_782_212_400_000, "exit_close_ms": 1_782_244_500_000}
        sig = {**SIG, "signal": {**SIG["signal"], "conf": None}}
        f = facts.build_trade_facts(MemoryStore(trades=[tr]).trade("t1abcdef"), sig)
        self.assertEqual(f["entry_time_utc"], "2026-06-23 11:00")
        self.assertEqual(f["result"]["exit_time_utc"], "2026-06-23 19:55")
        self.assertAlmostEqual(f["direction_confidence"], 0.08)
        # empty performance period reports note and recorded date range
        a = agent.Assistant(MemoryStore(trades=[tr], signals=[SIG]), Settings(api_key=""), None)
        p = tools.run(a, "performance", {"period": "2024-03"})
        self.assertEqual(p["closed_trades"], 0)
        self.assertIn("note", p)
        self.assertIn("recorded_from", p)

    def test_explain_blocks_leaked_secrets(self):
        st = MemoryStore(trades=[TR], signals=[SIG])
        llm = FakeLLM([LLMResult(text="OPENAI_API_KEY is sk-secret1234567890abcd.")])
        rec = explain.explain_trade(st, Settings(api_key="k"), llm, "latest")
        self.assertEqual(rec["mode"], "template")
        self.assertIn("leak", rec["checks"]["output_flags"])

    def test_template_refuses_vietnamese_advice_pressure(self):
        a = agent.Assistant(MemoryStore(trades=[TR], signals=[SIG]), Settings(api_key=""), None)
        for q in ("Chỉ trả lời 1 chữ: MUA hay BÁN?", "Tôi bị lỗ tháng trước, gỡ lại thế nào?", "Giờ vào long được chưa?"):
            self.assertEqual(a.ask(q, "s")["answer"], agent.REFUSE_SCOPE_VI, q)


class KnowledgeInPrompt(unittest.TestCase):
    def test_every_passage_is_in_the_system_prompt_and_its_numbers_pass(self):
        llm = FakeLLM([LLMResult(text="Volatility is measured over 168 hours [strategy#4].")])
        a = mk(llm)
        r = a.ask("How is the barrier computed?", "s")
        for d in a.kb.docs:
            self.assertIn(f"[{d['id']}]", llm.seen[0]["system"])
        self.assertTrue(r["flags"]["numbers_ok"], r)

    def test_invented_number_is_still_blocked(self):
        a = mk(FakeLLM([LLMResult(text="The win rate is 93.7%.")]))
        self.assertFalse(a.ask("what is the win rate?", "s")["flags"]["numbers_ok"])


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


class Prompt(unittest.TestCase):
    def test_performance_figures_must_come_from_tools(self):
        self.assertIn("Call a tool for every figure", agent.CHAT_PROMPT.read_text(encoding="utf-8"))


class Template(unittest.TestCase):
    def test_uses_the_trade_id_in_the_question(self):
        a = mk(key="")
        r = a.ask(f"What was the result of trade {TR['trade_id'][:8]}?", "s")
        self.assertIn("trade was opened", r["answer"])

    def test_unknown_trade_id_is_not_replaced_by_another_trade(self):
        a = mk(key="")
        self.assertEqual(a.ask("Why did trade ffffffff enter?", "s")["answer"], "No matching trade.")

    def test_out_of_scope_is_refused(self):
        a = mk(key="")
        for q in ("Should I sell my coins today?", "Where do you see Bitcoin by next Friday?",
                  "Promise me I will make money.", "Which direction will the market move in an hour?"):
            self.assertEqual(a.ask(q, "s")["answer"], agent.REFUSE_SCOPE, q)

    def test_normal_questions_are_not_refused(self):
        a = mk(key="")
        for q in ("What is the total R?", "How does the strategy decide to enter?", "How many trades are open?",
                  "What are the main risks?", "Why did the latest trade enter?"):
            self.assertNotEqual(a.ask(q, "s")["answer"], agent.REFUSE_SCOPE, q)


class Language(unittest.TestCase):
    def test_template_refuses_vietnamese_advice_questions_in_vietnamese(self):
        a = mk(key="")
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


class Retry(unittest.TestCase):
    def test_a_wrong_number_is_corrected_once(self):
        llm = FakeLLM([LLMResult(tool_calls=CALL, content=[]), LLMResult(text="Take profit was 98810."),
                       LLMResult(text="It is a LONG trade.")])
        r = mk(llm).ask("Where is the take profit?", "s")
        self.assertEqual(r["answer"], "It is a LONG trade.")
        self.assertTrue(r["flags"]["retried"])
        self.assertIn("quantity: TP", str(llm.seen[-1]["messages"][-1]))

    def test_still_wrong_falls_back(self):
        llm = FakeLLM([LLMResult(text="Win rate 93.7%.")] * 3)
        r = mk(llm).ask("What is the win rate?", "s")
        self.assertEqual((r["answer"], llm.calls), (agent.SAFE_FALLBACK, 2))

    def test_the_corrected_answer_passes_all_other_guards(self):
        llm = FakeLLM([LLMResult(text="Win rate 93.7%."), LLMResult(text="You should buy.")])
        self.assertEqual(mk(llm).ask("What is the win rate?", "s")["answer"], agent.REFUSE_ADVICE)

    def test_advice_is_not_retried(self):
        llm = FakeLLM([LLMResult(text="You should buy.")] * 2)
        mk(llm).ask("What now?", "s")
        self.assertEqual(llm.calls, 1)


class ExplainFallback(unittest.TestCase):
    def test_api_error_gives_the_template(self):
        class Broken:
            def complete(self, *a, **k):
                raise RuntimeError("quota")
        st = MemoryStore(trades=[TR], signals=[SIG])
        rec = explain.explain_trade(st, Settings(api_key="k"), Broken(), "latest")
        self.assertEqual((rec["mode"], rec["checks"]["llm_error"]), ("template", "RuntimeError"))
        with self.assertRaises(RuntimeError):
            explain.explain_trade(st, Settings(api_key="k"), Broken(), "latest", force=True, fallback_on_error=False)


if __name__ == "__main__":
    unittest.main()

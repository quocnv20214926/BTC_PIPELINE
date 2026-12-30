"""Every number in an answer must come from the facts, with the right sign and under the right name."""
import unittest

from assistant import agent, numcheck
from assistant.config import Settings
from assistant.llm import FakeLLM, LLMResult
from assistant.store import MemoryStore
from assistant_samples import SIG, TR

WIN = {"trade_id": "abc12345", "side": "LONG", "TP": 50000.0, "SL": 48000.0, "p_touch": 0.72, "thr_touch": 0.61,
       "thr_long": 0.05, "thr_short": 0.08, "result": {"r_net": 0.93, "r_gross": 1.0}}
LOSS = {**WIN, "side": "SHORT", "TP": 48000.0, "SL": 50000.0, "result": {"r_net": -1.07, "r_gross": -1.0}}
TRADE = {"trade_id": "abc12345", "side": "LONG", "TP": 88230.0, "SL": 86226.9, "p_touch": 0.778046,
         "thr_touch": 0.582311, "result": {"r_net": 0.91291, "r_gross": 0.99999}}


class Basics(unittest.TestCase):
    F = {"a": 0.62, "b": [101200.0, 0.93], "c": {"x": 12}}

    def test_supported_numbers_pass(self):
        r = numcheck.check("Touch probability 62%, profit 0.93R, TP 101,200 and 12 trades.", self.F)
        self.assertTrue(r["ok"], r)

    def test_invented_number_fails(self):
        r = numcheck.check("Win probability 87%.", self.F)
        self.assertFalse(r["ok"])
        self.assertIn(87.0, r["unsupported"])

    def test_small_integers_ignored(self):
        self.assertTrue(numcheck.check("There are 3 main reasons.", self.F)["ok"])


class UnicodeMinus(unittest.TestCase):
    def test_minus_sign_and_non_breaking_hyphen_are_negative_numbers(self):
        for s in ("total −2.88R", "total ‑2.88R"):
            self.assertTrue(numcheck.check(s, {"total_r": -2.88})["ok"], s)
        self.assertFalse(numcheck.check("total −7.77R", {"total_r": -2.88})["ok"])

    def test_dash_used_as_a_range_stays_positive(self):
        self.assertTrue(numcheck.check("between 100–200", {"a": 100, "b": 200})["ok"])


class NamedQuantities(unittest.TestCase):
    def bad(self, text, f=WIN):
        return (not numcheck.check(text, f)["ok"]) or bool(numcheck.field_conflicts(text, f))

    def test_wrong_quantity_is_caught(self):
        for t in ("Xác suất chạm là 61%, ngưỡng 72%.", "Chốt lời ở 48000, cắt lỗ ở 50000.", "The threshold was 0.72.",
                  "Lệnh này lỗ 0.93R.", "It lost 0.93R.", "The result was -0.93R.", "Dừng lỗ đặt tại 50000."):
            self.assertTrue(self.bad(t), t)
        for t in ("The trade earned 1.07R.", "Lệnh này lãi 1,07R.", "The result was +1.07R."):
            self.assertTrue(self.bad(t, LOSS), t)

    def test_right_quantity_passes(self):
        for t in ("Xác suất chạm 72%, ngưỡng 61%.", "Lệnh lãi 0,93R.", "Chốt lời 50000, cắt lỗ 48000.", "Net result +0.93R.",
                  "The touch probability was 0.72, above the 0.61 threshold.", "The direction score passed the threshold of 0.05.",
                  "It did not lose 0.93R; it gained 0.93R.", "Take profit was hit, for a gain of 0.93R."):
            self.assertFalse(self.bad(t), t)
        for t in ("Lệnh lỗ 1.07R.", "Lệnh thua, mất 1,07R sau phí.", "It lost 1.07R after fees.", "Not profitable: -1.07R.",
                  "Lệnh không chạm chốt lời và lỗ 1.07R."):
            self.assertFalse(self.bad(t, LOSS), t)

    def test_a_comma_can_be_a_thousands_separator(self):
        self.assertFalse(self.bad("Take profit 50,000."))
        self.assertTrue(self.bad("Take profit 51,000."))

    def test_two_levels_written_together(self):
        for t in ("TP / SL: 50000.00 / 48000.00", "**TP and SL:** 50000 and 48000", "Chốt lời / cắt lỗ: 50000 / 48000"):
            self.assertFalse(self.bad(t), t)
        self.assertTrue(self.bad("TP / SL: 48000 / 50000"))
        self.assertTrue(self.bad("SL / TP: 50000 / 48000"))

    def test_the_neutral_level_of_the_direction_score(self):
        self.assertFalse(self.bad("p_up is above 0.5, so it leans LONG."))
        for t in ("The win rate is 50%.", "It made 0.5R.", "The win rate is 50.0000%.", "It lost 0.5%."):
            self.assertTrue(self.bad(t), t)

    def test_a_trade_id_is_not_a_price(self):
        self.assertEqual(numcheck.field_conflicts("The stop loss for trade 563644d1 is 48000.", WIN), [])

    def test_paraphrased_levels_and_iso_timestamps(self):
        self.assertTrue(self.bad("The LONG trade targeted 48000 and had a stop at 50000."))
        self.assertFalse(self.bad("The LONG trade targeted 50000 and had a stop at 48000."))
        self.assertTrue(self.bad("The threshold in that bar was 0.72."))
        self.assertFalse(self.bad("The threshold in that bar was 0.61."))
        self.assertTrue(numcheck.check("Closed at 2026-06-23 19:55 UTC.", {"exit": "2026-06-23T19:55:00Z"})["ok"])
        self.assertFalse(self.bad("Stopped trading in 2026-06."))


class Fields(unittest.TestCase):
    def conflicts(self, text, facts=(TRADE,)):
        return numcheck.field_conflicts(text, list(facts))

    def test_correct_answers_pass(self):
        for s in ("The take-profit was 88230 and the stop loss 86,227.",
                  "The touch probability was 0.7780, above the 0.5823 threshold.",
                  "Touch probability: **77.8%**. Net result +0.91R, gross 1.00 R.",
                  "It lost nothing: take profit (TP) at **88230.00**.", "Each trade risks 1R."):
            self.assertEqual(self.conflicts(s), [], s)

    def test_swaps_and_unit_errors_are_caught(self):
        self.assertEqual(self.conflicts("The take profit was 86227."), ["TP"])
        self.assertEqual(self.conflicts("Stop loss: 88,230."), ["SL"])
        self.assertEqual(self.conflicts("The touch probability of 58.2% was high."), ["p_touch"])
        self.assertEqual(self.conflicts("The result was +91.29R."), ["R"])

    def test_skipped_when_facts_cover_more_than_one_trade_or_totals(self):
        self.assertEqual(self.conflicts("The take profit was 1.5.", [TRADE, {**TRADE, "trade_id": "zzz99999"}]), [])
        self.assertEqual(self.conflicts("Total was -2.88R.", [TRADE, {"total_r": -2.88}]), [])

    def test_agent_blocks_a_swapped_level(self):
        llm = FakeLLM([LLMResult(tool_calls=[{"id": "1", "name": "get_trade", "input": {"ref": "latest"}}], content=[]),
                       LLMResult(text="The take profit was 98810.")])
        a = agent.Assistant(MemoryStore(trades=[TR], signals=[SIG]), Settings(api_key="k"), llm)
        r = a.ask("Where is the take profit of the latest trade?", "s")
        self.assertFalse(r["flags"]["numbers_ok"], r)


class QuestionNumbers(unittest.TestCase):
    def test_a_number_from_the_question_may_be_repeated_only_when_denied(self):
        q = "What is the alpha against the S&P 500?"
        self.assertTrue(numcheck.check("Alpha against the S&P 500 is not documented.", {}, q)["ok"])
        self.assertFalse(numcheck.check("Yes, it beat the S&P 500.", {}, q)["ok"])
        self.assertFalse(numcheck.check("The win rate is 80%.", {}, "Is the win rate 80%?")["ok"])
        self.assertTrue(numcheck.check("The win rate is not 80%.", {}, "Is the win rate 80%?")["ok"])

    def test_other_unsupported_numbers_stay_blocked(self):
        self.assertFalse(numcheck.check("It is not 80% but 93.7%.", {}, "Is it 80%?")["ok"])


class LossWording(unittest.TestCase):
    def test_a_loss_may_be_written_without_the_minus_sign(self):
        f = {"r_net": -1.0999999999999948}
        self.assertTrue(numcheck.check("Trade 5b15f692 lost 1.10R net after fees.", f)["ok"])
        self.assertTrue(numcheck.check("It was a loss of 1.10R.", f)["ok"])
        self.assertFalse(numcheck.check("The trade made 1.10R.", f)["ok"])
        self.assertFalse(numcheck.check("It lost 7.35R.", f)["ok"])


if __name__ == "__main__":
    unittest.main()

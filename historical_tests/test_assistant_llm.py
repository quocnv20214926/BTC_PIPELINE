"""OpenAILLM: translation between the agent's message format and the OpenAI Responses API (no network)."""
import os
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from assistant import tools as T
from assistant.config import get_settings
from assistant.llm import OpenAILLM


class Item(NS):
    def model_dump(self, **kw):
        return dict(self.__dict__)


def response(output, text="", status="completed", tin=11, tout=7):
    return NS(output=output, output_text=text, status=status, usage=NS(input_tokens=tin, output_tokens=tout))


class FakeResponses:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def create(self, **kw):
        self.seen.append(kw)
        return self.replies.pop(0)


def mk(*replies, **kw):
    api = FakeResponses(*replies)
    return OpenAILLM("sk-test", client=NS(responses=api), **kw), api


class Request(unittest.TestCase):
    def test_system_prompt_tools_and_limits(self):
        llm, api = mk(response([], "hi"))
        llm.complete("SYS", [{"role": "user", "content": "q"}], "gpt-5.6-luna", 900, T.TOOLS)
        kw = api.seen[0]
        self.assertEqual((kw["model"], kw["instructions"], kw["max_output_tokens"]), ("gpt-5.6-luna", "SYS", 900))
        self.assertEqual(kw["input"], [{"role": "user", "content": "q"}])
        self.assertFalse(kw["store"])
        self.assertEqual(kw["include"], ["reasoning.encrypted_content"])
        self.assertEqual(kw["reasoning"], {"effort": "low"})
        self.assertNotIn("temperature", kw)
        first = kw["tools"][0]
        self.assertEqual((first["type"], first["name"]), ("function", T.TOOLS[0]["name"]))
        self.assertEqual(first["parameters"], T.TOOLS[0]["input_schema"])
        self.assertFalse(first["strict"])

    def test_no_tools_key_without_tools(self):
        llm, api = mk(response([], "hi"))
        llm.complete("SYS", [{"role": "user", "content": "q"}], "m")
        self.assertNotIn("tools", api.seen[0])


class Reply(unittest.TestCase):
    def test_text_and_usage(self):
        llm, _ = mk(response([], "answer", tin=30, tout=4))
        r = llm.complete("S", [{"role": "user", "content": "q"}], "m")
        self.assertEqual((r.text, r.tool_calls, r.tokens_in, r.tokens_out, llm.calls), ("answer", [], 30, 4, 1))

    def test_tool_round_trip(self):
        reasoning = Item(type="reasoning", id="rs_1", encrypted_content="x")
        call = Item(type="function_call", call_id="c1", name="get_trade", arguments='{"ref": "latest"}')
        llm, api = mk(response([reasoning, call]), response([], "done"))
        msgs = [{"role": "user", "content": "q"}]
        r = llm.complete("S", msgs, "m", 100, T.TOOLS)
        self.assertEqual(r.tool_calls, [{"id": "c1", "name": "get_trade", "input": {"ref": "latest"}}])
        # the agent appends exactly these two messages before calling again
        msgs += [{"role": "assistant", "content": r.content},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "DATA"}]}]
        llm.complete("S", msgs, "m", 100, T.TOOLS)
        sent = api.seen[1]["input"]
        self.assertEqual([i.get("type", i.get("role")) for i in sent],
                         ["user", "reasoning", "function_call", "function_call_output"])
        self.assertEqual(sent[-1], {"type": "function_call_output", "call_id": "c1", "output": "DATA"})

    def test_malformed_arguments_become_empty(self):
        bad = Item(type="function_call", call_id="c1", name="performance", arguments="{oops")
        llm, _ = mk(response([bad]))
        self.assertEqual(llm.complete("S", [{"role": "user", "content": "q"}], "m").tool_calls[0]["input"], {})

    def test_incomplete_response_is_marked(self):
        llm, _ = mk(response([], "half", status="incomplete"))
        self.assertEqual(llm.complete("S", [{"role": "user", "content": "q"}], "m").stop_reason, "incomplete")


class Config(unittest.TestCase):
    def settings(self, env):
        with mock.patch("assistant.config.load_env"), mock.patch.dict(os.environ, env, clear=True):
            return get_settings()

    def test_defaults_are_gpt_luna(self):
        s = self.settings({"OPENAI_API_KEY": "sk-x"})
        self.assertEqual((s.api_key, s.model_chat, s.model_explain), ("sk-x", "gpt-5.6-luna", "gpt-5.6-luna"))
        self.assertEqual(s.reasoning_effort, "low")
        self.assertNotEqual(s.model_judge, s.model_chat)

    def test_llm_branch_model_and_anthropic_key_are_ignored(self):
        s = self.settings({"LLM_MODEL": "claude-haiku-4-5-20251001", "ANTHROPIC_API_KEY": "sk-ant"})
        self.assertEqual((s.api_key, s.model_chat), ("", "gpt-5.6-luna"))


class ExplainBudget(unittest.TestCase):
    def test_explain_uses_configured_output_limit(self):
        """Reasoning tokens count against the output limit, so explain must not hard-code a small one."""
        from assistant import explain
        from assistant.config import Settings
        from assistant.llm import FakeLLM, LLMResult
        from assistant.store import MemoryStore
        from test_assistant_core import SIG, TR

        class Spy(FakeLLM):
            def complete(self, system, messages, model, max_tokens=1200, tools=None):
                self.limit = max_tokens
                return super().complete(system, messages, model, max_tokens, tools)

        llm = Spy([LLMResult(text="A LONG trade.")])
        explain.explain_trade(MemoryStore(trades=[TR], signals=[SIG]), Settings(api_key="k", max_tokens=3210), llm, "latest")
        self.assertEqual(llm.limit, 3210)


if __name__ == "__main__":
    unittest.main()

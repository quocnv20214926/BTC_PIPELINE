"""Call the OpenAI SDK directly (no LangGraph). FakeLLM for tests/eval."""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class LLMResult:
    text: str = ""
    tool_calls: list = field(default_factory=list)   # [{"id","name","input"}]
    content: list = field(default_factory=list)      # raw content blocks to feed back into the conversation
    stop_reason: str = "end_turn"
    tokens_in: int = 0
    tokens_out: int = 0


class OpenAILLM:
    """OpenAI Responses API. The agent keeps its own message format (assistant = LLMResult.content, tool results =
    {"type": "tool_result", ...}); it is translated here. Responses are not stored on the provider side (store=False),
    so reasoning items are returned encrypted and sent back within the same tool loop."""

    def __init__(self, api_key: str, temperature: float | None = None, reasoning_effort: str = "low", client=None):
        if client is None:
            import openai
            client = openai.OpenAI(api_key=api_key, max_retries=2, timeout=60)
        self.client = client
        self.temperature, self.reasoning_effort = temperature, reasoning_effort
        self.calls = 0

    @staticmethod
    def _input(messages: list) -> list:
        out = []
        for m in messages:
            c = m["content"]
            if isinstance(c, str):
                out.append({"role": m["role"], "content": c})
            elif m["role"] == "assistant":
                out.extend(c)                                  # output items of the previous reply
            else:
                out.extend({"type": "function_call_output", "call_id": r["tool_use_id"], "output": r["content"]} for r in c)
        return out

    def complete(self, system: str, messages: list, model: str, max_tokens: int = 2000, tools: list | None = None) -> LLMResult:
        kw = dict(model=model, instructions=system, input=self._input(messages), max_output_tokens=max_tokens,
                  store=False, include=["reasoning.encrypted_content"])
        if self.reasoning_effort:
            kw["reasoning"] = {"effort": self.reasoning_effort}
        if tools:
            kw["tools"] = [{"type": "function", "name": t["name"], "description": t["description"],
                            "parameters": t["input_schema"], "strict": False} for t in tools]
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        self.calls += 1
        r = self.client.responses.create(**kw)
        calls = []
        for i in r.output:
            if i.type == "function_call":
                try:
                    args = json.loads(i.arguments or "{}")
                except ValueError:
                    args = {}
                calls.append({"id": i.call_id, "name": i.name, "input": args if isinstance(args, dict) else {}})
        content = [i.model_dump(exclude_none=True) for i in r.output]
        return LLMResult(text=r.output_text or "", tool_calls=calls, content=content, stop_reason=r.status or "",
                         tokens_in=r.usage.input_tokens, tokens_out=r.usage.output_tokens)


class FakeLLM:
    """Return the predefined LLMResults in order; count the calls."""

    def __init__(self, script: list[LLMResult]):
        self.script, self.calls, self.seen = list(script), 0, []

    def complete(self, system, messages, model, max_tokens=1200, tools=None) -> LLMResult:
        self.calls += 1
        self.seen.append({"system": system, "messages": messages, "model": model, "tools": tools})
        if not self.script:
            raise RuntimeError("FakeLLM script exhausted")
        return self.script.pop(0)

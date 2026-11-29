"""Gọi Anthropic SDK trực tiếp (không LangGraph). FakeLLM cho test/eval."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LLMResult:
    text: str = ""
    tool_calls: list = field(default_factory=list)   # [{"id","name","input"}]
    content: list = field(default_factory=list)      # khối nội dung thô để đưa lại vào hội thoại
    stop_reason: str = "end_turn"
    tokens_in: int = 0
    tokens_out: int = 0


class AnthropicLLM:
    def __init__(self, api_key: str, temperature: float | None = None):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key, max_retries=2, timeout=60)
        self.temperature = temperature
        self.calls = 0

    def complete(self, system: str, messages: list, model: str, max_tokens: int = 1200, tools: list | None = None) -> LLMResult:
        kw = dict(model=model, system=system, messages=messages, max_tokens=max_tokens)
        if tools:
            kw["tools"] = tools
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        self.calls += 1
        r = self.client.messages.create(**kw)
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [{"id": b.id, "name": b.name, "input": dict(b.input)} for b in r.content if b.type == "tool_use"]
        content = [b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else b for b in r.content]
        return LLMResult(text=text, tool_calls=calls, content=content, stop_reason=r.stop_reason or "",
                         tokens_in=r.usage.input_tokens, tokens_out=r.usage.output_tokens)


class FakeLLM:
    """Trả lần lượt các LLMResult đã định sẵn; đếm số lần gọi."""

    def __init__(self, script: list[LLMResult]):
        self.script, self.calls, self.seen = list(script), 0, []

    def complete(self, system, messages, model, max_tokens=1200, tools=None) -> LLMResult:
        self.calls += 1
        self.seen.append({"system": system, "messages": messages, "model": model, "tools": tools})
        if not self.script:
            raise RuntimeError("FakeLLM hết kịch bản")
        return self.script.pop(0)

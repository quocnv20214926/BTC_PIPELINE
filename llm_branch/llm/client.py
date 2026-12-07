"""Gọi OpenAI Responses API cho nhánh LLM (dùng chung cho run_llm.py và check_llm.py)."""

from __future__ import annotations

import config


def make_client(max_retries: int = 6):
    try:
        import openai
    except ImportError:
        raise SystemExit("Chưa cài thư viện: pip install openai")
    return openai.OpenAI(api_key=config.api_key(), max_retries=max_retries, timeout=120)


def check_model(model_id: str):
    """Chặn trước khi gọi: tên model của nhà cung cấp khác (ví dụ LLM_MODEL=claude-... còn sót trong .env)."""
    if not model_id.startswith("gpt-"):
        raise SystemExit(f"Model {model_id!r} không phải model OpenAI. Sửa LLM_MODEL trong .env (ví dụ {config.DEFAULT_MODEL}) "
                         "hoặc truyền --model. Kết quả Claude cũ chỉ còn chấm lại được (evaluate.py), không gọi lại.")


def call(client, model_id: str, system: str | None, user: str) -> tuple[str, dict]:
    check_model(model_id)
    kw = dict(model=model_id, input=user, max_output_tokens=config.MAX_TOKENS, store=False)
    if system:
        kw["instructions"] = system
    if config.REASONING_EFFORT:
        kw["reasoning"] = {"effort": config.REASONING_EFFORT}
    r = client.responses.create(**kw)
    return (r.output_text or "").strip(), {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
                                           "stop_reason": r.status, "reasoning_effort": config.REASONING_EFFORT}

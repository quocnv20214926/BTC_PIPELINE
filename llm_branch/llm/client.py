"""Calls of the OpenAI Responses API (shared by run_llm.py and check_llm.py)."""

from __future__ import annotations

import config


def make_client(max_retries: int = 6):
    try:
        import openai
    except ImportError:
        raise SystemExit("Library missing: pip install openai")
    return openai.OpenAI(api_key=config.api_key(), max_retries=max_retries, timeout=120)


def check_model(model_id: str):
    """Stop before the call if the model belongs to another provider (e.g. an old LLM_MODEL=claude-... in .env)."""
    if not model_id.startswith("gpt-"):
        raise SystemExit(f"Model {model_id!r} is not an OpenAI model. Set LLM_MODEL in .env (e.g. {config.DEFAULT_MODEL}) "
                         "or pass --model. The old Claude runs can only be scored again (evaluate.py).")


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

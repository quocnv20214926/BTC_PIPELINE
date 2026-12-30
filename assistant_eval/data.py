"""Frozen evaluation data and an assistant wired to it (in memory: no database, no Docker, no historical_data)."""
from __future__ import annotations

import contextlib
import copy
import json
import os
from dataclasses import replace
from pathlib import Path

from assistant import tools
from assistant.agent import Assistant
from assistant.config import Settings, load_env
from assistant.store import MemoryStore

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures" / "trades.json"
FIXTURES_SCOPE = HERE / "fixtures_scope" / "trades.json"     # adds signals, backtest results and heartbeats
RESULTS = HERE.parent / "artifacts" / "assistant_eval"
MODEL = "gpt-5.6-luna"
HUGE_TOKENS, HUGE_RATE = 10**12, 10**9


def load(path: Path | None = None) -> dict:
    path = Path(path or FIXTURES)
    return json.loads(path.read_text(encoding="utf-8"))


def eval_settings(effort: str | None) -> Settings:
    """effort None -> template mode. Limits are raised so the assistant's own budgets never interfere with measuring."""
    limits = dict(daily_token_budget=HUGE_TOKENS, rate_per_min=HUGE_RATE, rate_per_day=HUGE_RATE)
    if effort is None:
        return Settings(api_key="", model_chat=MODEL, model_explain=MODEL, **limits)
    load_env()
    return Settings(api_key=os.environ.get("OPENAI_API_KEY") or "dry-run", model_chat=MODEL, model_explain=MODEL,
                    reasoning_effort=effort, **limits)


def make_assistant(llm=None, settings: Settings | None = None, fx: dict | None = None) -> Assistant:
    fx = copy.deepcopy(fx if fx is not None else load())
    store = MemoryStore(trades=fx["trades"], signals=fx["signals"], state=fx["state"], heartbeats=fx.get("heartbeats"))
    settings = settings or eval_settings(None)
    backtest = Path(FIXTURES).parent / "backtest"
    if backtest.is_dir():                                   # a frozen copy next to the fixtures, if there is one
        settings = replace(settings, artifacts_dir=backtest)
    return Assistant(store, settings, llm)


@contextlib.contextmanager
def frozen_clock(now_ms: int):
    """The tools compute '30d', 'month' and 'ytd' from the current time; pin it to the fixture's time."""
    old = tools.now_ms
    tools.now_ms = lambda: now_ms
    try:
        yield
    finally:
        tools.now_ms = old

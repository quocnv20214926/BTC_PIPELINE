"""LLM settings of the 7-day outlook.

In .env at the project root:
    OPENAI_API_KEY=...
    LLM_MODEL=gpt-5.6-luna            # main model
    LLM_MODEL_REF=                    # reference model, empty = no comparison
    LLM_REASONING_EFFORT=low          # none | low | medium | high | xhigh | max

Look-ahead: a model has seen data up to its knowledge cutoff and may "remember" BTC prices. It is only evaluated from its eval_start on
(knowledge cutoff + at least one month).
  - GPT-5.6 Luna: knowledge cutoff 2026-02-16 (developers.openai.com/api/docs/models/gpt-5.6-luna). The split below was fixed on
    2026-12-03, before any result of this model.
  - Haiku 4.5 and 5.5: kept to score the old runs in historical_data/llm/runs/ again (no API calls).
Another model needs one more line in MODELS, from its documentation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "llm_branch" / "sources"))
from common import load_env  # noqa: E402

DEFAULT_MODEL = "gpt-5.6-luna"
DEFAULT_REF_MODEL = ""
MAX_TOKENS = 4000                  # output limit, reasoning tokens included


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


# model -> (knowledge cutoff, eval_start, dev_end). [eval_start, dev_end): prompt development; from dev_end: test.
MODELS = {
    "gpt-5.6-luna": (_ts("2026-02-16"), _ts("2026-04-01"), _ts("2026-08-01")),
    "claude-haiku-4-5-20251001": (_ts("2025-07-31"), _ts("2025-09-01"), _ts("2026-01-01")),
    "claude-haiku-5-5": (_ts("2026-06-30"), _ts("2026-08-01"), _ts("2026-08-01")),  # reference only, no dev
}


load_env()
REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT", "low")


def model() -> str:
    load_env()
    return os.environ.get("LLM_MODEL") or DEFAULT_MODEL


def ref_model() -> str:
    load_env()
    return os.environ.get("LLM_MODEL_REF", DEFAULT_REF_MODEL)


def api_key() -> str:
    load_env()
    k = os.environ.get("OPENAI_API_KEY", "").strip()
    if not k:
        raise SystemExit("OPENAI_API_KEY missing in .env at the project root.")
    return k


def split_of(day, model_id: str | None = None) -> str:
    """'leak' if the model may already know the day; otherwise 'dev' or 'test'."""
    _, start, dev_end = MODELS[model_id or model()]
    d = pd.Timestamp(day)
    d = d.tz_localize("UTC") if d.tzinfo is None else d
    if d < start:
        return "leak"
    return "dev" if d < dev_end else "test"

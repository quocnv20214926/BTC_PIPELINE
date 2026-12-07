"""Cấu hình LLM cho nhánh nhận định xu hướng 7 ngày.

Khoá API đặt trong .env ở gốc BTC_PIPELINE:
    OPENAI_API_KEY=...
    LLM_MODEL=gpt-5.6-luna            # model chính
    LLM_MODEL_REF=                    # model đối chiếu, để trống nếu không so
    LLM_REASONING_EFFORT=low          # none | low | medium | high | xhigh | max

Chống nhìn trước (look-ahead): model đã thấy dữ liệu đến hết mốc kiến thức, nên có thể "nhớ" giá BTC.
Chỉ được đánh giá trên các ngày từ eval_start của model trở đi (mốc kiến thức + ít nhất 1 tháng đệm).
  - GPT-5.6 Luna: mốc kiến thức 16/02/2026 (developers.openai.com/api/docs/models/gpt-5.6-luna).
    Mốc chia dưới đây được chốt ngày 2026-12-03, trước khi có bất kỳ kết quả nào của model này.
  - Haiku 4.5 và 5.5: giữ lại để chấm lại kết quả cũ trong historical_data/llm/runs/ (không còn gọi API).
Muốn thêm model khác thì phải thêm một dòng vào MODELS theo tài liệu của model đó.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "llm_branch" / "sources"))
from common import load_env  # noqa: E402

PROVIDER = "openai"
DEFAULT_MODEL = "gpt-5.6-luna"
DEFAULT_REF_MODEL = ""
MAX_TOKENS = 4000                  # giới hạn đầu ra, gồm cả token suy luận


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


# model -> (mốc kiến thức / dữ liệu huấn luyện, eval_start, dev_end). [eval_start, dev_end): chỉnh prompt; từ dev_end: kiểm tra.
MODELS = {
    "gpt-5.6-luna": (_ts("2026-02-16"), _ts("2026-04-01"), _ts("2026-08-01")),
    "claude-haiku-4-5-20251001": (_ts("2025-07-31"), _ts("2025-09-01"), _ts("2026-01-01")),
    "claude-haiku-5-5": (_ts("2026-06-30"), _ts("2026-08-01"), _ts("2026-08-01")),  # chỉ để đối chiếu, không dev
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
        raise SystemExit("Thiếu OPENAI_API_KEY trong .env ở gốc BTC_PIPELINE.")
    return k


def split_of(day, model_id: str | None = None) -> str:
    """'leak' nếu ngày nằm trong vùng model có thể đã biết; 'dev' hoặc 'test' nếu sau đó."""
    _, start, dev_end = MODELS[model_id or model()]
    d = pd.Timestamp(day)
    d = d.tz_localize("UTC") if d.tzinfo is None else d
    if d < start:
        return "leak"
    return "dev" if d < dev_end else "test"

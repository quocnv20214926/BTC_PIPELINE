"""Cấu hình LLM cho nhánh nhận định xu hướng 7 ngày.

Khoá API đặt trong .env ở gốc BTC_PIPELINE:
    ANTHROPIC_API_KEY=...
    LLM_MODEL=claude-haiku-4-5-20251001      # model chính
    LLM_MODEL_REF=claude-haiku-5-5           # model đối chiếu (chỉ so trên đoạn chung sau mốc của nó)

Chống nhìn trước (look-ahead): model đã thấy dữ liệu đến hết mốc huấn luyện, nên có thể "nhớ" giá BTC.
Chỉ được đánh giá trên các ngày từ eval_start của model trở đi (mốc dữ liệu huấn luyện + 1 tháng đệm).
Nguồn: platform.claude.com/docs (trang tổng quan của từng model).
  - Haiku 4.5: mốc kiến thức đáng tin cậy 02/2025, mốc dữ liệu huấn luyện 07/2025.
  - Haiku 5.5: cả hai mốc đều là 06/2026.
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

PROVIDER = "anthropic"
DEFAULT_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_REF_MODEL = "claude-haiku-5-5"
MAX_TOKENS = 2000


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


# model -> (mốc dữ liệu huấn luyện, eval_start, dev_end). [eval_start, dev_end): chỉnh prompt; từ dev_end: kiểm tra.
MODELS = {
    "claude-haiku-4-5-20251001": (_ts("2025-07-31"), _ts("2025-09-01"), _ts("2026-01-01")),
    "claude-haiku-5-5": (_ts("2026-06-30"), _ts("2026-08-01"), _ts("2026-08-01")),  # chỉ để đối chiếu, không dev
}


def model() -> str:
    load_env()
    return os.environ.get("LLM_MODEL", DEFAULT_MODEL)


def ref_model() -> str:
    load_env()
    return os.environ.get("LLM_MODEL_REF", DEFAULT_REF_MODEL)


def api_key() -> str:
    load_env()
    k = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not k:
        raise SystemExit("Thiếu ANTHROPIC_API_KEY trong .env ở gốc BTC_PIPELINE.")
    return k


def split_of(day, model_id: str | None = None) -> str:
    """'leak' nếu ngày nằm trong vùng model có thể đã biết; 'dev' hoặc 'test' nếu sau đó."""
    _, start, dev_end = MODELS[model_id or model()]
    d = pd.Timestamp(day)
    d = d.tz_localize("UTC") if d.tzinfo is None else d
    if d < start:
        return "leak"
    return "dev" if d < dev_end else "test"

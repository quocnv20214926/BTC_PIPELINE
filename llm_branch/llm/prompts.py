"""Prompt và cách đọc câu trả lời cho từng nhánh thử nghiệm.

Nhánh (arm):
  E0  chỉ thống kê giá, không tin
  E1  bản tin chính thức (Fed + FRED)                  <- nhánh chính
  E2  E1 + 40 tin CoinDesk mới nhất
  (E3 = E1 + tin Telegram: nguồn đã gỡ ngày 2026-11-29, chỉ còn kết quả cũ trong historical_data/llm/runs)
  E4  E1 + thống kê giá
  E5  E1, xáo thứ tự tin, gọi 3 lần (độ ổn định)
  E6  E1, ngày tháng thay bằng ngày tương đối (kiểm tra model có dựa vào ngày để "nhớ")
  E7  = E1 chạy trên giai đoạn 'leak' (trước mốc huấn luyện) -> chạy run_llm.py --arm E1 --split leak
B0 (không dùng LLM) nằm trong evaluate.py.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field

import pandas as pd

import data

ARMS = {
    "E0": dict(official=False, price=True),
    "E1": dict(official=True),
    "E2": dict(official=True, extra="coindesk"),
    "E4": dict(official=True, price=True),
    "E5": dict(official=True, shuffle=True, repeats=3),
    "E6": dict(official=True, mask=True),
}
N_EXTRA, PER_CAT_EXTRA = 40, 8
PROMPT_VERSION = "v1"

SYSTEM = (
    "You are a careful macro and crypto market analyst. You assess the likely Bitcoin market regime for the next "
    "7 days using ONLY the information provided in the message. Do not use any knowledge of prices or events after "
    "the decision time. If the information does not point clearly in one direction, say \"unclear\"."
)

TASK = """Decision time: {when}.

Task: classify the BTC/USD price move from the decision time to 7 days later into one of three regimes:
- "up": BTC rises by more than about half of one typical weekly standard deviation
- "down": BTC falls by more than about half of one typical weekly standard deviation
- "unclear": anything in between (no clear directional move)
Historically each regime happens in roughly one third of weeks.

{sections}

Respond with a JSON object only, no other text:
{{"regime": "up" | "down" | "unclear", "confidence": <probability from 0 to 1 that your regime is correct>, "drivers": [<up to 3 short reasons>]}}"""

SECTION_TITLES = {"Fed": "Federal Reserve documents (past 7 days)",
                  "Số liệu kinh tế Mỹ": "US economic data releases (past 7 days)",
                  "coindesk": "Crypto news headlines from CoinDesk (past 7 days)",
                  "price": "BTC price statistics (up to the decision time)"}


@dataclass
class Context:
    """Nguồn dữ liệu (nạp lười). Test có thể truyền dữ liệu giả."""
    closes: pd.Series | None = None
    official: object = None                  # hàm D -> [(tên mục, [tin])] | None
    coindesk: pd.DataFrame | None = None
    _cache: dict = field(default_factory=dict)

    def get_closes(self):
        if self.closes is None:
            self.closes = data.daily_close(data.load_5m_close())
        return self.closes

    def get_official(self, D):
        return (self.official or data.official_sections)(D)

    def get_extra(self, kind):
        if kind != "coindesk":
            raise KeyError(f"nguồn tin không hỗ trợ: {kind}")
        if self.coindesk is None:
            self.coindesk = data.coindesk_items()
        return self.coindesk


def available(arm: str, D: pd.Timestamp, ctx: Context) -> bool:
    a = ARMS[arm]
    if a.get("official") and ctx.get_official(D) is None:
        return False
    if a.get("price") and not (ctx.get_closes().index <= D).sum() > data.SIGMA_DAYS:
        return False
    if a.get("extra"):
        N = ctx.get_extra(a["extra"])
        if not len(N) or D > N.t.max() + pd.Timedelta(days=1) or D - data.WINDOW < N.t.min():
            return False
    return True


def build_prompt(arm: str, D: pd.Timestamp, ctx: Context, repeat: int = 0) -> tuple[str, str]:
    a = ARMS[arm]
    blocks = []
    if a.get("official"):
        secs = ctx.get_official(D) or []
        for name, items in secs:
            items = list(items)
            if a.get("shuffle"):
                random.Random(f"{D:%Y-%m-%d}/{name}/{repeat}").shuffle(items)
            blocks.append((SECTION_TITLES.get(name, name), "\n".join(items) if items else "(none)"))
        if a.get("shuffle"):
            random.Random(f"{D:%Y-%m-%d}/sections/{repeat}").shuffle(blocks)
    if a.get("extra"):
        sel = data.select_news(ctx.get_extra(a["extra"]), D, n=N_EXTRA, per_cat=PER_CAT_EXTRA)
        blocks.append((SECTION_TITLES[a["extra"]], "\n".join(sel.text) if len(sel) else "(none)"))
    if a.get("price"):
        blocks.append((SECTION_TITLES["price"], data.price_block(ctx.get_closes(), D)))
    sections = "\n\n".join(f"## {t}\n\n{b}" for t, b in blocks)
    when = "day D, 00:00 UTC (all dates below are relative to D)" if a.get("mask") else f"{D:%Y-%m-%d} 00:00 UTC"
    user = TASK.format(when=when, sections=sections)
    if a.get("mask"):
        user = data.mask_dates(user, D)
    return SYSTEM, user


def prompt_sha(system: str, user: str) -> str:
    return hashlib.sha256((PROMPT_VERSION + system + "\n" + user).encode("utf-8")).hexdigest()[:16]


def parse_response(txt: str) -> dict:
    """{'regime', 'confidence', 'drivers', 'parse_ok'}; câu trả lời hỏng -> regime=None, parse_ok=False."""
    m = re.search(r"\{.*\}", txt or "", flags=re.S)
    try:
        o = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        o = None
    if not isinstance(o, dict) or str(o.get("regime", "")).strip().lower() not in data.LABELS:
        return {"regime": None, "confidence": None, "drivers": [], "parse_ok": False}
    try:
        conf = min(max(float(o.get("confidence")), 0.0), 1.0)
    except (TypeError, ValueError):
        conf = None
    drv = o.get("drivers") or []
    return {"regime": str(o["regime"]).strip().lower(), "confidence": conf,
            "drivers": [str(x) for x in drv][:3] if isinstance(drv, list) else [str(drv)], "parse_ok": True}

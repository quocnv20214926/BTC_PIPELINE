"""Phần dùng chung cho các script lấy tin uy tín (thử nghiệm nhánh LLM).

Mọi bản ghi đều có `avail_utc`: thời điểm SỚM NHẤT tin chắc chắn đã công khai. Nhánh LLM chỉ được dùng tin có
avail_utc <= lúc ra nhận định, nên khi không biết giờ chính xác thì lấy giờ muộn (xem từng nguồn).
Dữ liệu ghi vào historical_data/news_sources/<nguồn>/ (thư mục historical_data đã nằm trong .gitignore).
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "historical_data" / "news_sources"
UA = {"User-Agent": "BTC_PIPELINE research (thesis); contact: local"}


def load_env(path: Path = ROOT / ".env") -> None:
    """Đọc .env đơn giản (KEY=VALUE), không ghi đè biến môi trường đã có."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get(url: str, params: dict | None = None, headers: dict | None = None, tries: int = 4, pause: float = 0.0):
    """GET có thử lại (429 / 5xx / lỗi mạng). Trả về requests.Response; lỗi 4xx khác thì raise."""
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers={**UA, **(headers or {})}, timeout=30)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code}")
            r.raise_for_status()
            if pause:
                time.sleep(pause)
            return r
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            if k == tries - 1 or (isinstance(e, requests.HTTPError) and str(e)[:1] == "4" and "429" not in str(e)):
                raise
            time.sleep(2 * (k + 1))
    raise RuntimeError("unreachable")


def html_to_text(s: str) -> str:
    s = re.sub(r"(?is)<(script|style).*?</\1>", " ", s or "")
    s = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</h\d>", "\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n\n", s).strip()


def et_to_utc(date_str: str, hhmm: str) -> pd.Timestamp:
    """Ngày + giờ theo giờ New York (có DST) -> UTC."""
    return pd.Timestamp(f"{date_str} {hhmm}").tz_localize("America/New_York").tz_convert("UTC")


def write_jsonl(rows: list[dict], path: Path, mode: str = "w") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_json(path, lines=True)

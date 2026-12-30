"""Shared by the news collectors.

Every record has `avail_utc`: the EARLIEST time at which the item was certainly public. The LLM may only read items with
avail_utc <= the decision time, so an unknown time is replaced by a late one (see each source).
Data go to historical_data/news_sources/<source>/ (historical_data is in .gitignore).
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
    """Read a simple .env (KEY=VALUE); variables that are already set are kept."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get(url: str, params: dict | None = None, headers: dict | None = None, tries: int = 4, pause: float = 0.0):
    """GET with retries (429 / 5xx / network errors). Returns requests.Response; other 4xx errors are raised."""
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
    """Date and time in New York (with DST) -> UTC."""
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

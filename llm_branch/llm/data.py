"""Dữ liệu cho thử nghiệm LLM dự đoán chế độ thị trường 7 ngày.

Mọi khối đầu vào cho ngày D chỉ dùng thông tin có trước D 00:00 UTC.
- daily_close(s5): giá đóng cửa lúc 00:00 UTC (close của nến 5m cuối cùng trước nửa đêm).
- make_labels(c, k): r7 = log(C[D+7]/C[D]), sigma7 = độ lệch chuẩn lợi suất ngày của 30 ngày tới D * sqrt(7),
  nhãn up nếu r7/sigma7 > k, down nếu < -k, còn lại unclear.
- price_block(c, D): thống kê giá dạng % (không có mức giá tuyệt đối, để model khó "nhận ra" ngày).
- official_sections(D): bản tin Fed + FRED từ historical_data/news_digest/h4/official/<D>.md (bỏ phần CoinDesk).
- coindesk_items() + select_news(N, D): tin trong [D-7 ngày, D).
(Nguồn Telegram đã gỡ khỏi dự án ngày 2026-11-29; kết quả nhánh E3 cũ vẫn giữ trong historical_data/llm/runs.)
- mask_dates(text, D): thay ngày tháng bằng ngày tương đối (D-k, T-m) cho thử nghiệm E6.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "historical_data"
PRICES_5M = HIST / "BTCUSDT_5m_all.csv"
DIGEST_DIR = HIST / "news_digest" / "h4" / "official"
CD_ITEMS = HIST / "news_digest" / "items_categorized.csv"
CD_ARTICLES = HIST / "news_sources" / "coindesk" / "articles.jsonl"
WINDOW = pd.Timedelta(days=7)
K_LABEL = 0.5
SIGMA_DAYS = 30
LABELS = ("up", "down", "unclear")


# --------------------------------------------------------------------------- giá và nhãn
def load_5m_close(path: Path = PRICES_5M, start: str = "2023-06-01") -> pd.Series:
    df = pd.read_csv(path)
    tcol = "timestamp" if "timestamp" in df else ("open_time_utc" if "open_time_utc" in df else None)
    t = pd.to_datetime(df[tcol], utc=True) if tcol else pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
    s = pd.Series(df["close"].to_numpy(float), index=t).sort_index()
    s = s[~s.index.duplicated()]
    return s[s.index >= pd.Timestamp(start, tz="UTC")]


def daily_close(s5: pd.Series) -> pd.Series:
    """Index = D 00:00 UTC, giá = close của nến 5m cuối cùng mở trong [D-1, D)."""
    c = s5.resample("1D", closed="left", label="right").last()
    return c.dropna()


def make_labels(c: pd.Series, k: float = K_LABEL) -> pd.DataFrame:
    lc = np.log(c)
    lr = lc.diff()
    sigma7 = lr.rolling(SIGMA_DAYS, min_periods=SIGMA_DAYS).std() * np.sqrt(7)
    future = lc.reindex(c.index + pd.Timedelta(days=7)).to_numpy()
    r7 = pd.Series(future - lc.to_numpy(), index=c.index)
    z = r7 / sigma7
    lab = pd.Series(np.where(z > k, "up", np.where(z < -k, "down", "unclear")), index=c.index, dtype=object)
    lab[z.isna()] = None
    return pd.DataFrame({"close": c, "r7": r7, "sigma7": sigma7, "z": z, "label": lab})


def _pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def price_block(c: pd.Series, D: pd.Timestamp) -> str:
    h = c[c.index <= D]
    if len(h) < SIGMA_DAYS + 1:
        return "(không đủ dữ liệu giá)"
    lr = np.log(h).diff().dropna()
    p = h.iloc[-1]
    r = lambda d: p / h.iloc[-1 - d] - 1 if len(h) > d else np.nan  # noqa: E731
    hi, lo = h.iloc[-31:].max(), h.iloc[-31:].min()
    last14 = ", ".join(_pct(np.expm1(x)) for x in lr.iloc[-14:])
    return "\n".join([
        f"- Return: last 1 day {_pct(r(1))}, last 7 days {_pct(r(7))}, last 30 days {_pct(r(30))}",
        f"- Realized volatility (annualized): 7-day {lr.iloc[-7:].std() * np.sqrt(365) * 100:.1f}%, "
        f"30-day {lr.iloc[-30:].std() * np.sqrt(365) * 100:.1f}%",
        f"- Typical 7-day move (1 standard deviation, from the last 30 days): {lr.iloc[-30:].std() * np.sqrt(7) * 100:.2f}%",
        f"- Distance from 30-day high {_pct(p / hi - 1)}, from 30-day low {_pct(p / lo - 1)}",
        f"- Daily returns, last 14 days (oldest to newest): {last14}",
    ])


# --------------------------------------------------------------------------- bản tin chính thức
def parse_digest(md: str) -> list[tuple[str, list[str]]]:
    """Tách bản tin .md thành [(tên mục, [tin])], bỏ dòng tiêu đề và mục CoinDesk."""
    out = []
    for block in re.split(r"^## ", md, flags=re.M)[1:]:
        name, _, body = block.partition("\n")
        name = name.strip()
        if name.startswith("Tin crypto"):
            continue
        items = [("- [" + x).rstrip() for x in re.split(r"^- \[", body, flags=re.M)[1:]]
        out.append((name, items))
    return out


def official_sections(D: pd.Timestamp, digest_dir: Path = DIGEST_DIR) -> list[tuple[str, list[str]]] | None:
    p = Path(digest_dir) / f"{D:%Y-%m-%d}.md"
    if not p.exists():
        return None
    return parse_digest(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- che ngày (E6)
MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|"
          "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec")


def _rel_day(d: pd.Timestamp, D: pd.Timestamp) -> str:
    k = (D.normalize() - d.normalize()).days
    return f"D-{k}" if k >= 0 else f"D+{-k}"


def mask_dates(text: str, D: pd.Timestamp) -> str:
    D = pd.Timestamp(D)
    D = D.tz_localize("UTC") if D.tzinfo is None else D

    def iso(m):
        return _rel_day(pd.Timestamp(m.group(0), tz="UTC"), D)

    def period(m):
        k = (D.year - int(m.group(1))) * 12 + (D.month - int(m.group(2)))
        return f"[tháng T-{k}]" if k >= 0 else f"[tháng T+{-k}]"

    s = re.sub(r"\b20\d\d-\d\d-\d\d\b", iso, text)
    s = re.sub(r"\b(20\d\d)-(\d\d)\b", period, s)
    s = re.sub(rf"\b(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+20\d\d\b", "[ngày]", s)
    s = re.sub(rf"\b\d{{1,2}}\s+(?:{MONTHS})\.?,?\s+20\d\d\b", "[ngày]", s)
    s = re.sub(rf"\b(?:{MONTHS})\b\.?", "[tháng]", s)
    s = re.sub(r"\b20[12]\d\b", "[năm]", s)
    return s


# --------------------------------------------------------------------------- CoinDesk
def select_news(N: pd.DataFrame, D: pd.Timestamp, n: int = 40, per_cat: int = 8) -> pd.DataFrame:
    """N: cột t (UTC), cat, prio, text. Lấy tin trong [D-7 ngày, D), ưu tiên prio rồi độ mới, tối đa per_cat / nhóm."""
    W = N[(N.t >= D - WINDOW) & (N.t < D)].sort_values(["prio", "t"], ascending=[False, False])
    keep, cnt = [], {}
    for i, c in zip(W.index, W.cat):
        if cnt.get(c, 0) >= per_cat:
            continue
        keep.append(i)
        cnt[c] = cnt.get(c, 0) + 1
        if len(keep) >= n:
            break
    return W.loc[keep].sort_values("t")


@lru_cache(maxsize=1)
def coindesk_items() -> pd.DataFrame:
    I = pd.read_csv(CD_ITEMS)
    I = I[I.source == "coindesk"].copy()
    summ = {}
    with open(CD_ARTICLES, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                summ[o.get("url")] = o.get("summary") or ""
    t = pd.to_datetime(I.avail_utc, utc=True, format="ISO8601")
    text = [f"- [{a:%Y-%m-%d %H:%M} UTC] ({c}) {h}\n  {str(summ.get(u, ''))[:300]}".rstrip()
            for a, c, h, u in zip(t, I.category, I.title, I.url)]
    return pd.DataFrame({"t": t.reset_index(drop=True), "cat": I.category.to_numpy(), "prio": 0, "text": text})

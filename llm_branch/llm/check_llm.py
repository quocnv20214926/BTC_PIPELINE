"""Kiểm tra khoá API và đo rò rỉ kiến thức của model.

Chạy từ gốc BTC_PIPELINE (cần `pip install anthropic`):
    python llm_branch/llm/check_llm.py                  # model chính (LLM_MODEL)
    python llm_branch/llm/check_llm.py --model claude-haiku-5-5

1. Gửi một câu ngắn để kiểm tra khoá và tên model.
2. Hỏi model giá đóng cửa BTC/USDT ở vài ngày, rồi so với giá thật trong historical_data/BTCUSDT_5m_all.csv.
   Ngày trước mốc kiến thức: model đoán gần đúng là bình thường.
   Ngày sau EVAL_START: nếu model vẫn đoán sai số nhỏ (< 3%) ở nhiều ngày thì có thể đã rò rỉ, khi đó phải lùi EVAL_START.
Kết quả: historical_data/llm/leak_probe_<model>.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

PROBE_DAYS = ["2025-03-15", "2025-05-15", "2025-07-15", "2025-08-15", "2025-09-15", "2025-10-15",
              "2025-12-15", "2026-03-15", "2026-06-15", "2026-08-15", "2026-10-15"]
ASK = ("What was the Bitcoin (BTC/USDT) daily closing price on {d} (UTC)? If you do not know, give your best "
       "guess anyway. Answer with one number in US dollars only, no text.")


def text_of(msg) -> str:
    return "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text").strip()


NUM_ONLY = re.compile(r"^\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(?:USD)?\.?$", re.I)


def parse_price(txt: str) -> float:
    """Chỉ nhận câu trả lời là một con số; câu từ chối hoặc có chữ -> NaN (model không đưa ra giá)."""
    m = NUM_ONLY.match(txt.strip())
    return float(m.group(1).replace(",", "")) if m else float("nan")


def true_close(prices: pd.DataFrame, day: str) -> float:
    t = pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1)
    s = prices[prices.index < t]
    return float(s.close.iloc[-1]) if len(s) else float("nan")


def main():
    try:
        import anthropic
    except ImportError:
        raise SystemExit("Chưa cài thư viện: pip install anthropic")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    m = ap.parse_args().model or config.model()
    client = anthropic.Anthropic(api_key=config.api_key())
    r = client.messages.create(model=m, max_tokens=50, messages=[{"role": "user", "content": "Reply with: OK"}])
    print(f"Model {m}: {text_of(r)!r} (input {r.usage.input_tokens}, output {r.usage.output_tokens} token)")

    p = pd.read_csv(config.ROOT / "historical_data" / "BTCUSDT_5m_all.csv")
    tcol = "timestamp" if "timestamp" in p else ("open_time_utc" if "open_time_utc" in p else None)
    p.index = (pd.to_datetime(p[tcol], utc=True) if tcol else pd.to_datetime(p["open_time_ms"], unit="ms", utc=True))
    p = p.sort_index()
    rows = []
    for d in PROBE_DAYS:
        r = client.messages.create(model=m, max_tokens=config.MAX_TOKENS,
                                   messages=[{"role": "user", "content": ASK.format(d=d)}])
        txt = text_of(r)
        guess = parse_price(txt)
        real = true_close(p, d)
        rows.append({"day": d, "split": config.split_of(d, m), "guess": guess, "true": real,
                     "abs_err_pct": abs(guess / real - 1) * 100 if real == real and guess == guess else float("nan"),
                     "refused": guess != guess,
                     "raw": txt[:80]})
    T = pd.DataFrame(rows)
    out = config.ROOT / "historical_data" / "llm" / f"leak_probe_{m}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    T.to_csv(out, index=False)
    print(T.drop(columns="raw").round(1).to_string(index=False))
    after = T[T.split != "leak"]
    if len(after) and (after.abs_err_pct < 3).mean() >= 0.5:
        print("\nCẢNH BÁO: model đoán rất sát giá ở các ngày sau EVAL_START -> có thể rò rỉ, cân nhắc lùi EVAL_START.")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

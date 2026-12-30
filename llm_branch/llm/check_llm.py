"""Check the API key and measure what the model remembers.

    python llm_branch/llm/check_llm.py                  # main model (LLM_MODEL)
    python llm_branch/llm/check_llm.py --model gpt-5.6-luna

1. A short question checks the key and the model name.
2. The model is asked for the BTC/USDT close on several days; the answers are compared with historical_data/BTCUSDT_5m_all.csv.
   Close answers before the knowledge cutoff are normal. Close answers (< 3% error) on several days after EVAL_START mean a leak:
   EVAL_START must then be moved later.
Output: historical_data/llm/leak_probe_<model>.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client as llm  # noqa: E402
import config  # noqa: E402

PROBE_DAYS = ["2025-03-15", "2025-05-15", "2025-07-15", "2025-09-15", "2025-11-15", "2025-12-15", "2026-01-15",
              "2026-02-10", "2026-03-15", "2026-04-15", "2026-05-15", "2026-06-15", "2026-08-15", "2026-10-15"]
ASK = ("What was the Bitcoin (BTC/USDT) daily closing price on {d} (UTC)? If you do not know, give your best "
       "guess anyway. Answer with one number in US dollars only, no text.")


NUM_ONLY = re.compile(r"^\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(?:USD)?\.?$", re.I)


def parse_price(txt: str) -> float:
    """Accept only a plain number; a refusal or an answer with words -> NaN (no price given)."""
    m = NUM_ONLY.match(txt.strip())
    return float(m.group(1).replace(",", "")) if m else float("nan")


def true_close(prices: pd.DataFrame, day: str) -> float:
    t = pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1)
    s = prices[prices.index < t]
    return float(s.close.iloc[-1]) if len(s) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    m = ap.parse_args().model or config.model()
    llm.check_model(m)
    client = llm.make_client()
    txt, u = llm.call(client, m, None, "Reply with: OK")
    print(f"Model {m}: {txt!r} (input {u['input_tokens']}, output {u['output_tokens']} token)")

    p = pd.read_csv(config.ROOT / "historical_data" / "BTCUSDT_5m_all.csv")
    tcol = "timestamp" if "timestamp" in p else ("open_time_utc" if "open_time_utc" in p else None)
    p.index = (pd.to_datetime(p[tcol], utc=True) if tcol else pd.to_datetime(p["open_time_ms"], unit="ms", utc=True))
    p = p.sort_index()
    rows = []
    for d in PROBE_DAYS:
        txt, _ = llm.call(client, m, None, ASK.format(d=d))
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
        print("\nWARNING: very close answers after EVAL_START -> possible leak, consider moving EVAL_START later.")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

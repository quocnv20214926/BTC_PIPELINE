"""Find which live input explains the p_up gap between production and the offline recompute.

Production reads positioning from Binance REST; parity_check.py read it from data.binance.vision. Each variant below swaps ONE
input to its REST version and recomputes the same 240 hours. The variant that brings p_up back to production is the cause.
Read-only for the project; writes only inputs_summary.txt. Run after parity_check.py, from the repo root.
"""
import time
from datetime import date

import numpy as np
import pandas as pd

import parity_check as p

pdm = p.pdm
REST_FROM = p.ms("2026-12-03")          # REST keeps about 30 days; features of 12-18 need at most 9 days back
ENDPOINTS = {                           # metric column -> (endpoint, REST field)
    "oi": ("openInterestHist", "sumOpenInterest"),
    "oi_usd": ("openInterestHist", "sumOpenInterestValue"),
    "top_acct_ls": ("topLongShortAccountRatio", "longShortRatio"),
    "top_pos_ls": ("topLongShortPositionRatio", "longShortRatio"),
    "acct_ls": ("globalLongShortAccountRatio", "longShortRatio"),
}


def rest_windows(path, start, end, limit, **params):
    rows, cur = [], start
    while cur < end:
        stop = min(cur + (limit - 1) * p.M5, end)
        rows += p.rest(path, startTime=cur, endTime=stop, limit=limit, **params)
        cur = stop + p.M5
        time.sleep(0.2)
    return rows


def fetch_rest(end):
    raw = {}
    for name in sorted({e for e, _ in ENDPOINTS.values()}):
        raw[name] = rest_windows(f"/futures/data/{name}", REST_FROM, end, 500, symbol="BTCUSDT", period="5m")
        print(f"  {name}: {len(raw[name])} rows", flush=True)
    prem = rest_windows("/fapi/v1/premiumIndexKlines", REST_FROM, end - p.M5, 1000, symbol="BTCUSDT", interval="5m")
    print(f"  premiumIndexKlines: {len(prem)} rows", flush=True)
    metrics = pdm.rest_metrics(raw["openInterestHist"], raw["topLongShortAccountRatio"],
                               raw["topLongShortPositionRatio"], raw["globalLongShortAccountRatio"])
    return metrics, pdm.rest_premium(prem)


def by_candle(metrics):
    m = metrics.copy()
    m["k"] = pdm.metric_owner_open_ms(m.create_ms.to_numpy(np.int64))
    return m.drop_duplicates("k", keep="last").set_index("k")


def swap_metrics(vision, rest, columns):
    """Vision table with `columns` taken from REST wherever both have the 5m candle; REST-only candles are added."""
    v, r = by_candle(vision), by_candle(rest)
    both = v.index.intersection(r.index)
    v = v.astype({c: float for c in pdm.METRIC_COLUMNS})
    for c in columns:
        v.loc[both, c] = r.loc[both, c].astype(float)
    extra = r.loc[r.index.difference(v.index)]
    return pd.concat([v, extra]).sort_index().reset_index(drop=True)


def swap_premium(vision, rest):
    return pd.concat([vision, rest]).drop_duplicates("open_ms", keep="last").sort_values("open_ms")


def raw_differences(vm, rm, vp, rp):
    lines = ["RAW 5m VALUES, REST vs vision, from 2026-12-18 (share of candles differing by more than 0.1%)"]
    v, r = by_candle(vm), by_candle(rm)
    both = v.index.intersection(r.index)
    both = both[both >= p.ms("2026-12-18")]
    for c in pdm.METRIC_COLUMNS:
        a, b = v.loc[both, c].astype(float), r.loc[both, c].astype(float)
        rel = (a - b).abs() / b.abs()
        lines.append(f"  {c:12s} {np.mean(rel > 0.001):6.1%}  (max {rel.max():.2%}, {len(both)} candles)")
    a, b = vp.set_index("open_ms").close.astype(float), rp.set_index("open_ms").close.astype(float)
    k = a.index.intersection(b.index)
    k = k[k >= p.ms("2026-12-18")]
    d = (a.loc[k] - b.loc[k]).abs() * 1e4
    lines.append(f"  premium      {np.mean(d > 0.1):6.1%}  (differs by > 0.1 bp; max {d.max():.2f} bp, {len(k)} candles)")
    return lines


def main():
    bundle = p.st.load_bundle(p.ROOT / "artifacts/1h_strategy_v2/models_final.zip")
    live = p.production_values()
    hours = sorted(live)
    end = hours[-1] + p.H1
    lp = np.array([live[h]["p_up"] for h in hours])

    print("downloading klines and funding ...", flush=True)
    c5 = p.fetch_klines(hours[0] - (p.HISTORY_DAYS + 1) * p.DAY, end)
    funding = p.fetch_funding(end)
    print("downloading vision positioning ...", flush=True)
    first, last = date(2026, 11, 24), date(2026, 12, 27)
    vm = pdm.vision_metrics(p.fetch_vision("metrics", first, last))
    vp = pdm.vision_premium(p.fetch_vision("premium", first, last))
    print("downloading REST positioning ...", flush=True)
    rm, rp = fetch_rest(end)

    cols = list(pdm.METRIC_COLUMNS)
    variants = [("vision only (baseline)", vm, vp),
                ("REST open interest", swap_metrics(vm, rm, ["oi", "oi_usd"]), vp),
                ("REST top-trader account ratio", swap_metrics(vm, rm, ["top_acct_ls"]), vp),
                ("REST top-trader position ratio", swap_metrics(vm, rm, ["top_pos_ls"]), vp),
                ("REST all-account ratio", swap_metrics(vm, rm, ["acct_ls"]), vp),
                ("REST premium", vm, swap_premium(vp, rp)),
                ("REST everything (as production)", swap_metrics(vm, rm, cols), swap_premium(vp, rp))]

    lines = raw_differences(vm, rm, vp, rp)
    lines += ["", f"p_up: each variant vs PRODUCTION ({len(hours)} hours)",
              f"  {'variant':34s} mean     max      >0.005  signals"]
    empty = pd.DataFrame(columns=["t_ns", "p_touch", "p_up"])
    for name, metrics, premium in variants:
        print(f"recomputing: {name}", flush=True)
        off = p.recompute(bundle, hours, c5, funding, metrics, premium, empty)
        d = np.abs(off.p_up.to_numpy() - lp)
        lines.append(f"  {name:34s} {d.mean():.4f}   {d.max():.4f}   {(d > 0.005).sum():3d}     {int(off.signal.sum())}")
    text = "\n".join(lines) + "\n"
    (p.HERE / "inputs_summary.txt").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()

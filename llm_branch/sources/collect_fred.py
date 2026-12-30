"""Important US economic data from FRED / ALFRED (St. Louis Fed): the FIRST published value with its PUBLICATION DATE.

Uses the observations API with output_type=4 ("Initial Release Only"): only the first published value of each period, with
realtime_start = its publication date. The LLM therefore sees the number the market saw that day, not a later revision.

Needs a free FRED API key (https://fred.stlouisfed.org/docs/api/api_key.html) in .env:  FRED_API_KEY=...
Release times (New York time) follow the usual schedule of each agency and are listed in SERIES. The time is the standard assumption
for that series; the date comes from ALFRED and is always right.

FRED has NO consensus forecast, so there is no "surprise". The script computes the change from the previous period, with the previous value
taken from the SAME release (the vintage valid on the publication date, output_type=1): the number the agency published that day, also when
the previous period was revised at the same time (e.g. the yearly NFP revision).

    python llm_branch/sources/collect_fred.py --start 2023-06-01
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from common import OUT, et_to_utc, get, load_env

API = "https://api.stlouisfed.org/fred/series/observations"
# series_id: (name, release time ET, change: pct = % from the previous period, diff = difference, qoq_ann = annualised % per quarter,
# level = level only)
SERIES = {
    "CPIAUCSL": ("CPI (SA)", "08:30", "pct"),
    "CPILFESL": ("Core CPI (SA)", "08:30", "pct"),
    "PCEPI": ("PCE price index", "08:30", "pct"),
    "PCEPILFE": ("Core PCE price index", "08:30", "pct"),
    "PPIFIS": ("PPI final demand", "08:30", "pct"),
    "PAYEMS": ("Nonfarm payrolls (thousands)", "08:30", "diff"),
    "UNRATE": ("Unemployment rate (%)", "08:30", "pp"),
    "ICSA": ("Initial jobless claims", "08:30", "diff"),
    "RSAFS": ("Retail sales", "08:30", "pct"),
    "GDPC1": ("Real GDP", "08:30", "qoq_ann"),
    "UMCSENT": ("UMich consumer sentiment", "10:00", "diff1"),
    "JTSJOL": ("JOLTS job openings (thousands)", "10:00", "diff"),
}


def fetch(series_id: str, key: str, start: str) -> pd.DataFrame:
    r = get(API, params={"series_id": series_id, "api_key": key, "file_type": "json", "output_type": 4,
                         "realtime_start": "1776-07-04", "realtime_end": "9999-12-31",
                         "observation_start": (pd.Timestamp(start) - pd.DateOffset(years=2)).date().isoformat()},
            pause=0.6).json()
    O = pd.DataFrame(r.get("observations", []))
    if O.empty:
        return O
    O["value"] = pd.to_numeric(O["value"], errors="coerce")
    O = O.dropna(subset=["value"]).sort_values("date").reset_index(drop=True)
    return O[["date", "realtime_start", "value"]].rename(columns={"date": "period", "realtime_start": "release_date"})


def fetch_vintages(series_id: str, key: str, start: str) -> pd.DataFrame:
    """All vintages (output_type=1): each row = the value of one period valid in [realtime_start, realtime_end]."""
    s0 = (pd.Timestamp(start) - pd.DateOffset(years=2)).date().isoformat()
    r = get(API, params={"series_id": series_id, "api_key": key, "file_type": "json", "output_type": 1,
                         "realtime_start": s0, "realtime_end": "9999-12-31", "observation_start": s0},
            pause=0.6).json()
    V = pd.DataFrame(r.get("observations", []))
    if V.empty:
        return V
    V["value"] = pd.to_numeric(V["value"], errors="coerce")
    return V.dropna(subset=["value"]).rename(columns={"date": "period"})[
        ["period", "realtime_start", "realtime_end", "value"]]


def changes_same_vintage(first: pd.DataFrame, allv: pd.DataFrame, how: str) -> pd.Series:
    """Change of each release from the previous period, with the previous value taken from the SAME release (the vintage valid on the
    publication date), so a revised previous period (e.g. the yearly NFP revision) gives no error."""
    out = []
    for r in first.itertuples():
        d = r.release_date
        V = allv[(allv.period < r.period) & (allv.realtime_start <= d) & (allv.realtime_end >= d)]
        if how == "level" or V.empty:
            out.append(float("nan"))
            continue
        p = V.sort_values("period").iloc[-1]["value"]
        v = r.value
        out.append({"pct": (v / p - 1) * 100, "diff": v - p, "pp": v - p, "diff1": v - p,
                    "qoq_ann": ((v / p) ** 4 - 1) * 100}[how])
    return pd.Series(out, index=first.index, dtype=float)


def transform(O: pd.DataFrame, how: str) -> pd.Series:
    v, p = O["value"], O["value"].shift(1)
    if how == "pct":
        return (v / p - 1) * 100
    if how in ("diff", "pp", "diff1"):
        return v - p
    if how == "qoq_ann":
        return ((v / p) ** 4 - 1) * 100
    return pd.Series(np.nan, index=O.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-06-01")
    a = ap.parse_args()
    load_env()
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise SystemExit("FRED_API_KEY missing in .env (free at fred.stlouisfed.org).")
    rows = []
    for sid, (name, hhmm, how) in SERIES.items():
        try:
            O = fetch(sid, key, a.start)
        except Exception as e:
            print(f"  error {sid}: {e}")
            continue
        try:
            V = fetch_vintages(sid, key, a.start)
            O["change"] = changes_same_vintage(O, V, how) if len(V) else transform(O, how)
        except Exception as e:
            print(f"  {sid}: no vintages ({e}) -> using the first releases as an approximation")
            O["change"] = transform(O, how)
        O = O[O.release_date >= a.start]
        for r in O.itertuples():
            rows.append({"source": "FRED/ALFRED", "series_id": sid, "name": name, "period": r.period,
                         "release_date": r.release_date, "value": r.value,
                         "change": None if pd.isna(r.change) else round(float(r.change), 4), "change_kind": how,
                         "avail_utc": et_to_utc(r.release_date, hhmm).isoformat()})
        print(f"  {sid:9s} {name:32s} {len(O):4d} releases")
    D = pd.DataFrame(rows).sort_values("avail_utc")
    out = OUT / "fred" / "us_releases.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    D.to_csv(out, index=False)
    print(f"Done: {len(D)} releases -> {out}")


if __name__ == "__main__":
    main()

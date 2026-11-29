"""Lấy số liệu kinh tế Mỹ quan trọng từ FRED / ALFRED (Fed St. Louis): BẢN CÔNG BỐ LẦN ĐẦU, kèm NGÀY công bố.

Dùng API observations với output_type=4 ("Initial Release Only"): mỗi kỳ chỉ lấy giá trị công bố lần đầu, và
realtime_start = ngày công bố đó. Như vậy LLM chỉ thấy đúng con số thị trường thấy hôm đó (không bị số điều chỉnh
về sau làm rò rỉ tương lai).

Cần FRED API key (miễn phí: https://fred.stlouisfed.org/docs/api/api_key.html), đặt trong .env:  FRED_API_KEY=...
Giờ công bố (giờ New York): theo lịch thường lệ của cơ quan phát hành, ghi trong SERIES. Giờ là giả định chuẩn của
từng loại số liệu; ngày lấy từ ALFRED nên luôn đúng.

Lưu ý: FRED KHÔNG có số dự báo (consensus) -> không tính được "bất ngờ so với dự báo". Script tính thay đổi so với
kỳ trước, với giá trị kỳ trước lấy từ CÙNG bản công bố (vintage có hiệu lực ngày công bố, output_type=1) — đúng con
số cơ quan thống kê công bố hôm đó, kể cả khi kỳ trước được điều chỉnh cùng lúc (vd điều chỉnh năm của NFP).

Chạy từ gốc BTC_PIPELINE:  python llm_branch/sources/collect_fred.py --start 2023-06-01
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from common import OUT, et_to_utc, get, load_env

API = "https://api.stlouisfed.org/fred/series/observations"
# series_id: (tên, giờ công bố ET, cách tính thay đổi: pct = % so với kỳ trước, diff = chênh lệch, qoq_ann = % quý
# năm hoá, level = chỉ mức)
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
    """Mọi vintage (output_type=1): mỗi dòng = giá trị của 1 kỳ trong khoảng [realtime_start, realtime_end]."""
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
    """Thay đổi của mỗi lần công bố so với kỳ trước, với giá trị kỳ trước LẤY TỪ CÙNG BẢN CÔNG BỐ (vintage có hiệu
    lực đúng ngày công bố). Tránh sai số khi kỳ trước bị điều chỉnh (vd điều chỉnh năm của NFP)."""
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
        raise SystemExit("Thiếu FRED_API_KEY trong .env (đăng ký miễn phí tại fred.stlouisfed.org).")
    rows = []
    for sid, (name, hhmm, how) in SERIES.items():
        try:
            O = fetch(sid, key, a.start)
        except Exception as e:
            print(f"  lỗi {sid}: {e}")
            continue
        try:
            V = fetch_vintages(sid, key, a.start)
            O["change"] = changes_same_vintage(O, V, how) if len(V) else transform(O, how)
        except Exception as e:
            print(f"  {sid}: không lấy được vintage ({e}) -> dùng xấp xỉ bản công bố lần đầu")
            O["change"] = transform(O, how)
        O = O[O.release_date >= a.start]
        for r in O.itertuples():
            rows.append({"source": "FRED/ALFRED", "series_id": sid, "name": name, "period": r.period,
                         "release_date": r.release_date, "value": r.value,
                         "change": None if pd.isna(r.change) else round(float(r.change), 4), "change_kind": how,
                         "avail_utc": et_to_utc(r.release_date, hhmm).isoformat()})
        print(f"  {sid:9s} {name:32s} {len(O):4d} lần công bố")
    D = pd.DataFrame(rows).sort_values("avail_utc")
    out = OUT / "fred" / "us_releases.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    D.to_csv(out, index=False)
    print(f"Xong: {len(D)} lần công bố -> {out}")


if __name__ == "__main__":
    main()

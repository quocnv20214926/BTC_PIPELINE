"""Đánh giá nhanh các nguồn tin đã tải: đủ dùng cho nhánh LLM (nhận định xu hướng BTC 7 ngày, chạy hằng ngày) không.

In ra cho từng nguồn: số tin theo quý, tin / ngày, tỉ lệ có toàn văn, độ trễ đăng -> sửa, vài tin mẫu.
Ghi bảng tóm tắt: historical_data/news_sources/check_report.txt.
Chạy từ gốc BTC_PIPELINE:  python llm_branch/sources/check_sources.py
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout

import pandas as pd

from common import OUT, read_jsonl

pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 110)


def by_quarter(t: pd.Series) -> pd.Series:
    return pd.to_datetime(t, utc=True, format="ISO8601").dt.tz_localize(None).dt.to_period("Q").value_counts().sort_index()


def section(name: str, D: pd.DataFrame, text_col: str, title_col: str, kind_col: str | None = None) -> dict:
    print(f"\n===== {name}: {len(D):,} bản ghi =====")
    if D.empty:
        print("  (chưa có dữ liệu)")
        return {"nguồn": name, "bản ghi": 0}
    t = pd.to_datetime(D["avail_utc"], utc=True, format="ISO8601")
    days = max((t.max() - t.min()).days, 1)
    has_text = (D[text_col].fillna("").str.len() > 200).mean() if text_col in D else float("nan")
    print(f"  từ {t.min():%Y-%m-%d} đến {t.max():%Y-%m-%d} | {len(D) / days:.1f} / ngày | có toàn văn (>200 ký tự): {has_text:.0%}")
    if kind_col:
        print("  theo loại:", D[kind_col].value_counts().to_dict())
    Q = by_quarter(D["avail_utc"])
    print("  theo quý:", " | ".join(f"{q}: {n}" for q, n in Q.items()))
    if "edited_late" in D:
        print(f"  sửa sau > 10 phút: {D['edited_late'].mean():.1%}")
    S = D.sort_values("avail_utc").tail(5)
    print("  5 bản ghi mới nhất:")
    for r in S.itertuples():
        print(f"    {getattr(r, 'avail_utc')[:16]} | {str(getattr(r, title_col))[:110]}")
    return {"nguồn": name, "bản ghi": len(D), "từ": f"{t.min():%Y-%m-%d}", "đến": f"{t.max():%Y-%m-%d}",
            "/ ngày": round(len(D) / days, 1), "toàn văn": f"{has_text:.0%}",
            "quý ít nhất (từ 2025)": int(Q[Q.index >= pd.Period("2025Q1")].min()) if (Q.index >= pd.Period("2025Q1")).any() else 0}


def main():
    buf = io.StringIO()
    rows = []
    with redirect_stdout(buf):
        fed = read_jsonl(OUT / "fed" / "fed_docs.jsonl")
        rows.append(section("Fed (federalreserve.gov)", fed, "text", "title", "kind"))
        f = OUT / "fred" / "us_releases.csv"
        fred = pd.read_csv(f) if f.exists() else pd.DataFrame()
        if len(fred):
            fred["title"] = fred["name"] + " " + fred["period"].astype(str) + ": " + fred["value"].astype(str)
            fred["text"] = ""
        rows.append(section("Số liệu Mỹ (FRED/ALFRED)", fred, "text", "title", "series_id"))
        for nm in ("crypto", "market"):
            A = read_jsonl(OUT / "alpaca" / f"{nm}.jsonl")
            rows.append(section(f"Benzinga qua Alpaca ({nm})", A, "text", "headline"))
            if nm == "crypto" and len(A):
                kw = A["headline"].str.contains(r"Bitcoin|BTC", case=False, regex=True)
                print(f"  tiêu đề nhắc Bitcoin/BTC: {kw.mean():.0%}")
        C = read_jsonl(OUT / "coindesk" / "articles.jsonl")
        rows.append(section("CoinDesk", C, "summary", "headline", "section"))
        if len(C):
            print(f"  đọc được giờ đăng: {C['published'].notna().mean():.0%}")
        print("\n===== Tóm tắt =====")
        print(pd.DataFrame(rows).to_string(index=False))
    rep = buf.getvalue()
    print(rep)
    (OUT / "check_report.txt").write_text(rep, encoding="utf-8")
    print(f"-> {OUT / 'check_report.txt'}")


if __name__ == "__main__":
    main()

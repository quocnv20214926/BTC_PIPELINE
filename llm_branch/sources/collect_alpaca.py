"""Lấy tin lịch sử của Benzinga (hãng tin tài chính chuyên nghiệp) qua News API của Alpaca.

Cần tài khoản Alpaca miễn phí (https://alpaca.markets, gói Basic / paper trading là đủ). Đặt trong .env:
    ALPACA_API_KEY_ID=...
    ALPACA_API_SECRET_KEY=...
Hai tập tin:
  - crypto : tin gắn mã BTCUSD (và các mã crypto lớn trong --symbols);
  - market : MỌI tin (không lọc mã) -> tin vĩ mô / thị trường chung. Nhiều tin, nên có thể giới hạn bằng --market 0.
Giờ công khai: created_at (giờ đăng của Benzinga). Tin sửa sau (updated_at > created_at + 10 phút) được đánh dấu
edited_late; nội dung lấy về là bản cuối, nên khi làm feature có thể chỉ dùng tiêu đề cho tin edited_late.

Chạy từ gốc BTC_PIPELINE:  python llm_branch/sources/collect_alpaca.py --start 2024-01-01
Chạy lại: tiếp tục từ tin cuối đã lưu.
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from common import OUT, get, html_to_text, load_env, read_jsonl, write_jsonl

API = "https://data.alpaca.markets/v1beta1/news"


def pull(name: str, start: str, end: str, symbols: str | None, headers: dict) -> None:
    out = OUT / "alpaca" / f"{name}.jsonl"
    have = read_jsonl(out)
    if len(have):
        start = pd.to_datetime(have["created_at"], utc=True).max().isoformat()
        seen = set(have["id"])
        print(f"{name}: đã có {len(have):,} tin, tiếp tục từ {start}")
    else:
        seen = set()
    params = {"start": start, "end": end, "limit": 50, "sort": "asc", "include_content": "true"}
    if symbols:
        params["symbols"] = symbols
    token, n, pages = None, 0, 0
    while True:
        p = dict(params, **({"page_token": token} if token else {}))
        js = get(API, params=p, headers=headers, pause=0.35).json()            # gói free: 200 lượt / phút
        rows = []
        for a in js.get("news", []):
            if a["id"] in seen:
                continue
            seen.add(a["id"])
            created, updated = pd.Timestamp(a["created_at"]), pd.Timestamp(a.get("updated_at") or a["created_at"])
            rows.append({"source": f"benzinga/{a.get('source', '')}", "id": a["id"], "created_at": a["created_at"],
                         "updated_at": a.get("updated_at"), "headline": a.get("headline", ""),
                         "summary": a.get("summary", ""), "text": html_to_text(a.get("content", "")),
                         "symbols": a.get("symbols", []), "author": a.get("author", ""), "url": a.get("url", ""),
                         "edited_late": bool(updated - created > pd.Timedelta(minutes=10)),
                         "avail_utc": created.tz_convert("UTC").isoformat()})
        write_jsonl(rows, out, mode="a")
        n += len(rows)
        pages += 1
        token = js.get("next_page_token")
        if pages % 40 == 0:
            last = rows[-1]["created_at"] if rows else "?"
            print(f"  {name}: {n:,} tin mới, tới {last}")
        if not token:
            break
    print(f"{name}: +{n:,} tin -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--symbols", default="BTCUSD,ETHUSD")
    ap.add_argument("--market", type=int, default=1, help="1 = lấy cả tin thị trường chung (không lọc mã)")
    a = ap.parse_args()
    load_env()
    kid, sec = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
    if not kid or not sec:
        raise SystemExit("Thiếu ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY trong .env (tài khoản Alpaca miễn phí).")
    h = {"Apca-Api-Key-Id": kid, "Apca-Api-Secret-Key": sec}
    end = a.end or pd.Timestamp.now(tz="UTC").isoformat()
    start = pd.Timestamp(a.start, tz="UTC").isoformat()
    pull("crypto", start, end, a.symbols, h)
    if a.market:
        pull("market", start, end, None, h)


if __name__ == "__main__":
    main()

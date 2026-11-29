"""Lấy tin crypto từ CoinDesk (hãng tin crypto lớn, thành lập 2013) qua trang lưu trữ công khai, không cần key.

Bước 1 - danh sách: https://www.coindesk.com/sitemap/archive/{năm}/{trang} -> URL + tiêu đề + ngày của mọi bài.
Bước 2 - chi tiết: mở từng bài lấy GIỜ ĐĂNG chính xác (meta article:published_time / JSON-LD datePublished) và
         phần mô tả ngắn (meta description). KHÔNG lưu toàn văn bài báo.
Giờ công khai (avail_utc): giờ đăng của bài; bài không đọc được giờ -> 23:59 giờ New York ngày ghi trên danh sách.
--filter: chỉ lấy chi tiết các bài có tiêu đề khớp regex (mặc định: bài về BTC, thị trường chung, vĩ mô, quy định)
để giảm số trang phải mở; --filter "" = mọi bài.

Chạy từ gốc BTC_PIPELINE:  python llm_branch/sources/collect_coindesk.py --start 2024-01-01
Chạy lại: bỏ qua bài đã có. Bước 2 mở 4 bài song song (--workers): khoảng 11 nghìn bài mất 1-2 giờ.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from common import OUT, et_to_utc, get, html_to_text, read_jsonl, write_jsonl

BASE = "https://www.coindesk.com"
BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/124.0 Safari/537.36", "Accept-Language": "en-US,en;q=0.9"}
# link bài ở bất kỳ đâu trong trang (thẻ <a> hoặc dữ liệu JSON của trang), dạng /<mục>/YYYY/MM/DD/<slug>
PATH_RE = re.compile(r'(?:https:(?:\\?/){2}www\.coindesk\.com)?((?:\\?/)[a-z0-9-]+(?:(?:\\?/)[a-z0-9-]+)?(?:\\?/)'
                     r'(\d{4})(?:\\?/)(\d{2})(?:\\?/)(\d{2})(?:\\?/)[a-z0-9-]+)', re.I)
A_RE = re.compile(r'<a[^>]+href="(?:https://www\.coindesk\.com)?(/[^"?#]+)"[^>]*>(.*?)</a>', re.S | re.I)
DEFAULT_FILTER = (r"bitcoin|\bBTC\b|crypto (market|stocks|prices)|ETF|Fed\b|Powell|rate (cut|hike)|inflation|CPI|"
                  r"tariff|Trump|SEC\b|regulat|liquidat|Daybook|First Mover|markets? (today|wrap)|stablecoin|Tether|"
                  r"MicroStrategy|Strategy|BlackRock|Coinbase|Binance|halving|miners?")


def list_year(year: int, max_pages: int = 60) -> pd.DataFrame:
    rows, seen = [], set()
    for p in range(1, max_pages + 1):
        try:
            raw = get(f"{BASE}/sitemap/archive/{year}/{p}", headers=BROWSER, pause=0.5).content.decode("utf-8", "replace")
        except Exception as e:
            print(f"  {year} trang {p}: {e} -> dừng năm này")
            break
        titles = {h: html_to_text(t) for h, t in A_RE.findall(raw)}
        new = 0
        for path, y, m, d in PATH_RE.findall(raw):
            path = path.replace("\\/", "/")
            url = BASE + path
            if url in seen:
                continue
            seen.add(url)
            new += 1
            slug_title = path.rstrip("/").split("/")[-1].replace("-", " ")
            rows.append({"url": url, "title": titles.get(path) or slug_title, "list_date": f"{y}-{m}-{d}"})
        print(f"  {year} trang {p}: +{new} bài")
        if new == 0:
            if p == 1:
                print("  KHÔNG tìm thấy link bài nào: cấu trúc trang có thể đã đổi. 600 ký tự đầu phần thân trang:")
                print("  " + html_to_text(raw)[:600].replace("\n", " "))
            break
    return pd.DataFrame(rows)


def details(raw: str) -> dict:
    pt = (re.search(r'property="article:published_time"\s+content="([^"]+)"', raw)
          or re.search(r'content="([^"]+)"\s+property="article:published_time"', raw)
          or re.search(r'"datePublished"\s*:\s*"([^"]+)"', raw))
    up = re.search(r'"dateModified"\s*:\s*"([^"]+)"', raw)
    desc = (re.search(r'<meta\s+name="description"\s+content="([^"]*)"', raw)
            or re.search(r'<meta\s+property="og:description"\s+content="([^"]*)"', raw))
    ttl = re.search(r'<meta\s+property="og:title"\s+content="([^"]*)"', raw)
    return {"title": html_to_text(ttl.group(1)) if ttl else None,
            "published": pt.group(1) if pt else None, "modified": up.group(1) if up else None,
            "summary": html_to_text(desc.group(1)) if desc else ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--filter", default=DEFAULT_FILTER)
    ap.add_argument("--workers", type=int, default=4, help="số bài mở song song")
    a = ap.parse_args()
    end = pd.Timestamp(a.end) if a.end else pd.Timestamp.now()
    d = OUT / "coindesk"
    idx_f, out = d / "index.csv", d / "articles.jsonl"
    d.mkdir(parents=True, exist_ok=True)
    print("Bước 1: danh sách bài...")
    I = pd.concat([list_year(y) for y in range(pd.Timestamp(a.start).year, end.year + 1)], ignore_index=True)
    if I.empty:
        raise SystemExit("Không lấy được danh sách bài.")
    I = I[(I.list_date >= a.start) & (I.list_date <= end.date().isoformat())].drop_duplicates("url")
    I.to_csv(idx_f, index=False)
    warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
    sel = (I[I.title.str.contains(a.filter, case=False, regex=True) | I.url.str.contains(a.filter, case=False, regex=True)]
           if a.filter else I)
    have = read_jsonl(out)
    done = set(have["url"]) if len(have) else set()
    todo = sel[~sel.url.isin(done)].sort_values("list_date")
    print(f"{len(I):,} bài trong khoảng, {len(sel):,} khớp bộ lọc, đã có {len(sel) - len(todo):,}, cần mở {len(todo):,}")
    print(f"Bước 2: giờ đăng + mô tả ({a.workers} luồng song song)...")

    def fetch_one(r):
        raw = get(r.url, headers=BROWSER, pause=0.4).content.decode("utf-8", "replace")
        info = details(raw)
        pub = pd.Timestamp(info["published"]) if info["published"] else None
        if pub is not None and pub.tzinfo is None:
            pub = pub.tz_localize("UTC")
        avail = pub.tz_convert("UTC") if pub is not None else et_to_utc(r.list_date, "23:59")
        mod = pd.Timestamp(info["modified"]) if info["modified"] else None
        if mod is not None and mod.tzinfo is None:
            mod = mod.tz_localize("UTC")
        edited = bool(mod is not None and pub is not None and mod.tz_convert("UTC") - avail > pd.Timedelta(minutes=10))
        return {"source": "coindesk.com", "url": r.url, "headline": info["title"] or r.title, "summary": info["summary"],
                "section": r.url.split("/")[3], "list_date": r.list_date, "published": info["published"],
                "edited_late": edited, "avail_utc": avail.isoformat()}

    done_n, buf = 0, []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(fetch_one, r): r for r in todo.itertuples()}
        for f in as_completed(futs):
            try:
                buf.append(f.result())
            except Exception as e:
                print(f"  lỗi {futs[f].url}: {e}")
            done_n += 1
            if len(buf) >= 50:                                  # ghi theo lô (chỉ luồng chính ghi file)
                write_jsonl(buf, out, mode="a")
                buf = []
            if done_n % 500 == 0:
                print(f"  {done_n:,}/{len(todo):,}")
    write_jsonl(buf, out, mode="a")
    D = read_jsonl(out)
    print(f"Xong: {len(D):,} bài -> {out} | đọc được giờ đăng: {D['published'].notna().mean():.0%}")


if __name__ == "__main__":
    main()

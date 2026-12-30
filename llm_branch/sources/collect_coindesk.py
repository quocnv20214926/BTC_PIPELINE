"""Crypto news from CoinDesk (founded 2013) through its public archive pages; no key needed.

Step 1, list: https://www.coindesk.com/sitemap/archive/{year}/{page} -> URL, title and date of every article.
Step 2, detail: opens each article for its exact PUBLICATION TIME (meta article:published_time / JSON-LD datePublished) and the short
description (meta description). The full text is NOT stored.
Availability time (avail_utc): the publication time; if it cannot be read, 23:59 New York time of the listed date.
--filter: open only articles whose title matches this regex (default: BTC, general market, macro, regulation); "" = all.

    python llm_branch/sources/collect_coindesk.py --start 2024-01-01
Running again skips saved articles. Step 2 opens 4 articles in parallel (--workers): about 11 thousand articles take 1-2 hours.
"""

from __future__ import annotations

import argparse
import re
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from common import OUT, et_to_utc, get, html_to_text, read_jsonl, write_jsonl

BASE = "https://www.coindesk.com"
BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/124.0 Safari/537.36", "Accept-Language": "en-US,en;q=0.9"}
# article links anywhere in the page (<a> tags or the JSON data of the page): /<section>/YYYY/MM/DD/<slug>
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
            print(f"  {year} page {p}: {e} -> stopping this year")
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
        print(f"  {year} page {p}: +{new} articles")
        if new == 0:
            if p == 1:
                print("  NO article link found: the page structure may have changed. First 600 characters of the body:")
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
    ap.add_argument("--workers", type=int, default=4, help="articles opened in parallel")
    a = ap.parse_args()
    end = pd.Timestamp(a.end) if a.end else pd.Timestamp.now()
    d = OUT / "coindesk"
    idx_f, out = d / "index.csv", d / "articles.jsonl"
    d.mkdir(parents=True, exist_ok=True)
    print("Step 1: list of articles...")
    I = pd.concat([list_year(y) for y in range(pd.Timestamp(a.start).year, end.year + 1)], ignore_index=True)
    if I.empty:
        raise SystemExit("The list of articles could not be read.")
    I = I[(I.list_date >= a.start) & (I.list_date <= end.date().isoformat())].drop_duplicates("url")
    I.to_csv(idx_f, index=False)
    warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
    sel = (I[I.title.str.contains(a.filter, case=False, regex=True) | I.url.str.contains(a.filter, case=False, regex=True)]
           if a.filter else I)
    have = read_jsonl(out)
    done = set(have["url"]) if len(have) else set()
    todo = sel[~sel.url.isin(done)].sort_values("list_date")
    print(f"{len(I):,} articles in the range, {len(sel):,} match the filter, {len(sel) - len(todo):,} saved, to open: {len(todo):,}")
    print(f"Step 2: publication time and description ({a.workers} threads)...")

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
                print(f"  error {futs[f].url}: {e}")
            done_n += 1
            if len(buf) >= 50:                                  # write in batches (only the main thread writes)
                write_jsonl(buf, out, mode="a")
                buf = []
            if done_n % 500 == 0:
                print(f"  {done_n:,}/{len(todo):,}")
    write_jsonl(buf, out, mode="a")
    D = read_jsonl(out)
    print(f"Done: {len(D):,} articles -> {out} | publication time found: {D['published'].notna().mean():.0%}")


if __name__ == "__main__":
    main()

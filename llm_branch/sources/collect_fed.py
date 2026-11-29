"""Lấy văn bản chính thức của Fed (federalreserve.gov): thông cáo chính sách tiền tệ / FOMC, biên bản FOMC,
bài phát biểu và điều trần của lãnh đạo Fed. Toàn văn, có ngày từ URL.

Danh sách link gom từ nhiều trang (trang nào lỗi thì bỏ qua, in ra để biết):
  - /json/ne-press.json, /json/ne-speeches.json, /json/ne-testimony.json (dữ liệu trang News & Events, nếu có);
  - trang lưu trữ theo năm: /newsevents/{năm}-speeches.htm, /newsevents/{năm}-testimony.htm,
    /newsevents/pressreleases/{năm}-press-fomc.htm, /newsevents/pressreleases/{năm}-press-monetary.htm;
  - /monetarypolicy/fomccalendars.htm (statement + minutes khoảng 5 năm gần nhất);
  - RSS (tin gần đây).
Giờ công khai (avail_utc, giờ New York có DST):
  - FOMC statement: 14:00 ET ngày họp (giờ công bố cố định của Fed);
  - biên bản FOMC: URL mang ngày họp, nhưng Fed công bố biên bản 3 tuần sau -> 14:00 ET ngày họp + 21 ngày;
  - văn bản ghi "For release at h:mm a.m./p.m." -> đúng giờ đó (ET);
  - còn lại (phát biểu, điều trần không ghi giờ): 23:59 ET cùng ngày (không biết giờ chính xác -> lấy muộn).

Chạy từ gốc BTC_PIPELINE:  python llm_branch/sources/collect_fed.py --start 2024-01-01
Chạy lại: chỉ tải các văn bản chưa có.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from common import OUT, et_to_utc, get, html_to_text, read_jsonl, write_jsonl

BASE = "https://www.federalreserve.gov"
DOC_RE = re.compile(r"(/(?:newsevents/(?:pressreleases|speech|testimony)|monetarypolicy)/"
                    r"(?:monetary|fomcminutes|[a-z]+)(\d{8})[a-z]?\.htm)")
KIND = (("/pressreleases/monetary", "press_monetary"), ("/monetarypolicy/fomcminutes", "fomc_minutes"),
        ("/speech/", "speech"), ("/testimony/", "testimony"))


def list_pages(years: range) -> list[str]:
    pages = [f"{BASE}/json/ne-press.json", f"{BASE}/json/ne-speeches.json", f"{BASE}/json/ne-testimony.json",
             f"{BASE}/monetarypolicy/fomccalendars.htm", f"{BASE}/feeds/press_monetary.xml",
             f"{BASE}/feeds/speeches_and_testimony.xml"]
    for y in years:
        pages += [f"{BASE}/newsevents/{y}-speeches.htm", f"{BASE}/newsevents/{y}-testimony.htm",
                  f"{BASE}/newsevents/pressreleases/{y}-press-fomc.htm",
                  f"{BASE}/newsevents/pressreleases/{y}-press-monetary.htm"]
    return pages


def collect_links(years: range, log=print) -> pd.DataFrame:
    found = {}
    for url in list_pages(years):
        try:
            txt = get(url, pause=0.3).text
        except Exception as e:                                      # trang không tồn tại / đổi cấu trúc
            log(f"  bỏ qua {url}: {e}")
            continue
        n0 = len(found)
        for path, d in DOC_RE.findall(txt.replace("\\/", "/")):
            kind = next((k for p, k in KIND if p in path), None)
            if kind:
                found[path] = {"path": path, "date": pd.Timestamp(d).date().isoformat(), "kind": kind}
        log(f"  {url}: +{len(found) - n0} link")
    return pd.DataFrame(found.values())


TITLE_JUNK = re.compile(r"^(Federal Reserve Board|The Fed|FRB)\s*[-:]\s*|\s*-\s*Federal Reserve Board$")
RELEASE_RE = re.compile(r"For release at (\d{1,2}):(\d{2}) ?([ap])\.?m\.?", re.I)


def parse_doc(raw: str) -> tuple[str, str]:
    m = re.search(r"(?is)<title>(.*?)</title>", raw)
    title = TITLE_JUNK.sub("", html_to_text(m.group(1))).strip() if m else ""
    body = re.search(r'(?is)<div[^>]+id="article"[^>]*>(.*?)<div[^>]+id="lastUpdate"', raw) or \
        re.search(r'(?is)<div[^>]+id="article"[^>]*>(.*)', raw) or re.search(r"(?is)<body[^>]*>(.*)</body>", raw)
    text = html_to_text(body.group(1) if body else raw)
    if len(title) < 15 or title.endswith(":"):                         # tiêu đề trang chung chung -> dòng đầu văn bản
        title = next((ln.strip() for ln in text.splitlines() if len(ln.strip()) > 15), title)[:200]
    return title, text


def release_hhmm(text: str) -> str | None:
    """Giờ công bố ghi trên văn bản ("For release at 2:00 p.m. EST") -> "14:00"."""
    m = RELEASE_RE.search(text[:600])
    if not m:
        return None
    h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0)
    return f"{h:02d}:{m.group(2)}"


def avail(kind: str, date: str, title: str, text: str = "") -> pd.Timestamp:
    if kind == "fomc_minutes":                     # URL mang ngày HỌP; Fed công bố biên bản 3 tuần sau quyết định
        return et_to_utc((pd.Timestamp(date) + pd.Timedelta(days=21)).date().isoformat(), "14:00")
    hhmm = release_hhmm(text)                      # giờ ghi trên văn bản, nếu có
    if hhmm:
        return et_to_utc(date, hhmm)
    if kind == "press_monetary" and "FOMC statement" in title:
        return et_to_utc(date, "14:00")
    return et_to_utc(date, "23:59")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default=None)
    a = ap.parse_args()
    end = pd.Timestamp(a.end) if a.end else pd.Timestamp.now()
    out = OUT / "fed" / "fed_docs.jsonl"
    have = read_jsonl(out)
    done = {u[len(BASE):] for u in have["url"]} if len(have) else set()
    print("Gom link...")
    L = collect_links(range(pd.Timestamp(a.start).year, end.year + 1))
    if L.empty:
        raise SystemExit("Không lấy được link nào: kiểm tra mạng / cấu trúc trang Fed.")
    L = L[(L.date >= a.start) & (L.date <= end.date().isoformat())].sort_values("date")
    todo = L[~L.path.isin(done)]
    print(f"{len(L)} văn bản trong khoảng, {len(L) - len(todo)} đã có, tải {len(todo)}")
    for i, r in enumerate(todo.itertuples(), 1):
        try:
            raw = get(BASE + r.path, pause=0.3).content.decode("utf-8", errors="replace")   # Fed không khai báo charset
        except Exception as e:
            print(f"  lỗi {r.path}: {e}")
            continue
        title, text = parse_doc(raw)
        write_jsonl([{"source": "federalreserve.gov", "kind": r.kind, "date": r.date, "url": BASE + r.path,
                      "title": title, "text": text, "n_chars": len(text),
                      "avail_utc": avail(r.kind, r.date, title, text).isoformat(),
                      "release_time_on_doc": release_hhmm(text)}], out, mode="a")
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}")
    D = read_jsonl(out)
    print(f"Xong: {len(D)} văn bản -> {out}")
    print(D.groupby([pd.to_datetime(D.date).dt.to_period('Q'), "kind"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()

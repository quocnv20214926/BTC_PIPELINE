"""Step A of the news filter: put Fed / FRED / CoinDesk items into one table and clean it.

Common table (load_items): id, source ('fed'|'fred'|'coindesk'), kind, section, avail_utc (UTC), title, text, url, speaker_role, series_id.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

CD_DROP_SECTIONS = {"opinion", "coindesk-indices", "learn", "web3", "consensus-magazine"}
CD_DROP_TITLE = re.compile(r"CoinDesk 20 Performance Update|Sponsored", re.I)
FED_TOPIC = re.compile(r"economic outlook|outlook|inflation|monetary policy|labor market|economy|interest rate|"
                       r"policy rate", re.I)
FED_EXCLUDE = re.compile(r"supervision|community bank|welcoming remarks|opening remarks", re.I)
STOPWORDS = {"the", "a", "an", "as", "to", "of", "in", "on", "for", "and", "is", "are", "at", "by", "with"}
DEDUPE_JACCARD, DEDUPE_HOURS = 0.6, 24
MINUTES_MARKER = "Participants' Views on Current Conditions"
WORDS = {"fomc_minutes": 2000, "speech": 800, "testimony": 800}


def fed_role(title: str) -> str | None:
    if re.search(r"\bVice Chair\b", title):
        return "vice_chair"
    if re.search(r"\bChair\b", title):
        return "chair"
    if re.search(r"\bGovernor\b", title):
        return "governor"
    return None


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9$]+(?:[.,][0-9]+)?", s.lower()) if w not in STOPWORDS}


def jaccard(a: str, b: str) -> float:
    A, B = _words(a), _words(b)
    return len(A & B) / len(A | B) if A | B else 0.0


def condense(kind: str, text: str) -> str:
    """Releases unchanged; FOMC minutes from the economic outlook on, <= 2000 words; speeches / testimony <= 800 words."""
    if kind == "fomc_minutes":
        i = text.find(MINUTES_MARKER)
        text = text[i:] if i >= 0 else text
    n = WORDS.get(kind)
    if n is None:
        return text
    w = text.split()
    return " ".join(w[:n]) if len(w) > n else text


# The Vietnamese labels below are part of the prompts of the saved runs; changing them would change every prompt.
def _fmt(x: float, kind: str) -> str:
    if kind in ("pct", "qoq_ann"):
        return f"{x:+.2f}%"
    if kind == "pp":
        return f"{x:+.2f} điểm %"
    if kind == "diff1":
        return f"{x:+.1f}"
    return f"{x:+,.0f}"


def fred_line(name, period, value, change, change_kind, prev_change) -> str:
    head = f"{name} {str(period)[:7]}: "
    if change_kind == "level" or change is None or pd.isna(change):
        return head + f"{value:g}"
    unit = " (quý, năm hoá)" if change_kind == "qoq_ann" else ""
    s = head + f"{_fmt(change, change_kind)} so với kỳ trước{unit}"
    if prev_change is not None and not pd.isna(prev_change):
        s += f" (kỳ trước: {_fmt(prev_change, change_kind)})"
    return s


def _read_jsonl(p: Path) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in p.open(encoding="utf-8") if l.strip()])


def load_items(src_dir: Path) -> pd.DataFrame:
    src_dir = Path(src_dir)
    parts = []
    F = _read_jsonl(src_dir / "fed" / "fed_docs.jsonl")
    if len(F):
        parts.append(pd.DataFrame({"id": "fed:" + F.url, "source": "fed", "kind": F.kind, "section": None,
                                   "avail_utc": F.avail_utc, "title": F.title, "text": F.text, "url": F.url,
                                   "speaker_role": None, "series_id": None}))
    fp = src_dir / "fred" / "us_releases.csv"
    if fp.exists():
        R = pd.read_csv(fp).sort_values(["series_id", "release_date"])
        R["prev_change"] = R.groupby("series_id")["change"].shift(1)
        text = [fred_line(r.name, r.period, r.value, r.change, r.change_kind, r.prev_change)
                for r in R.itertuples()]
        parts.append(pd.DataFrame({"id": "fred:" + R.series_id + ":" + R.period.astype(str), "source": "fred",
                                   "kind": "release", "section": None, "avail_utc": R.avail_utc, "title": R.name,
                                   "text": text, "url": "", "speaker_role": None, "series_id": R.series_id}))
    C = _read_jsonl(src_dir / "coindesk" / "articles.jsonl")
    if len(C):
        parts.append(pd.DataFrame({"id": "coindesk:" + C.url, "source": "coindesk", "kind": "article",
                                   "section": C.section, "avail_utc": C.avail_utc, "title": C.headline,
                                   "text": C.summary.fillna(""), "url": C.url, "speaker_role": None,
                                   "series_id": None,
                                   "edited_late": C["edited_late"] if "edited_late" in C else False}))
    D = pd.concat(parts, ignore_index=True)
    D["avail_utc"] = pd.to_datetime(D["avail_utc"], utc=True, format="ISO8601")
    return D.sort_values("avail_utc").reset_index(drop=True)


def _dedupe(C: pd.DataFrame) -> pd.DataFrame:
    keep, kept = [], []                                    # kept: (time, title) of the items kept
    win = pd.Timedelta(hours=DEDUPE_HOURS)
    for i, r in C.sort_values("avail_utc").iterrows():
        kept = [(t, s) for t, s in kept if r.avail_utc - t <= win]
        if any(jaccard(r.title, s) >= DEDUPE_JACCARD for _, s in kept):
            continue
        keep.append(i)
        kept.append((r.avail_utc, r.title))
    return C.loc[keep]


def clean(items: pd.DataFrame) -> pd.DataFrame:
    D = items.copy()
    is_fed = D.source == "fed"
    D.loc[is_fed, "speaker_role"] = D.loc[is_fed, "title"].map(fed_role)
    speech = is_fed & D.kind.isin(["speech", "testimony"])
    topic_title = D.title.str.replace("Vice Chair for Supervision", "Vice Chair", regex=False)
    ok_speech = (D.speaker_role.isin(["chair", "vice_chair", "governor"]) & topic_title.str.contains(FED_TOPIC)
                 & ~topic_title.str.contains(FED_EXCLUDE))
    D = D[~speech | ok_speech]
    is_cd = D.source == "coindesk"
    if "edited_late" in D:                                 # title / summary are a later version -> possible look-ahead
        D = D[~(is_cd & D["edited_late"].fillna(False).astype(bool))]
        is_cd = D.source == "coindesk"
    sec = D.section.fillna("")
    bad_cd = is_cd & (sec.isin(CD_DROP_SECTIONS) | sec.str.startswith("consensus-")
                      | D.title.str.contains(CD_DROP_TITLE))
    D = D[~bad_cd]
    D = pd.concat([D[D.source != "coindesk"], _dedupe(D[D.source == "coindesk"])])
    fed = D.source == "fed"
    D.loc[fed, "text"] = [condense(k, t) for k, t in zip(D.loc[fed, "kind"], D.loc[fed, "text"])]
    return D.sort_values("avail_utc").reset_index(drop=True)

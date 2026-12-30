"""Daily digest for the LLM: items with D - 7 days <= avail_utc < D, chosen by category weight.

score = weight(category) * 0.5 ** (age in days / half_life). Official items (Fed / FRED, categories with weight > 0) come first; CoinDesk
items by decreasing score, each category <= max_per_cat, reactive categories <= max_reactive per digest, total <= max_cd. Stops at the token
budget (1 token ~ 4 characters); an official item that does not fit is shortened.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# The Vietnamese labels below are part of the prompts of the saved runs; changing them would change every prompt.
SECTIONS = (("fed", "## Fed"), ("fred", "## Số liệu kinh tế Mỹ"), ("coindesk", "## Tin crypto (CoinDesk)"))
CHARS_PER_TOKEN = 4


def _block(r) -> str:
    head = f"- [{r.avail_utc:%Y-%m-%d %H:%M} UTC] ({r.category}) {r.title}"
    text = str(r.text or "").strip()
    return head + (f"\n  {text}" if text and text != r.title else "")


def _render(day: pd.Timestamp, chosen: dict[str, list[str]]) -> str:
    parts = [f"# Bản tin cho ngày {day:%Y-%m-%d} (tin từ {day - pd.Timedelta(days=7):%Y-%m-%d} "
             f"đến trước {day:%Y-%m-%d} 00:00 UTC)"]
    for src, title in SECTIONS:
        body = "\n".join(chosen.get(src, [])) or "(không có tin)"
        parts.append(f"{title}\n\n{body}")
    return "\n\n".join(parts) + "\n"


def build_digest(items: pd.DataFrame, weights: dict, day: pd.Timestamp, budget_tokens: int = 12000,
                 max_cd: int = 40, max_per_cat: int = 8, max_reactive: int = 5,
                 half_life_days: float = 3.0) -> tuple[str, pd.DataFrame]:
    day = pd.Timestamp(day)
    day = day.tz_localize("UTC") if day.tzinfo is None else day.tz_convert("UTC")
    W = items[(items.avail_utc >= day - pd.Timedelta(days=7)) & (items.avail_utc < day)].copy()
    W["weight"] = W.category.map(lambda c: float(weights.get(c, {}).get("weight", 0.0)))
    W["reactive"] = W.category.map(lambda c: bool(weights.get(c, {}).get("reactive", False)))
    W = W[W.weight > 0]
    age = (day - W.avail_utc) / pd.Timedelta(days=1)
    W["score"] = W.weight * 0.5 ** (age / half_life_days)
    official = W[W.source != "coindesk"].sort_values("avail_utc")
    cd = W[W.source == "coindesk"].sort_values(["score", "avail_utc"], ascending=[False, True])

    budget = budget_tokens * CHARS_PER_TOKEN - len(_render(day, {}))
    used, picked, n_cat, n_reac = 0, [], {}, 0
    for r in official.itertuples():
        b = _block(r)
        if used + len(b) + 1 > budget:
            b = b[:max(budget - used - 1, 0)]
            if len(b) < 80:
                continue
        used += len(b) + 1
        picked.append((r, b))
    for r in cd.itertuples():
        if sum(1 for p, _ in picked if p.source == "coindesk") >= max_cd:
            break
        if n_cat.get(r.category, 0) >= max_per_cat or (r.reactive and n_reac >= max_reactive):
            continue
        b = _block(r)
        if used + len(b) + 1 > budget:
            continue
        used += len(b) + 1
        picked.append((r, b))
        n_cat[r.category] = n_cat.get(r.category, 0) + 1
        n_reac += int(r.reactive)

    chosen: dict[str, list[str]] = {}
    for r, b in sorted(picked, key=lambda x: x[0].avail_utc):
        chosen.setdefault(r.source, []).append(b)
    sel = pd.DataFrame([{"id": r.id, "source": r.source, "category": r.category, "score": float(r.score),
                         "avail_utc": r.avail_utc, "title": r.title} for r, _ in picked],
                       columns=["id", "source", "category", "score", "avail_utc", "title"])
    return _render(day, chosen), sel


def write_range(items: pd.DataFrame, weights: dict, start: str, end: str, out_dir: Path, **kw) -> pd.DataFrame:
    """Digest of each day in [start, end): <day>.md + <day>.json (chosen items, scores, categories)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for day in pd.date_range(start, end, freq="D", tz="UTC", inclusive="left"):
        md, sel = build_digest(items, weights, day, **kw)
        (out_dir / f"{day:%Y-%m-%d}.md").write_text(md, encoding="utf-8")
        recs = sel.assign(avail_utc=sel.avail_utc.astype(str)).to_dict("records")
        (out_dir / f"{day:%Y-%m-%d}.json").write_text(json.dumps({"day": f"{day:%Y-%m-%d}", "items": recs},
                                                                 ensure_ascii=False, indent=1), encoding="utf-8")
        rows.append({"day": f"{day:%Y-%m-%d}", "n_fed": int((sel.source == "fed").sum()),
                     "n_fred": int((sel.source == "fred").sum()), "n_cd": int((sel.source == "coindesk").sum()),
                     "approx_tokens": len(md) // CHARS_PER_TOKEN})
    return pd.DataFrame(rows)

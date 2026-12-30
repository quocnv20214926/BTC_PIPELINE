"""Run the news filter: step A (clean + categorise) -> step B (effect in 2024, weights) -> daily digests.

    python llm_branch/filter/run_filter.py
Output in historical_data/news_digest/: items_categorized.csv, filter_report.txt, impact_2024_h<H>.csv and, for each horizon H (default 4
and 24 hours), a folder h<H>/ with weights.json, official/<day>.md|json, digest_stats.csv.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]

from categorize import categorize  # noqa: E402
from digest import write_range  # noqa: E402
from impact import group_impact, load_prices, save_weights  # noqa: E402
from items import clean, load_items  # noqa: E402

pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "historical_data" / "news_sources"))
    ap.add_argument("--prices", default=str(ROOT / "historical_data" / "BTCUSDT_5m_all.csv"))
    ap.add_argument("--out", default=str(ROOT / "historical_data" / "news_digest"))
    ap.add_argument("--calib-start", default="2024-01-01")
    ap.add_argument("--calib-end", default="2025-01-01")
    ap.add_argument("--digest-start", default="2024-02-01")
    ap.add_argument("--digest-end", default=None, help="default: the day after the latest item")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--horizons", type=int, nargs="+", default=[4, 24], help="horizons of the effect (hours)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        raw = load_items(Path(a.src))
        items = clean(raw)
        items["category"] = categorize(items)
        print("== Step A: items by source (before -> after cleaning)")
        print(pd.DataFrame({"before": raw.source.value_counts(), "after": items.source.value_counts()}).to_string())
        print("\n== Items by category (all / calibration period)")
        cal = items[(items.avail_utc >= pd.Timestamp(a.calib_start, tz="UTC"))
                    & (items.avail_utc < pd.Timestamp(a.calib_end, tz="UTC"))]
        print(pd.DataFrame({"all": items.category.value_counts(),
                            "calibration": cal.category.value_counts()}).fillna(0).astype(int).to_string())
        items.drop(columns=["text"]).to_csv(out / "items_categorized.csv", index=False)

        logc = load_prices(Path(a.prices), a.calib_start, a.calib_end)
        end = a.digest_end or (items.avail_utc.max().floor("D") + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        for H in a.horizons:
            T = group_impact(items, logc, a.calib_start, a.calib_end, n_boot=a.n_boot, horizon_h=H)
            T = T.sort_values(["keep", "weight"], ascending=False)
            T.to_csv(out / f"impact_2024_h{H}.csv", index=False)
            sub = out / f"h{H}"
            save_weights(T, sub / "weights.json")
            print(f"\n== Step B (horizon {H}h): effect by category, calibration [{a.calib_start}, {a.calib_end})")
            print(T.drop(columns=["horizon_h"]).round(3).to_string(index=False))
            if H >= 24:                               # sensitivity: without reference points that have an item of the same category within +-24h
                X = group_impact(items, logc, a.calib_start, a.calib_end, n_boot=a.n_boot, horizon_h=H, excl_h=H)
                X.to_csv(out / f"impact_2024_h{H}_excl{H}.csv", index=False)
                print(f"\n-- Sensitivity, horizon {H}h, without reference points near an item of the same category (+-{H}h; for the report only)")
                print(X[["category", "n", "dropped", "impact", "ci_lo", "ci_hi", "keep"]].round(3)
                      .to_string(index=False))
            weights = json.loads((sub / "weights.json").read_text(encoding="utf-8"))
            S = write_range(items, weights, a.digest_start, end, sub / "official")
            S.to_csv(sub / "digest_stats.csv", index=False)
            print(f"\n== Digests, horizon {H}h, {a.digest_start} -> {end}: {len(S)} days")
            print(S[["n_fed", "n_fred", "n_cd", "approx_tokens"]].describe(percentiles=[0.5, 0.95]).round(1)
                  .to_string())
    rep = buf.getvalue()
    (out / "filter_report.txt").write_text(rep, encoding="utf-8")
    print(rep)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

"""Signal-addition experiment: union of the base signals with the top X% of the direction filter ALONE over all hours.

Base : touch top 20% (14 days) AND direction top 10% (90 days, long/short balanced, computed over the candles passing touch).
Added: direction-only (gate_order = dir_first, NO touch filter): |p_up - 0.5| in the top X% of ALL candles of the previous 90 days
       (long/short balanced), X in {5%, 10%}. Combined signal = base UNION direction-only (de-duplicated by hour).
Unchanged: TP = SL = b, hold at most 8h, limit pullback, at most 5 positions, >= 1 hour apart, 1% risk / trade.
Variants: base, U5 (base + dir5), U10 (base + dir10); controls: D5, D10 (direction-only, no touch).

Procedure: select on dev 2022-2024 (ensemble + 5 seeds; 'good' = >= 150 trades/year, mean R/trade over 5 seeds > base, worst seed >= base);
then test 2025 -> 2026-10-08 (walk-forward) run ONCE. Also measures the ADDED trades (in the union, not in the base).

    python experiments/exp_dir_union.py --check-only
    python experiments/exp_dir_union.py
Output: artifacts/1h_strategy_v2/exp_dir_union/{report.txt, dev_grid.csv, test.csv}
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

import exp_common as cm
import strategy_h1 as st

OUT = cm.V2 / "exp_dir_union"
DIR_TOPS = (0.05, 0.10)


def dir_only_rows(P, cfg, suffix: str, top: float) -> pd.DataFrame:
    """Direction-only signals: threshold computed over all candles of the previous 90 days, no touch filter."""
    c2 = replace(cfg, gate_order="dir_first")
    sig = st.make_signals(P, c2, touch_tops=[1.0], dir_tops=[top], suffix=suffix)
    return sig["rows"][sig[(1.0, float(top))]].copy()


def union_rows(base: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    add = extra[~extra["sample"].isin(base["sample"])]
    return pd.concat([base, add], ignore_index=True).sort_values("t_ns", kind="stable").reset_index(drop=True)


def build_sets(P, cfg, suffix: str) -> dict[str, pd.DataFrame]:
    base = cm.signal_rows(P, cfg, suffix)
    out = {"base": base}
    for top in DIR_TOPS:
        d = dir_only_rows(P, cfg, suffix, top)
        k = int(round(top * 100))
        out[f"U{k}"] = union_rows(base, d)
        out[f"D{k}"] = d
    return out


def stats_row(name, T, years=None) -> dict:
    r = {"variant": name, "trades": len(T), "R_per_trade": float(T.R.mean()), "total_R": float(T.R.sum()),
         "win": float((T.R > 0).mean()), "long": float((T.side > 0).mean())}
    if years:
        r.update(cm.year_R(T, years))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    say = cm.start(OUT)
    cfg = cm.locked_config()
    D = st.build(cfg, log=say)
    feat = cm.feature_table(D)
    dev_end = st._ns(cfg.dev_end)
    P_dev = cm.load_P(D, cfg, "dev", say)
    P_test = cm.load_P(D, cfg, "test", say)
    seeds = [f"_s{s}" for s in cfg.seeds]

    start_recent = cm.validation_end()

    def cut(R):
        return R[R.t_ns < start_recent.value]

    sets_dev = {s: build_sets(P_dev, cfg, s) for s in ("", *seeds)}
    sets_test = {s: build_sets(P_test, cfg, s) for s in ("", *seeds)}
    for k, R in sets_dev[""].items():
        say(f"dev  {k}: {len(R)} signals")
    for k, R in sets_test[""].items():
        say(f"test {k}: {len(cut(R))} signals")

    T0 = cm.run(D, sets_dev[""]["base"], feat, {}, cfg, dev_end)
    Tt0 = cm.run(D, cut(sets_test[""]["base"]), feat, {}, cfg)
    say(f"Reproduction check: dev base {len(T0)} trades / {T0.R.sum():.2f}R (expected 575 / 115.23); "
        f"test base {len(Tt0)} trades / {Tt0.R.sum():.2f}R (expected 380 / 78.61)")
    if a.check_only:
        say.save("report_check.txt")
        return

    # ---------------- dev
    names = ["base", "U5", "U10", "D5", "D10"]
    grid = []
    for nm in names:
        T = cm.run(D, sets_dev[""][nm], feat, {}, cfg, dev_end)
        r = stats_row(nm, T, cm.DEV_YEARS)
        r["score"], r["valid"] = cm.score(r, cm.DEV_YEARS, cfg.select_weight_worst, cfg.min_trades_per_year)
        sr = [float(cm.run(D, sets_dev[s][nm], feat, {}, cfg, dev_end).R.mean()) for s in seeds]
        r.update(cm.seed_stats(sr))
        sb = set(sets_dev[""]["base"]["sample"])
        r["R_added"] = float(T[~T["sample"].isin(sb)].R.sum()) 
        r["n_added"] = int((~T["sample"].isin(sb)).sum())
        grid.append(r)
    G = pd.DataFrame(grid)
    G["good"] = cm.mark_good(G, "base")
    G.to_csv(OUT / "dev_grid.csv", index=False)
    say("\n== Dev 2022-2024 (R_added / n_added: trades not in the base signals)")
    say(G.round(4).to_string(index=False))

    # ---------------- test (run once)
    res = []
    for nm in names:
        T = cm.run(D, cut(sets_test[""][nm]), feat, {}, cfg)
        s = st.summarize(T, st.equity_curve(T, cfg.risk_per_trade))
        sb = set(cut(sets_test[""]["base"])["sample"])
        sr = [float(cm.run(D, cut(sets_test[sd][nm]), feat, {}, cfg).R.mean()) for sd in seeds]
        y = cm.year_R(T, (2025, 2026))
        res.append({"variant": nm, "trades": s["trades"], "win rate": s["win_rate"], "R/trade": s["R_per_trade"],
                    "total R": s["total_R"], "max DD R": s["max_dd_R"], "equity x": s["equity_multiple"],
                    "n_added": int((~T["sample"].isin(sb)).sum()), "R_added": float(T[~T["sample"].isin(sb)].R.sum()),
                    "seed mean": float(np.mean(sr)), "worst seed": float(np.min(sr)), **y})
    TS = pd.DataFrame(res)
    TS.to_csv(OUT / "test.csv", index=False)
    say("\n== Test 2025 -> 2026-10-08 (run once)")
    say(TS.round(3).to_string(index=False))
    say.save()
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

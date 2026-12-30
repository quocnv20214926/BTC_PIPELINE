"""Union of the base signals (touch first -> direction second) with the reversed order (direction first -> touch second).
dir_first: direction threshold over ALL candles of the previous 90 days (balanced), touch threshold (top 20%, 14 days) over the candles that already passed direction.
Variants: base, DFx (dir_first only, dir_top x), Ux (base ∪ DFx), x in {10%, 20%}. Selected on dev 2022-2024, test run once.
    python experiments/exp_gate_union.py
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np
import pandas as pd
import exp_common as cm
import strategy_h1 as st
import exp_dir_union as du

OUT = cm.V2 / "exp_gate_union"
TOPS = (0.10, 0.20)

def build_sets(P, cfg, suffix):
    base = cm.signal_rows(P, cfg, suffix)
    out = {"base": base}
    c2 = replace(cfg, gate_order="dir_first")
    for x in TOPS:
        sig = st.make_signals(P, c2, touch_tops=[cfg.touch_top], dir_tops=[x], suffix=suffix)
        d = sig["rows"][sig[(float(cfg.touch_top), float(x))]].copy()
        k = int(round(x * 100))
        out[f"DF{k}"] = d
        out[f"U{k}"] = du.union_rows(base, d)
    return out

def main():
    say = cm.start(OUT)
    cfg = cm.locked_config()
    D = st.build(cfg, log=say)
    feat = cm.feature_table(D)
    dev_end = st._ns(cfg.dev_end)
    P_dev, P_test = cm.load_P(D, cfg, "dev", say), cm.load_P(D, cfg, "test", say)
    seeds = [f"_s{s}" for s in cfg.seeds]
    start_recent = cm.validation_end()
    cut = lambda R: R[R.t_ns < start_recent.value]
    sd = {s: build_sets(P_dev, cfg, s) for s in ("", *seeds)}
    stt = {s: build_sets(P_test, cfg, s) for s in ("", *seeds)}
    names = list(sd[""].keys())
    for k in names:
        say(f"{k}: dev {len(sd[''][k])} signals, test {len(cut(stt[''][k]))}")
    # intersection between the two orders
    for x in TOPS:
        k = int(round(x*100))
        a, b = set(sd[""]["base"]["sample"]), set(sd[""][f"DF{k}"]["sample"])
        say(f"dev: DF{k} intersect base {len(a & b)} / base {len(a)} / DF {len(b)}")
    grid = []
    for nm in names:
        T = cm.run(D, sd[""][nm], feat, {}, cfg, dev_end)
        r = du.stats_row(nm, T, cm.DEV_YEARS)
        r["score"], r["valid"] = cm.score(r, cm.DEV_YEARS, cfg.select_weight_worst, cfg.min_trades_per_year)
        sr = [float(cm.run(D, sd[s][nm], feat, {}, cfg, dev_end).R.mean()) for s in seeds]
        r.update(cm.seed_stats(sr))
        sb = set(sd[""]["base"]["sample"])
        r["n_added"] = int((~T["sample"].isin(sb)).sum())
        r["R_added"] = float(T[~T["sample"].isin(sb)].R.sum())
        grid.append(r)
    G = pd.DataFrame(grid)
    G["good"] = cm.mark_good(G, "base")
    G.to_csv(OUT / "dev_grid.csv", index=False)
    say("\n== Dev 2022-2024")
    say(G.round(4).to_string(index=False))
    res = []
    for nm in names:
        T = cm.run(D, cut(stt[""][nm]), feat, {}, cfg)
        s = st.summarize(T, st.equity_curve(T, cfg.risk_per_trade))
        sb = set(cut(stt[""]["base"])["sample"])
        sr = [float(cm.run(D, cut(stt[x][nm]), feat, {}, cfg).R.mean()) for x in seeds]
        res.append({"variant": nm, "trades": s["trades"], "win rate": s["win_rate"], "R/trade": s["R_per_trade"],
                    "total R": s["total_R"], "max DD R": s["max_dd_R"], "equity x": s["equity_multiple"],
                    "n_added": int((~T["sample"].isin(sb)).sum()), "R_added": float(T[~T["sample"].isin(sb)].R.sum()),
                    "seed mean": float(np.mean(sr)), "worst seed": float(np.min(sr)), **cm.year_R(T, (2025, 2026))})
    TS = pd.DataFrame(res)
    TS.to_csv(OUT / "test.csv", index=False)
    say("\n== Test 2025 -> 2026-10-08 (run once)")
    say(TS.round(3).to_string(index=False))
    say.save()

if __name__ == "__main__":
    main()

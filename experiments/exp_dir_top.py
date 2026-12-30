"""Raise the direction threshold (touch_first unchanged, touch top 20%): dir_top in {10% (base), 15%, 20%}.
Selected on dev 2022-2024 (ensemble + 5 seeds; 'good' = >=150 trades/year, mean R/trade over 5 seeds > base, worst seed >= base),
test 2025 -> 2026-10-08 run once. Also measures the side accuracy of the extra signals (passing dir 15/20% but not 10%).
    python experiments/exp_dir_top.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import exp_common as cm
import strategy_h1 as st
import exp_dir_union as du

OUT = cm.V2 / "exp_dir_top"
TOPS = (0.10, 0.15, 0.20)

def sets(P, cfg, suffix):
    sig = st.make_signals(P, cfg, touch_tops=[cfg.touch_top], dir_tops=list(TOPS), suffix=suffix)
    R = sig["rows"]
    return {f"dir{int(round(x*100))}": R[sig[(float(cfg.touch_top), float(x))]].copy() for x in TOPS}

def main():
    say = cm.start(OUT)
    cfg = cm.locked_config()
    D = st.build(cfg, log=say)
    feat = cm.feature_table(D)
    dev_end = st._ns(cfg.dev_end)
    P_dev, P_test = cm.load_P(D, cfg, "dev", say), cm.load_P(D, cfg, "test", say)
    seeds = [f"_s{s}" for s in cfg.seeds]
    sr = cm.validation_end()
    cut = lambda R: R[R.t_ns < sr.value]
    sd = {s: sets(P_dev, cfg, s) for s in ("", *seeds)}
    stt = {s: sets(P_test, cfg, s) for s in ("", *seeds)}
    names = list(sd[""].keys())
    # side accuracy of the extra part (not passing dir10)
    for ph, S, R0 in (("dev", sd, None), ("test", stt, cut)):
        b = set(S[""]["dir10"]["sample"])
        for nm in names[1:]:
            R = S[""][nm]
            R = R0(R) if R0 else R
            a = R[~R["sample"].isin(b)]
            a = a[a["first"] != 0]
            c = R[R["sample"].isin(b)]
            c = c[c["first"] != 0]
            say(f"{ph} {nm}: signals {len(R)}; extra part {int((~R['sample'].isin(b)).sum())}, correct side {(a.side==a['first']).mean():.3f} "
                f"(n={len(a)}); base part correct side {(c.side==c['first']).mean():.3f} (n={len(c)})")
    grid = []
    for nm in names:
        T = cm.run(D, sd[""][nm], feat, {}, cfg, dev_end)
        r = du.stats_row(nm, T, cm.DEV_YEARS)
        r["score"], r["valid"] = cm.score(r, cm.DEV_YEARS, cfg.select_weight_worst, cfg.min_trades_per_year)
        s_ = [float(cm.run(D, sd[s][nm], feat, {}, cfg, dev_end).R.mean()) for s in seeds]
        r.update(cm.seed_stats(s_))
        grid.append(r)
    G = pd.DataFrame(grid)
    G["good"] = cm.mark_good(G, "dir10")
    G.to_csv(OUT / "dev_grid.csv", index=False)
    say("\n== Dev 2022-2024")
    say(G.round(4).to_string(index=False))
    res = []
    for nm in names:
        T = cm.run(D, cut(stt[""][nm]), feat, {}, cfg)
        s = st.summarize(T, st.equity_curve(T, cfg.risk_per_trade))
        s_ = [float(cm.run(D, cut(stt[x][nm]), feat, {}, cfg).R.mean()) for x in seeds]
        res.append({"variant": nm, "trades": s["trades"], "win rate": s["win_rate"], "R/trade": s["R_per_trade"],
                    "total R": s["total_R"], "max DD R": s["max_dd_R"], "equity x": s["equity_multiple"],
                    "seed mean": float(np.mean(s_)), "worst seed": float(np.min(s_)), **cm.year_R(T, (2025, 2026))})
    TS = pd.DataFrame(res)
    TS.to_csv(OUT / "test.csv", index=False)
    say("\n== Test 2025 -> 2026-10-08 (run once)")
    say(TS.round(3).to_string(index=False))
    say.save()

if __name__ == "__main__":
    main()

"""Stage 1: change only the exit method (TP = k_tp·b, SL = k_sl·b), keeping the signals / entry method / b of touch_direction_h1_v2 unchanged.

Design (approved 2026-11-29):
  grid k_tp ∈ {1, 1.25, 1.5, 2, 2.5} × k_sl ∈ {0.75, 1, 1.25, 1.5} = 20 cells; signals are reused from the fold cache (no retraining).
  Cells are chosen on DEV (< dev_end) and then locked: score = 0.5·mean + 0.5·min of R/trade by year, each year >= 150 trades,
  computed for the ensemble and for each seed (cell score = mean of the seed scores; a cell qualifies when every seed and the ensemble have enough trades).
  Only after locking is test examined (dev_end -> 2026-10-08). The new period (42 trades, from 2026-10-08) is only reported, not used for selection.
  Improvement = mean R/trade over 5 seeds up AND worst seed up, versus the base cell (1, 1).
R is in units of SL (R = profit / SL) and fees are measured relative to SL -> a larger SL means fees take less R.

    python model_training/exp_tpsl_grid.py --check-only
    python model_training/exp_tpsl_grid.py
Output: artifacts/1h_strategy_v2/exp_tpsl_grid/{report.txt, grid.csv, locked_trades.csv}
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import exp_exec_variants as ev  # noqa: E402
import strategy_h1 as st  # noqa: E402

V2 = ROOT / "artifacts" / "1h_strategy_v2"
OUT = V2 / "exp_tpsl_grid"
H_NS, M5 = 3_600_000_000_000, 300_000_000_000
K_TP = (1.0, 1.25, 1.5, 2.0, 2.5)
K_SL = (0.75, 1.0, 1.25, 1.5)
MIN_PER_YEAR = 150


def run_cell(D, cfg, rows, tp, sl):
    c = dataclasses.replace(cfg, tp_mult=tp, sl_mult=sl)
    S = st.simulate(D, rows, c)
    keep = st.select_trades(S, c.max_positions, c.min_gap_bars)
    return st.trades_table(S[keep].reset_index(drop=True))


def max_dd(R):
    cum = np.r_[0, np.cumsum(R)]
    return float((np.maximum.accumulate(cum) - cum).max())


def year_stats(T, a, b):
    """R/trade and number of trades by calendar year within [a, b)."""
    X = T[(T.t_ns >= a) & (T.t_ns < b)]
    y = pd.to_datetime(X.t_ns, utc=True).dt.year
    g = X.groupby(y).R.agg(["mean", "count"])
    return g


def dev_score(T, dev_start, dev_end):
    g = year_stats(T, dev_start, dev_end)
    if g.empty:
        return -np.inf, False
    return float(0.5 * g["mean"].mean() + 0.5 * g["mean"].min()), bool((g["count"] >= MIN_PER_YEAR).all())


def period_stats(T, a, b):
    X = T[(T.t_ns >= a) & (T.t_ns < b)].sort_values("exit_ns")
    if X.empty:
        return {"trades": 0, "R/trade": np.nan, "total R": 0.0, "max DD R": 0.0, "win rate": np.nan}
    return {"trades": len(X), "R/trade": float(X.R.mean()), "total R": float(X.R.sum()),
            "max DD R": max_dd(X.R.to_numpy()), "win rate": float((X.R > 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        lines.append(s)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    cfg = st.load_locked(str(V2 / "config_locked.json"))
    D = st.build(cfg, log=say)
    dev_end = st._ns(cfg.dev_end)
    W = pd.read_csv(V2 / "walkforward_signals.csv")
    start_recent = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    P_dev, P_test = ev.load_P(D, cfg, "dev", say), ev.load_P(D, cfg, "test", say)

    def rows_for(suffix=""):
        rd = ev.signal_rows(P_dev, cfg, suffix)
        rt = ev.signal_rows(P_test, cfg, suffix)
        rd = rd[rd.t_ns < dev_end]
        rt = rt[(rt.t_ns >= dev_end) & (rt.t_ns < start_recent.value)]
        R = pd.concat([rd, rt], ignore_index=True)
        return R.sort_values("t_ns").reset_index(drop=True)

    # signals of the new period from the bundle (ensemble)
    import backtest_recent as br
    b = st.load_bundle(str(V2 / "models_final.joblib"))
    pos = pd.read_csv(cfg.positioning_csv, usecols=["open_time_ms", "m_ok"])
    pos_end = int(pos.open_time_ms[pos.m_ok == 1].max()) * 1_000_000
    t_all = D.ds.timestamp_ns.astype(np.int64)
    new = np.flatnonzero((t_all >= start_recent.value) & (t_all + H_NS <= pos_end + M5))
    pt, pu = br.predict(b, D, new)
    Pn = pd.DataFrame({"t_ns": t_all[new], "p_touch": pt, "p_up": pu})
    Hb = b["history"][["t_ns", "p_touch", "p_up"]]
    Sn = br.signals_from(pd.concat([Hb[Hb.t_ns < start_recent.value], Pn]), Pn.t_ns.to_numpy(np.int64), cfg)
    Sn = Sn[Sn.signal].copy()
    Sn["sample"] = new[np.searchsorted(t_all[new], Sn.t_ns.to_numpy())]
    Sn["b"] = D.ds.barrier_pct[Sn["sample"].to_numpy()]
    r0 = rows_for()
    common = [c for c in r0.columns if c in Sn.columns]
    ens_rows = pd.concat([r0[common], Sn[common]], ignore_index=True).sort_values("t_ns").reset_index(drop=True)
    seed_rows = {s: rows_for(f"_s{s}") for s in cfg.seeds}

    # reproduction check of the base cell
    Tb = run_cell(D, cfg, ens_rows, 1.0, 1.0)
    m = (Tb.t_ns >= dev_end) & (Tb.t_ns < start_recent.value)
    say(f"Check of the base cell (1, 1): test 2025 -> 2026-10-08: {int(m.sum())} trades, {Tb.R[m].sum():.2f}R (expected 376 trades, 80.45R)")
    if a.check_only:
        return
    dev_start = int(min(r.t_ns.min() for r in seed_rows.values()))
    end_all = int(ens_rows.t_ns.max()) + 1

    recs, locked_pool = [], {}
    for tp in K_TP:
        for sl in K_SL:
            T_e = run_cell(D, cfg, ens_rows, tp, sl)
            T_s = {s: run_cell(D, cfg, r, tp, sl) for s, r in seed_rows.items()}
            sc_e, ok_e = dev_score(T_e, dev_start, dev_end)
            sc = {s: dev_score(T, dev_start, dev_end) for s, T in T_s.items()}
            row = {"k_tp": tp, "k_sl": sl,
                   "dev_score_seed_mean": float(np.mean([v[0] for v in sc.values()])),
                   "dev_score_seed_worst": float(np.min([v[0] for v in sc.values()])),
                   "dev_enough_trades": bool(ok_e and all(v[1] for v in sc.values()))}
            for name, (a0, a1) in (("dev", (dev_start, dev_end)), ("test", (dev_end, start_recent.value))):
                ps = [period_stats(T, a0, a1) for T in T_s.values()]
                pe = period_stats(T_e, a0, a1)
                row.update({f"{name}_trades": pe["trades"], f"{name}_win": pe["win rate"], f"{name}_totalR": pe["total R"],
                            f"{name}_maxDD": pe["max DD R"],
                            f"{name}_R/trade_seedmean": float(np.mean([p["R/trade"] for p in ps])),
                            f"{name}_R/trade_seedworst": float(np.min([p["R/trade"] for p in ps]))})
            pr = period_stats(T_e, start_recent.value, end_all)
            row.update({"new_trades": pr["trades"], "new_totalR": pr["total R"], "new_R/trade": pr["R/trade"]})
            recs.append(row)
            locked_pool[(tp, sl)] = (T_e, T_s)
        print(f"  k_tp {tp} done")
    G = pd.DataFrame(recs)
    G.to_csv(OUT / "grid.csv", index=False)

    base = G[(G.k_tp == 1.0) & (G.k_sl == 1.0)].iloc[0]
    okc = G[G.dev_enough_trades]
    best = okc.loc[okc.dev_score_seed_mean.idxmax()]
    k = (best.k_tp, best.k_sl)
    say("\n== Grid on DEV (used for selection). Columns: score = 0.5·mean + 0.5·worst year of R/trade by year; mean / worst over 5 seeds")
    cols = ["k_tp", "k_sl", "dev_enough_trades", "dev_score_seed_mean", "dev_score_seed_worst", "dev_trades", "dev_win",
            "dev_R/trade_seedmean", "dev_R/trade_seedworst", "dev_totalR", "dev_maxDD"]
    say(G[cols].round(3).to_string(index=False))
    say(f"\n== LOCKED CELL (selected on dev): TP = {k[0]}b, SL = {k[1]}b   (base cell: 1b / 1b, dev score {base.dev_score_seed_mean:.3f})")
    say("\n== Grid on TEST 2025 -> 2026-10-08 (for observation only, NOT used for selection)")
    tc = ["k_tp", "k_sl", "test_trades", "test_win", "test_R/trade_seedmean", "test_R/trade_seedworst", "test_totalR", "test_maxDD",
          "new_trades", "new_totalR"]
    say(G[tc].round(3).to_string(index=False))

    lk = G[(G.k_tp == k[0]) & (G.k_sl == k[1])].iloc[0]
    d_mean = lk["test_R/trade_seedmean"] - base["test_R/trade_seedmean"]
    d_worst = lk["test_R/trade_seedworst"] - base["test_R/trade_seedworst"]
    ok = d_mean > 0 and d_worst > 0
    say("\n== Locked cell vs base on TEST")
    say(f"  mean-seed R/trade: {base['test_R/trade_seedmean']:.3f} -> {lk['test_R/trade_seedmean']:.3f} ({d_mean:+.3f})")
    say(f"  worst-seed R/trade: {base['test_R/trade_seedworst']:.3f} -> {lk['test_R/trade_seedworst']:.3f} ({d_worst:+.3f})")
    say(f"  ensemble total R: {base.test_totalR:.1f} -> {lk.test_totalR:.1f}; drawdown: {base.test_maxDD:.1f} -> {lk.test_maxDD:.1f}; "
        f"trades {int(base.test_trades)} -> {int(lk.test_trades)}")
    say(f"  new period: {base.new_totalR:.1f}R ({int(base.new_trades)} trades) -> {lk.new_totalR:.1f}R ({int(lk.new_trades)} trades)")
    say("  CONCLUSION by the pre-set criterion: " + ("IMPROVED" if ok else "NOT improved"))

    T_e = locked_pool[k][0]
    T_e.to_csv(OUT / "locked_trades.csv", index=False)
    say("\n== R/trade by year (ensemble): base | locked cell")
    yb = year_stats(locked_pool[(1.0, 1.0)][0], 0, end_all)
    yl = year_stats(T_e, 0, end_all)
    say(pd.concat([yb.add_prefix("base_"), yl.add_prefix("locked_")], axis=1).round(3).to_string())
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

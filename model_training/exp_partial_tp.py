"""Partial profit-taking on the V0 signal (touch_direction_h1_v2): 50% at +1b, 50% at +2b, initial SL -1b for both halves.
When the first half takes profit at +1b, the SL of the remaining half is moved to `off`·b relative to the entry price (0 = breakeven, 0.1, 0.25 = slightly positive).

Design (approved 2026-11-29). Signals, entry method, b, max 9h hold: unchanged from V0 (fold cache, no retraining).
Cells tested: base (full TP at 1b) | split 1b/2b with SL after TP1 = 0 | +0.1b | +0.25b | keep -1b (control, SL not moved).
R in units of the initial SL: R = 0.5·R_half1 + 0.5·R_half2 - fee/SL (entry fee once, exit fee split per half -> same total as before).
5m candle convention (conservative): SL first; a candle that touches both +1b and the new SL level -> treated as stopped in that candle; the stop is checked before TP2;
a candle after TP1 whose open gaps through the stop level -> filled at the open price. A trade counts as open (for the 5-trade limit) until the remaining half exits.
Cells are chosen on DEV (< dev_end), score = 0.5·mean + 0.5·min of R/trade by year (each year >= 150 trades) averaged over 5 seeds; locked before looking at test.
Improvement = mean R/trade over 5 seeds up AND worst seed up versus the base cell (on test; dev also reported). The 42 new trades are only reported.

    python model_training/exp_partial_tp.py --check-only
    python model_training/exp_partial_tp.py
Output: artifacts/1h_strategy_v2/exp_partial_tp/{report.txt, grid.csv, locked_trades.csv}
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import exp_exec_variants as ev  # noqa: E402
import strategy_h1 as st  # noqa: E402
from modelv2 import njit  # noqa: E402

V2 = ROOT / "artifacts" / "1h_strategy_v2"
OUT = V2 / "exp_partial_tp"
H_NS, M5 = 3_600_000_000_000, 300_000_000_000
MIN_PER_YEAR = 150
KIND = {1: "full TP", 2: "TP1 then stop", 5: "TP1 then timeout", -1: "SL", 3: "timeout", 4: "period-end cut"}
CELLS = {"base": None, "split, SL→breakeven": 0.0, "split, SL→+0.1b": 0.1, "split, SL→+0.25b": 0.25, "split, keep SL −1b": -1.0}


@njit(cache=True)
def _sim_partial(o, h, l, c, start, side, b, tp1m, tp2m, slm, off, w1, maxb, mode, pb_mult, pb_bars, fill_bp, end_idx):
    """Like strategy_h1._simulate but with partial profit-taking. tp2m <= tp1m: take full profit at tp1 (identical to _simulate).
    kind: 1 full TP, 2 TP1 then stop, 5 TP1 then timeout, -1 SL, 3 timeout, 4 period-end cut."""
    m = len(start)
    ent = np.full(m, -1, np.int64)
    epx = np.full(m, np.nan)
    maker = np.zeros(m, np.bool_)
    ex = np.full(m, -1, np.int64)
    xpx = np.full(m, np.nan)
    kind = np.zeros(m, np.int64)
    R = np.full(m, np.nan)
    hit1 = np.zeros(m, np.bool_)
    for j in range(m):
        s, i0 = side[j], start[j]
        sl, t1, t2 = slm * b[j], tp1m * b[j], tp2m * b[j]
        intrabar = False
        if i0 > end_idx:
            continue
        if mode == 1:
            lim = o[i0] * math.exp(-s * pb_mult * b[j])
            filled, e = -1, 0.0
            for k in range(i0, min(i0 + pb_bars, end_idx + 1)):
                if (s > 0 and o[k] <= lim) or (s < 0 and o[k] >= lim):
                    filled, e = k, o[k]
                    break
                if (s > 0 and l[k] <= lim * (1 - fill_bp)) or (s < 0 and h[k] >= lim * (1 + fill_bp)):
                    filled, e, intrabar = k, lim, True
                    break
            if filled >= 0:
                ie = filled
                maker[j] = True
            else:
                ie = i0 + pb_bars
                if ie > end_idx:
                    continue
                e = o[ie]
        else:
            ie, e = i0, o[i0]
        ent[j], epx[j] = ie, e
        tp1p, tp2p, slp = e * math.exp(s * t1), e * math.exp(s * t2), e * math.exp(-s * sl)
        stp = e * math.exp(s * off * b[j])
        runner = t2 > t1 + 1e-12
        stage, k1 = 0, -1
        k_end = min(end_idx + 1, ie + maxb)
        done = False
        for k in range(ie, k_end):
            if stage == 0:
                if (s > 0 and l[k] <= slp) or (s < 0 and h[k] >= slp):
                    px = slp
                    if (s > 0 and o[k] < slp) or (s < 0 and o[k] > slp):
                        px = o[k]
                    ex[j], xpx[j], kind[j] = k, px, -1
                    R[j] = s * math.log(px / e) / sl
                    done = True
                    break
                if intrabar and k == ie:
                    continue
                if (s > 0 and h[k] >= tp1p) or (s < 0 and l[k] <= tp1p):
                    if not runner:
                        ex[j], xpx[j], kind[j] = k, tp1p, 1
                        R[j] = s * math.log(tp1p / e) / sl
                        done = True
                        break
                    stage, k1 = 1, k
                    hit1[j] = True
                else:
                    continue
            # stage 1 (the candle that just touched TP1): stop first, then TP2
            r1 = w1 * s * math.log(tp1p / e) / sl
            if (s > 0 and l[k] <= stp) or (s < 0 and h[k] >= stp):
                px = stp
                if k != k1 and ((s > 0 and o[k] < stp) or (s < 0 and o[k] > stp)):
                    px = o[k]
                ex[j], xpx[j], kind[j] = k, px, 2
                R[j] = r1 + (1.0 - w1) * s * math.log(px / e) / sl
                done = True
                break
            if (s > 0 and h[k] >= tp2p) or (s < 0 and l[k] <= tp2p):
                ex[j], xpx[j], kind[j] = k, tp2p, 1
                R[j] = r1 + (1.0 - w1) * s * math.log(tp2p / e) / sl
                done = True
                break
        if not done:
            ex[j], xpx[j] = k_end - 1, c[k_end - 1]
            trunc = ie + maxb > end_idx + 1
            if stage == 1:
                kind[j] = 4 if trunc else 5
                R[j] = w1 * s * math.log(tp1p / e) / sl + (1.0 - w1) * s * math.log(xpx[j] / e) / sl
            else:
                kind[j] = 4 if trunc else 3
                R[j] = s * math.log(xpx[j] / e) / sl
    return ent, epx, maker, ex, xpx, kind, R, hit1


def simulate_partial(D, rows, cfg, off, tp2=2.0, w1=0.5):
    """Like strategy_h1.simulate but with partial profit-taking: TP1 = cfg.tp_mult·b (volume w1), TP2 = tp2·b."""
    E = st._exec_arrays(D)
    t5 = E["t"]
    dec = rows.t_ns.to_numpy(np.int64) + st.BAR_MIN * st.NS_MIN
    start = np.searchsorted(t5, dec)
    end_idx = len(t5) - 1
    ok = (start <= end_idx) & (start < len(t5))
    ok[ok] &= (t5[start[ok]] - dec[ok]) <= cfg.max_entry_delay_min * st.NS_MIN
    S = rows[ok].copy()
    ent, epx, maker, ex, xpx, kind, R, hit1 = _sim_partial(
        E["o"], E["h"], E["l"], E["c"], start[ok].astype(np.int64), S.side.to_numpy(np.float64), S.b.to_numpy(np.float64),
        cfg.tp_mult, tp2, cfg.sl_mult, off, w1, cfg.max_hold_hours * 12, 1 if cfg.entry_mode == "limit_pullback" else 0,
        cfg.pullback_mult, max(1, cfg.pullback_minutes // 5), cfg.fill_bp, end_idx)
    S["entry_idx"], S["entry"], S["maker"], S["exit_idx"], S["exit"], S["kind"], S["R_gross"], S["tp1_hit"] = (
        ent, epx, maker, ex, xpx, kind, R, hit1)
    S = S[S.entry_idx >= 0].copy()
    S["sl_pct"] = cfg.sl_mult * S.b.to_numpy()
    fe = np.where(S.maker.to_numpy(), cfg.fee_maker, cfg.fee_taker)
    S["R"] = S.R_gross - (fe + cfg.fee_taker) / S.sl_pct
    S["entry_ns"], S["exit_ns"] = t5[S.entry_idx.to_numpy()], t5[S.exit_idx.to_numpy()]
    return S.sort_values("t_ns").reset_index(drop=True)


def unit_tests() -> list[tuple[str, bool]]:
    """Small scenarios on hand-built 5m candles (long, b = 1%, entry at the first candle's open = 100, TP1 ≈ 101.005, TP2 ≈ 102.02, SL ≈ 99.005)."""
    def run(cands, off, tp2=2.0, maxb=6):
        o, h, l, c = (np.array([x[i] for x in cands], np.float64) for i in range(4))
        r = _sim_partial(o, h, l, c, np.array([0], np.int64), np.array([1.0]), np.array([0.01]), 1.0, tp2, 1.0, off, 0.5,
                         maxb, 0, 0.05, 2, 0.0001, len(o) - 1)
        return int(r[5][0]), float(r[6][0]), int(r[3][0])
    A = (100, 101.5, 100.2, 101.1)                 # touches TP1, does not touch the stop level
    ok = []
    k, R, _ = run([A, (101.1, 102.5, 100.9, 102.4)], 0.0)
    ok.append(("TP1 then TP2 -> kind 1, R = 1.5", k == 1 and abs(R - 1.5) < 1e-9))
    k, R, _ = run([A, (101.1, 101.5, 99.8, 100.5)], 0.0)
    ok.append(("TP1 then back to breakeven -> kind 2, R = 0.5", k == 2 and abs(R - 0.5) < 1e-9))
    k, R, _ = run([(100, 101.2, 98.9, 99.0)], 0.0)
    ok.append(("first candle touches both SL and TP1 -> SL first, R = -1", k == -1 and abs(R + 1) < 0.02))
    k, R, _ = run([(100, 101.5, 99.9, 101.0)], 0.0)
    ok.append(("candle touches TP1 and also stop level 0 -> stopped in the same candle, R = 0.5", k == 2 and abs(R - 0.5) < 1e-9))
    k, R, _ = run([A, (99.5, 100.5, 99.4, 100.0)], 0.0)
    ok.append(("after TP1 opens below the stop level -> filled at the open", k == 2 and abs(R - (0.5 + 0.5 * math.log(0.995) / 0.01)) < 1e-9))
    k, R, ie = run([A, (101.1, 101.5, 100.6, 101.2), (101.2, 101.6, 100.7, 101.0)], 0.0, maxb=3)
    ok.append(("TP1 then timeout -> kind 5", k == 5 and ie == 2 and abs(R - (0.5 + 0.5 * math.log(1.01) / 0.01)) < 1e-9))
    k, R, _ = run([A, (101.1, 101.3, 98.9, 99.0)], -1.0)
    ok.append(("after TP1 keep SL -1b: touching -1b -> kind 2, R = 0.5 - 0.5", k == 2 and abs(R - (0.5 + 0.5 * math.log(math.exp(-0.01)) / 0.01)) < 1e-9))
    k, R, _ = run([A, (101.1, 102.5, 100.9, 102.4)], 0.0, tp2=1.0)
    ok.append(("tp2 = tp1 -> take full profit at TP1 (as in the base)", k == 1 and abs(R - 1.0) < 1e-9))
    return ok


def max_dd(R):
    cum = np.r_[0, np.cumsum(R)]
    return float((np.maximum.accumulate(cum) - cum).max())


def year_stats(T, a, b):
    X = T[(T.t_ns >= a) & (T.t_ns < b)]
    return X.groupby(pd.to_datetime(X.t_ns, utc=True).dt.year).R.agg(["mean", "count"])


def dev_score(T, a, b):
    g = year_stats(T, a, b)
    if g.empty:
        return -np.inf, False
    return float(0.5 * g["mean"].mean() + 0.5 * g["mean"].min()), bool((g["count"] >= MIN_PER_YEAR).all())


def period_stats(T, a, b):
    X = T[(T.t_ns >= a) & (T.t_ns < b)].sort_values("exit_ns")
    if X.empty:
        return {"trades": 0, "R/trade": np.nan, "total R": 0.0, "max DD R": 0.0, "win rate": np.nan}
    return {"trades": len(X), "R/trade": float(X.R.mean()), "total R": float(X.R.sum()),
            "max DD R": max_dd(X.R.to_numpy()), "win rate": float((X.R > 0).mean())}


def run_cell(D, cfg, rows, off):
    S = st.simulate(D, rows, cfg) if off is None else simulate_partial(D, rows, cfg, off)
    keep = st.select_trades(S, cfg.max_positions, cfg.min_gap_bars)
    T = S[keep].reset_index(drop=True)
    T = st.trades_table(T.drop(columns=[c for c in ("tp1_hit",) if c in T and off is None]))
    if off is not None:
        T["result"] = T.kind.map(KIND)
    return T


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
    ut = unit_tests()
    for name, ok in ut:
        say(("PASS   " if ok else "FAIL   ") + name)
    if not all(ok for _, ok in ut):
        raise SystemExit("unit tests failed")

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
        return pd.concat([rd, rt], ignore_index=True).sort_values("t_ns").reset_index(drop=True)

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

    # check: the base cell reproduces; the split simulation with tp2 = tp1 matches the base trade by trade
    S0 = st.simulate(D, ens_rows, cfg)
    S1 = simulate_partial(D, ens_rows, cfg, 0.0, tp2=cfg.tp_mult)
    same = (len(S0) == len(S1) and np.allclose(S0.R.to_numpy(), S1.R.to_numpy(), equal_nan=True)
            and np.array_equal(S0.exit_idx.to_numpy(), S1.exit_idx.to_numpy()))
    Tb = run_cell(D, cfg, ens_rows, None)
    m = (Tb.t_ns >= dev_end) & (Tb.t_ns < start_recent.value)
    dv = Tb[Tb.t_ns < dev_end]
    say(f"Check: tp2 = tp1 matches the base trade by trade: {same}; base dev {len(dv)} trades {dv.R.sum():.2f}R (571 / 119.69R); "
        f"test {int(m.sum())} trades {Tb.R[m].sum():.2f}R (376 / 80.45R)")
    if a.check_only:
        return
    dev_start = int(min(r.t_ns.min() for r in seed_rows.values()))
    end_all = int(ens_rows.t_ns.max()) + 1

    recs, pool = [], {}
    for name, off in CELLS.items():
        T_e = run_cell(D, cfg, ens_rows, off)
        T_s = {s: run_cell(D, cfg, r, off) for s, r in seed_rows.items()}
        sc = {s: dev_score(T, dev_start, dev_end) for s, T in T_s.items()}
        scE = dev_score(T_e, dev_start, dev_end)
        row = {"cell": name, "dev_score_seed_mean": float(np.mean([v[0] for v in sc.values()])),
               "dev_score_seed_worst": float(np.min([v[0] for v in sc.values()])),
               "dev_enough_trades": bool(scE[1] and all(v[1] for v in sc.values()))}
        for per, (x, y) in (("dev", (dev_start, dev_end)), ("test", (dev_end, start_recent.value))):
            ps = [period_stats(T, x, y) for T in T_s.values()]
            pe = period_stats(T_e, x, y)
            row.update({f"{per}_trades": pe["trades"], f"{per}_win": pe["win rate"], f"{per}_totalR": pe["total R"],
                        f"{per}_maxDD": pe["max DD R"], f"{per}_R/DD": pe["total R"] / max(pe["max DD R"], 1e-9),
                        f"{per}_R/trade_seedmean": float(np.mean([p["R/trade"] for p in ps])),
                        f"{per}_R/trade_seedworst": float(np.min([p["R/trade"] for p in ps]))})
        pr = period_stats(T_e, start_recent.value, end_all)
        row.update({"new_trades": pr["trades"], "new_totalR": pr["total R"]})
        recs.append(row)
        pool[name] = T_e
    G = pd.DataFrame(recs)
    G.to_csv(OUT / "grid.csv", index=False)

    base = G[G["cell"] == "base"].iloc[0]
    okc = G[G.dev_enough_trades]
    best = okc.loc[okc.dev_score_seed_mean.idxmax()]
    say("\n== DEV (used for selection). Score = 0.5·mean + 0.5·worst year of R/trade by year; mean / worst over 5 seeds")
    cols = ["cell", "dev_enough_trades", "dev_score_seed_mean", "dev_score_seed_worst", "dev_trades", "dev_win", "dev_R/trade_seedmean",
            "dev_R/trade_seedworst", "dev_totalR", "dev_maxDD", "dev_R/DD"]
    say(G[cols].round(3).to_string(index=False))
    say(f"\n== LOCKED CELL (selected on dev): {best['cell']}")
    say("\n== TEST 2025 -> 2026-10-08 (for observation only, NOT used for selection)")
    tc = ["cell", "test_trades", "test_win", "test_R/trade_seedmean", "test_R/trade_seedworst", "test_totalR", "test_maxDD",
          "test_R/DD", "new_trades", "new_totalR"]
    say(G[tc].round(3).to_string(index=False))
    for per in ("dev", "test"):
        d_mean = best[f"{per}_R/trade_seedmean"] - base[f"{per}_R/trade_seedmean"]
        d_worst = best[f"{per}_R/trade_seedworst"] - base[f"{per}_R/trade_seedworst"]
        say(f"\n{per.upper()}: locked cell vs base: mean-seed R/trade {base[f'{per}_R/trade_seedmean']:.3f} -> {best[f'{per}_R/trade_seedmean']:.3f} "
            f"({d_mean:+.3f}); worst seed {base[f'{per}_R/trade_seedworst']:.3f} -> {best[f'{per}_R/trade_seedworst']:.3f} ({d_worst:+.3f}); "
            f"total R {base[f'{per}_totalR']:.1f} -> {best[f'{per}_totalR']:.1f}; drawdown {base[f'{per}_maxDD']:.1f} -> {best[f'{per}_maxDD']:.1f}")
        if per == "test":
            ok = best["cell"] != "base" and d_mean > 0 and d_worst > 0
            say("CONCLUSION by the pre-set criterion (on test, locked cell): " + ("IMPROVED" if ok else "NOT improved (keep base)"))
    say(f"new period (42 trades): base {base.new_totalR:.1f}R | locked cell {best.new_totalR:.1f}R")

    say("\n== How trades ended (dev, ensemble): base | locked cell")
    for nm in ("base", best["cell"]):
        X = pool[nm][pool[nm].t_ns < dev_end]
        say(f"{nm}: " + ", ".join(f"{k} {v:.1%}" for k, v in X.result.value_counts(normalize=True).items()) +
            " | mean R per type: " + ", ".join(f"{k} {v:.2f}" for k, v in X.groupby('result').R.mean().items()))
    pool[best["cell"]].to_csv(OUT / "locked_trades.csv", index=False)
    yb, yl = year_stats(pool["base"], 0, end_all), year_stats(pool[best["cell"]], 0, end_all)
    say("\n== R/trade by year (ensemble): base | locked cell")
    say(pd.concat([yb.add_prefix("base_"), yl.add_prefix("locked_")], axis=1).round(3).to_string())
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

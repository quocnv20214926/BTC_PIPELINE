"""Trade execution experiment (signals unchanged, no retraining) for touch_direction_h1_v2.

Idea A - fill shorts at market in high volatility: trades (short, or both sides as a control) whose sigma_ratio is in the top
  X% of the previous 90 days -> enter at market on the next candle's open (taker fee) instead of a limit pullback. X in {20, 33, 50, 100}%.
Idea B - hold longer when the trend is strong: trades with side * trend_5d_z >= threshold -> hold at most 18h / 24h (instead of 8h),
  TP 1b / 1.5b / 2b, SL stays 1b. Threshold in {1.0, 1.5}.
A+B: combine the selected variant of A and of B.

Procedure:
  1. Select on dev 2022-2024: score = 0.5 * mean R/trade by year + 0.5 * worst year (as in lock_config), >= 150 trades / year.
     Only accept a "good improvement" variant: mean R/trade over 5 seeds higher than base AND worst seed not lower than the base's worst seed.
  2. Nested walk-forward by year: select on 2022 -> evaluate 2023; select on 2022-2023 -> evaluate 2024.
  3. Lock the variant, run ONCE on test 2025 -> 2026-10-08 (walk-forward) and 2026-10-08 -> end of data (live bundle).
Walk-forward predictions are read directly from the cache artifacts/1h_strategy_v2/folds (dev_*, test_* = XGBoost; lstm_* = LSTM; direction blended
0.5 / 0.5 as in walk_forward_blend). The script does NOT train and does NOT write the cache. Self-check: the base must reproduce dev/trades.csv and
backtest_trades.csv.

Run from the BTC_PIPELINE root:
    python experiments/exp_exec_variants.py --check-only    # reproduction check only (a few seconds)
    python experiments/exp_exec_variants.py
Output: artifacts/1h_strategy_v2/exp_exec_variants/{report.txt, dev_grid.csv, nested.csv, test.csv}
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import exp_common as cm
import strategy_h1 as st

OUT = cm.V2 / "exp_exec_variants"


# --------------------------------------------------------------------------- variants
def variants() -> dict[str, dict]:
    V = {"base": {}}
    for scope in ("short", "both"):
        for top in (0.2, 0.33, 0.5, 1.0):
            V[f"A_{scope}_top{int(top * 100)}"] = {"A": (scope, top)}
    for thr in (1.0, 1.5):
        for hold in (18, 24):
            for tp in (1.0, 1.5, 2.0):
                V[f"B_z{thr}_h{hold}_tp{tp}"] = {"B": (thr, hold, tp)}
    return V


# --------------------------------------------------------------------------- main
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

    # ---------------- reproduction check
    T0 = cm.run(D, cm.signal_rows(P_dev, cfg), feat, {}, cfg, dev_end)
    ref_dev = pd.read_csv(cm.V2 / "dev" / "trades.csv")
    say(f"Dev check: base {len(T0)} trades, total R {T0.R.sum():.2f} | dev/trades.csv {len(ref_dev)} trades, "
        f"total R {ref_dev.R.sum():.2f}")
    W = pd.read_csv(cm.V2 / "walkforward_signals.csv")
    start_recent = cm.validation_end()
    rows_t = cm.signal_rows(P_test, cfg)
    rows_t = rows_t[rows_t.t_ns < start_recent.value]
    Wi = W.set_index("t_ns")
    Pt = P_test[P_test.is_test & (P_test.t_ns < start_recent.value)]
    say(f"Test check: max |Δp_touch| {np.nanmax(np.abs(Pt.p_touch.to_numpy() - Wi.reindex(Pt.t_ns).p_touch.to_numpy())):.1e}, "
        f"max |Δp_up| {np.nanmax(np.abs(Pt.p_up.to_numpy() - Wi.reindex(Pt.t_ns).p_up.to_numpy())):.1e} versus "
        f"walkforward_signals; signals {len(rows_t)} (walk-forward {int(W.signal.sum())})")
    Tt0 = cm.run(D, rows_t, feat, {}, cfg)
    ref_t = pd.read_csv(cm.V2 / "backtest_trades.csv")
    say(f"Test check: base {len(Tt0)} trades, total R {Tt0.R.sum():.2f} | backtest_trades.csv {len(ref_t)} trades, "
        f"total R {ref_t.R.sum():.2f}")
    if a.check_only:
        say.save("report_check.txt")
        return

    # ---------------- dev: variant grid, ensemble + 5 seeds
    rows_dev = {"ens": cm.signal_rows(P_dev, cfg), **{s: cm.signal_rows(P_dev, cfg, s) for s in seeds}}

    def dev_row(name: str, var: dict) -> dict:
        T = cm.run(D, rows_dev["ens"], feat, var, cfg, dev_end)
        r = {"variant": name, "trades": len(T), "R_per_trade": float(T.R.mean()), "total_R": float(T.R.sum()),
             "win": float((T.R > 0).mean()), "maker": float(T.maker.mean()), "long": float((T.side > 0).mean()),
             **cm.year_R(T, cm.DEV_YEARS)}
        r["score"], r["valid"] = cm.score(r, cm.DEV_YEARS, cfg.select_weight_worst, cfg.min_trades_per_year)
        r.update(cm.seed_stats(cm.run(D, rows_dev[s], feat, var, cfg, dev_end).R.mean() for s in seeds))
        return r

    V = variants()
    G = pd.DataFrame([dev_row(name, var) for name, var in V.items()])
    base = G.iloc[0]
    G["good"] = cm.mark_good(G, "base")
    picks = {}
    for idea in ("A", "B"):
        C = G[G.variant.str.startswith(idea + "_") & G.good]
        picks[idea] = C.sort_values("score", ascending=False).variant.iloc[0] if len(C) else None
    if picks["A"] and picks["B"]:
        V["A+B"] = {**V[picks["A"]], **V[picks["B"]]}
        r = dev_row("A+B", V["A+B"])
        r["good"] = bool(r["valid"] and r["seed_mean"] > base.seed_mean and r["seed_min"] >= base.seed_min)
        G = pd.concat([G, pd.DataFrame([r])], ignore_index=True)
        picks["A+B"] = "A+B" if r["good"] else None
    G.to_csv(OUT / "dev_grid.csv", index=False)
    say(f"\n== Dev 2022-2024 ({len(G)} variants; 'good' = valid, seed mean > base, worst seed >= base)")
    say(G.round(4).to_string(index=False))
    say(f"\nPicks: A = {picks['A']}, B = {picks['B']}, A+B = {picks.get('A+B')}")

    # ---------------- nested walk-forward by year
    nest = []
    for idea in ("A", "B"):
        C = G[G.variant.str.startswith(idea + "_")]
        for sel_years, ev in (((2022,), 2023), ((2022, 2023), 2024)):
            sc = [cm.score(r, sel_years, cfg.select_weight_worst, cfg.min_trades_per_year) for r in C.to_dict("records")]
            ok = [i for i, (s, v) in enumerate(sc) if v]
            if not ok:
                continue
            i = max(ok, key=lambda k: sc[k][0])
            pick = C.iloc[i]
            nest.append({"idea": idea, "selected on": "-".join(map(str, sel_years)), "variant": pick.variant,
                         "validation year": ev, "R/trade variant": pick[f"R_{ev}"], "R/trade base": base[f"R_{ev}"],
                         "diff": pick[f"R_{ev}"] - base[f"R_{ev}"]})
    N = pd.DataFrame(nest)
    N.to_csv(OUT / "nested.csv", index=False)
    say("\n== Nested walk-forward by year (select on earlier years, evaluate the next year)")
    say(N.round(4).to_string(index=False) if len(N) else "(none)")

    # ---------------- test: run ONCE for the base and the locked variants
    final = ["base"] + [v for v in (picks["A"], picks["B"], picks.get("A+B")) if v]
    Sn = cm.new_period(D, cfg, start_recent)[0]
    rows_all = pd.concat([rows_t[["t_ns", "b", "side", "sample"]], Sn[["t_ns", "b", "side", "sample"]]], ignore_index=True)
    res = []
    for name in final:
        T = cm.run(D, rows_all, feat, V[name], cfg)
        for per, m in (("2025 -> 2026-10-08", T.t_ns < start_recent.value), ("2026-10-08 -> end", T.t_ns >= start_recent.value),
                       ("both", np.ones(len(T), bool))):
            X = T[m].reset_index(drop=True)
            s = st.summarize(X, st.equity_curve(X, cfg.risk_per_trade)) if len(X) else {"trades": 0}
            res.append({"variant": name, "phase": per, "trades": s.get("trades"), "win rate": s.get("win_rate"),
                        "R/trade": s.get("R_per_trade"), "total R": s.get("total_R"), "max DD R": s.get("max_dd_R"),
                        "equity x": s.get("equity_multiple"), "long": s.get("long_share")})
    TS = pd.DataFrame(res)
    TS.to_csv(OUT / "test.csv", index=False)
    say("\n== Test (run once with the locked variant)")
    say(TS.round(3).to_string(index=False))
    say.save()
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

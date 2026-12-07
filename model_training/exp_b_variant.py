"""Compare V0 (production, b = clip(σ_EWM168·√8, 1%, 5%)) with a variant of b (everything else unchanged):
  v3: fast σ, vol_span 48 hours (dev run on 2026-11-29: no improvement)
  v1: b_mult 1.25 and b floor 1.25% (b = clip(1.25·σ_EWM168·√8, 1.25%, 5%))  (dev run: no improvement)
  h270 / h180: time_decay_halflife_days 270 / 180 (base 540): training sample weights of the touch model (XGB + NN) favour more recent data

Design (approved 2026-11-29): TP = SL = b (labels and trades use the same b). The variant retrains the whole walk-forward (touch XGB, direction XGB + LSTM,
5 seeds) with vol_span = 48 -> both b AND the σ-normalised features change (i.e. "σ keeps up when volatility rises").
Trading parameters stay as in V0's locked version (touch_top 0.2, dir_top 0.1, pullback limit, 5 trades, 1h apart, 9h hold); thresholds are rolling
percentiles so they adapt automatically. Each variant caches in its own directory (V0's cache is untouched).
Phases: --phase dev (train + compare on dev 2022-2024, 2025+ untouched) then --phase test (train 2025Q1 -> 2026Q3,
evaluate through 2026-09-30; both variants are cut there to share the same window and avoid the missing positioning data of 2026Q4).
Criterion (updated 2026-11-29, by total R / drawdown / R/drawdown): the variant IMPROVES when, on dev (and then on test), the mean R/drawdown over 5 seeds increases
AND the R/drawdown of the worst seed increases AND the mean total R does not decrease, every dev year >= 70 trades. (R/drawdown up but total R down = TRADE-OFF, reported separately.)
Dev score (for reference only) = 0.5·mean + 0.5·worst year of the per-year R/trade.

    python model_training/exp_b_variant.py --variant h270 --check-only   # (v3, v1, h270, h180)
    python model_training/exp_b_variant.py --variant v1 --phase dev     # train dev (slow) + compare dev
    python model_training/exp_b_variant.py --variant v1 --phase test    # run only after reviewing dev; train test + compare dev + test
Safe to rerun (already-trained folds are read from cache). Result: <variant directory>/compare/report_<phase>.txt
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
VARIANTS = {"v3": {"dir": "artifacts/1h_strategy_v2_vol48", "cfg": {"vol_span": 48}},
            "v1": {"dir": "artifacts/1h_strategy_v2_b125", "cfg": {"b_mult": 1.25, "min_barrier": 0.0125}},
            "h270": {"dir": "artifacts/1h_strategy_v2_h270", "cfg": {"time_decay_halflife_days": 270.0}},
            "h180": {"dir": "artifacts/1h_strategy_v2_h180", "cfg": {"time_decay_halflife_days": 180.0}}}
EVAL_END = "2026-10-01"
MIN_PER_YEAR = 70


def max_dd(R):
    cum = np.r_[0, np.cumsum(R)]
    return float((np.maximum.accumulate(cum) - cum).max())


def run_trades(D, cfg, Pd, Pt, dev_end, end_ns, suffix):
    parts = []
    rd = ev.signal_rows(Pd, cfg, suffix)
    parts.append(rd[rd.t_ns < dev_end])
    if Pt is not None:
        rt = ev.signal_rows(Pt, cfg, suffix)
        parts.append(rt[(rt.t_ns >= dev_end) & (rt.t_ns < end_ns)])
    rows = pd.concat(parts).sort_values("t_ns").reset_index(drop=True)
    S = st.simulate(D, rows, cfg)
    return st.trades_table(S[st.select_trades(S, cfg.max_positions, cfg.min_gap_bars)].reset_index(drop=True))


def year_table(T, a, b):
    X = T[(T.t_ns >= a) & (T.t_ns < b)]
    return X.groupby(pd.to_datetime(X.t_ns, utc=True).dt.year).R.agg(["mean", "count"])


def summarize_period(T, a, b):
    X = T[(T.t_ns >= a) & (T.t_ns < b)].sort_values("exit_ns")
    g = year_table(T, a, b)
    score = float(0.5 * g["mean"].mean() + 0.5 * g["mean"].min()) if len(g) else np.nan
    ok = bool((g["count"] >= MIN_PER_YEAR).all()) if len(g) else False
    dd = max_dd(X.R.to_numpy()) if len(X) else 0.0
    return {"trades": len(X), "R/DD": float(X.R.sum() / max(dd, 1e-9)) if len(X) else np.nan, "win rate": float((X.R > 0).mean()) if len(X) else np.nan,
            "R/trade": float(X.R.mean()) if len(X) else np.nan, "total R": float(X.R.sum()),
            "max DD R": dd, "score": score, "enough trades/yr": ok}


def auc_table(P, D):
    from sklearn.metrics import roc_auc_score
    T = P[P.is_test].copy()
    T["year"] = pd.to_datetime(T.t_ns, utc=True).dt.year
    out = []
    for y, g in T.groupby("year"):
        ok = (g.y_touch == 1) & (g["first"] != 0)
        out.append({"year": y, "samples": len(g), "b mean %": g.b.mean() * 100, "b median %": g.b.median() * 100,
                    "b floor 1%": float((g.b <= 0.0100001).mean()), "touch rate": g.y_touch.mean(),
                    "AUC touch": roc_auc_score(g.y_touch, g.p_touch) if g.y_touch.nunique() == 2 else np.nan,
                    "AUC direction": roc_auc_score(g["first"][ok] == 1, g.p_up[ok]) if ok.sum() > 50 else np.nan})
    return pd.DataFrame(out).set_index("year")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=tuple(VARIANTS), default="v3")
    ap.add_argument("--phase", choices=("dev", "test"), default="dev")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="variant := V0 (checks the comparison path, no training)")
    a = ap.parse_args()
    os.chdir(ROOT)
    VN = a.variant.upper()
    V3_DIR = VARIANTS[a.variant]["dir"]
    OUT = ROOT / V3_DIR / "compare"
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        lines.append(s)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    cfg0 = st.load_locked(str(V2 / "config_locked.json"))
    cfg0 = dataclasses.replace(cfg0, last_test_quarter="2026Q3")
    cfg3 = dataclasses.replace(cfg0, output_dir=V3_DIR, **VARIANTS[a.variant]["cfg"])
    if a.selftest:
        cfg3 = cfg0
    dev_end, end_ns = st._ns(cfg0.dev_end), st._ns(EVAL_END)
    say(f"V0: vol_span {cfg0.vol_span}, b_mult {cfg0.b_mult}, b floor {cfg0.min_barrier}, half-life {cfg0.time_decay_halflife_days:g}d; {VN}: vol_span {cfg3.vol_span}, b_mult {cfg3.b_mult}, b floor {cfg3.min_barrier}, half-life {cfg3.time_decay_halflife_days:g}d, output {cfg3.output_dir}")
    D0 = st.build(cfg0, log=say)
    D3 = D0 if a.selftest else st.build(cfg3, log=say)
    assert np.array_equal(D0.ds.timestamp_ns, D3.ds.timestamp_ns), "V0 and the variant must have the same sample set"
    say(f"Same {len(D0.ds.timestamp_ns):,} samples. Overall mean b: V0 {D0.ds.barrier_pct.mean() * 100:.2f}% | {VN} {D3.ds.barrier_pct.mean() * 100:.2f}%")

    P0d = ev.load_P(D0, cfg0, "dev", say)
    P0t = ev.load_P(D0, cfg0, "test", say) if a.phase == "test" or a.check_only else None
    T0 = run_trades(D0, cfg0, P0d, P0t, dev_end, end_ns, "")
    d0 = summarize_period(T0, 0, dev_end)
    say(f"V0 (from cache) dev: {d0['trades']} trades, {d0['total R']:.2f}R (expected 571 trades, 119.69R)")
    if a.check_only:
        ok = (d0["trades"], round(d0["total R"], 2)) == (571, 119.69)
        say("V0 dev reproduction check:", "PASS" if ok else "MISMATCH")
        for ph in ("dev", "test"):
            n = len(list((ROOT / V3_DIR / "folds").glob(f"*{ph}_*.npz"))) if (ROOT / V3_DIR / "folds").exists() else 0
            say(f"Cache {VN} {ph}: {n} files (xgb + lstm x quarter x seed)")
        nq = {p: len(st.quarters(cfg3, p, D3)) for p in ("dev", "test")}
        say(f"Quarters to train: dev {nq['dev']}, test {nq['test']} (per quarter: {len(cfg3.seeds)} seeds x (XGB touch+direction, LSTM direction))")
        return

    # train V3 (read the cache if present)
    if not a.selftest:
        for ph in ("dev", "test") if a.phase == "test" else ("dev",):
            say(f"\n== Train {VN} phase {ph}")
            st.walk_forward_blend(D3, cfg3, ph, log=say)
    P3d = ev.load_P(D3, cfg3, "dev", say)
    P3t = ev.load_P(D3, cfg3, "test", say) if a.phase == "test" else None

    say("\n== b and AUC by year (ensemble, test candles of each quarter)")
    for name, D, P in (("V0", D0, P0d), (VN, D3, P3d)):
        say(f"\n-- {name} dev")
        say(auc_table(P, D).round(3).to_string())
    if a.phase == "test":
        for name, D, P in (("V0", D0, P0t), (VN, D3, P3t)):
            Pv = P[P.t_ns < end_ns]
            say(f"\n-- {name} test (until {EVAL_END})")
            say(auc_table(Pv, D).round(3).to_string())

    periods = {"dev": (0, dev_end)}
    if a.phase == "test":
        periods["test"] = (dev_end, end_ns)
    res, trades = [], {}
    for name, D, cfg, Pd, Pt in (("V0", D0, cfg0, P0d, P0t), (VN, D3, cfg3, P3d, P3t)):
        for tag, suf in [("ens", "")] + [(f"s{s}", f"_s{s}") for s in cfg.seeds]:
            T = run_trades(D, cfg, Pd, Pt, dev_end, end_ns, suf)
            trades[(name, tag)] = T
            for per, (x, y) in periods.items():
                res.append({"variant": name, "run": tag, "phase": per, **summarize_period(T, x, y)})
    R = pd.DataFrame(res)
    R.to_csv(OUT / f"seeds_{a.phase}.csv", index=False)
    for name in ("V0", VN):
        trades[(name, "ens")].to_csv(OUT / f"trades_{name}_{a.phase}.csv", index=False)

    verdict = {}
    for per in periods:
        say(f"\n== {per.upper()}: per seed")
        X = R[R["phase"] == per]
        say(X.drop(columns="phase").round(3).to_string(index=False))
        S = X[X.run != "ens"].groupby("variant").agg(**{"R/trade seed mean": ("R/trade", "mean"), "R/trade worst seed": ("R/trade", "min"),
                                                         "R/DD seed mean": ("R/DD", "mean"), "R/DD worst seed": ("R/DD", "min"),
                                                         "score seed mean": ("score", "mean"), "total R mean": ("total R", "mean"),
                                                         "max DD mean": ("max DD R", "mean"), "enough trades (all seeds)": ("enough trades/yr", "all")})
        say(f"\n-- {per.upper()}: summary over 5 seeds")
        say(S.round(3).to_string())
        v0, v3 = S.loc["V0"], S.loc[VN]
        up = bool(v3["R/DD seed mean"] > v0["R/DD seed mean"] and v3["R/DD worst seed"] > v0["R/DD worst seed"])
        tot = bool(v3["total R mean"] >= v0["total R mean"])
        enough = bool(v3["enough trades (all seeds)"]) if per == "dev" else True
        verdict[per] = up and tot and enough
        lab = "IMPROVED" if verdict[per] else ("TRADE-OFF (R/DD up, total R down)" if up and enough else "NOT improved")
        say(f"{per.upper()}: R/DD seed mean {v0['R/DD seed mean']:.2f} -> {v3['R/DD seed mean']:.2f}; worst seed {v0['R/DD worst seed']:.2f} -> {v3['R/DD worst seed']:.2f}; "
            f"mean total R {v0['total R mean']:.1f} -> {v3['total R mean']:.1f}; mean drawdown {v0['max DD mean']:.1f} -> {v3['max DD mean']:.1f}; "
            f"R/trade {v0['R/trade seed mean']:.3f} -> {v3['R/trade seed mean']:.3f}; enough >= {MIN_PER_YEAR} trades/year: {enough} => {lab}")
        y0, y3 = year_table(trades[("V0", "ens")], *periods[per]), year_table(trades[(VN, "ens")], *periods[per])
        say(pd.concat([y0.add_prefix("V0_"), y3.add_prefix(f"{VN}_")], axis=1).round(3).to_string())
    if a.phase == "dev":
        say(f"\nNext: if {VN} IMPROVES on dev, run --phase test (confirmation); otherwise stop, there is no need to look at test.")
    else:
        say("\nCONCLUSION by the pre-set criterion: " + (f"{VN} IMPROVES on both dev and test" if all(verdict.values()) else f"{VN} does NOT fully qualify"))
    (OUT / f"report_{a.phase}.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

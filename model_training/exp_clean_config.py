"""Deflated Sharpe of the dev-leading direction blend (z-scored XGB + LSTM + TabM, 1/3 each) next to the deployed blend,
and PBO after adding all 12 blends of exp_direction_blend to the trial universe of exp_overfit. Cached folds only.
The blending code is that of exp_direction_blend.ipynb; the run stops if it does not reproduce blend_results.csv.
    python model_training/exp_clean_config.py
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import exp_exec_variants as ex  # noqa: E402
import exp_overfit as ov  # noqa: E402
import strategy_h1 as st  # noqa: E402

OUT = ex.V2 / "exp_clean_config"
CLEAN, DEPLOYED = "z | XGB + LSTM + TabM (1/3)", "raw | XGB 0.50 + LSTM 0.50"
DEV_WEEKS = ("2022-01-03", "2024-12-29")


def zscore(P: pd.DataFrame, col: str, days: int = 90, min_hours: int = 24) -> np.ndarray:
    """d / std(d over the candles [t - days, t) of the same fold): past only; not enough history -> 0."""
    d = P[col].to_numpy(np.float64) - 0.5
    out = np.zeros(len(P))
    for _, idx in P.groupby("fold", sort=False).indices.items():
        s = pd.Series(d[idx], index=pd.to_datetime(P.t_ns.to_numpy()[idx], utc=True))
        sd = s.rolling(f"{days}D", min_periods=min_hours).std().shift(1)
        z = (s / sd).to_numpy()
        out[idx] = np.where(np.isfinite(z), z, 0.0)
    return out


def blend(P: dict, weights: dict, mode: str, suffixes: list) -> pd.DataFrame:
    Q = P["xgb"].copy()
    for suf in suffixes:
        if mode == "raw":
            Q[f"p_up{suf}"] = 0.5 + sum(w * (P[k][f"p_up{suf}"].to_numpy(np.float64) - 0.5) for k, w in weights.items())
        else:
            Q[f"p_up{suf}"] = 0.5 + 0.1 * sum(w * zscore(P[k], f"p_up{suf}") for k, w in weights.items())
    return Q


def variants() -> dict:
    V = {}
    for mode in ("raw", "z"):
        for w in (1.0, 0.75, 0.5, 0.25, 0.0):
            V[f"{mode} | XGB {w:.2f} + LSTM {1 - w:.2f}"] = ({"xgb": w, "lstm": 1 - w}, mode)
        V[f"{mode} | XGB + LSTM + TabM (1/3)"] = ({"xgb": 1 / 3, "lstm": 1 / 3, "tabm": 1 / 3}, mode)
    return V


def load_models(D, cfg, phase: str, say) -> dict:
    """One prediction table per direction model, all cut to the same hours. The caches of the last (partial) quarter were
    made on different days, so each fold is cut to the shortest one; the dropped hours lie after the end of the test."""
    xgb = ex.load_P(D, replace(cfg, direction_blend={"xgb": 1.0}), phase, lambda *a: None)
    parts, keep = {"lstm": [], "tabm": []}, []
    for q, F in xgb.groupby("fold", sort=False):
        z = {k: [np.load(Path(cfg.output_dir) / "folds" / f"{k}_{phase}_{q}_s{s}.npz")["p_up"].astype(np.float64)
                 for s in cfg.seeds] for k in parts}
        n = min([len(F)] + [len(a) for k in z for a in z[k]])
        if n < len(F):
            say(f"  {phase} {q}: shortest cache has {n} of {len(F)} hours, all models cut to that")
        keep.append(F.iloc[:n])
        for k in parts:
            G = F.iloc[:n].copy()
            for s, a in zip(cfg.seeds, z[k]):
                G[f"p_up_s{s}"] = a[:n].astype(np.float32)
            G["p_up"] = np.mean([a[:n] for a in z[k]], axis=0).astype(np.float32)
            parts[k].append(G)
    return {"xgb": pd.concat(keep, ignore_index=True), **{k: pd.concat(v, ignore_index=True) for k, v in parts.items()}}


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say)
    feat = ex.feature_table(D)
    dev_end = st._ns(cfg.dev_end)
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    cut = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    quiet = lambda *a: None  # noqa: E731
    suffixes = [""] + [f"_s{s}" for s in cfg.seeds]
    P = {ph: load_models(D, cfg, ph, say) for ph in ("dev", "test")}

    def trades(name, ph, suf=""):
        w, mode = variants()[name]
        rows = ex.signal_rows(blend(P[ph], w, mode, suffixes), cfg, suf)
        if ph == "test":
            rows = rows[rows.t_ns < cut.value]
        return ex.run(D, rows, feat, {}, cfg, dev_end if ph == "dev" else None)

    # ------------------------------------------------------------ 12 blends, checked against the saved table
    saved = pd.read_csv(ex.V2 / "exp_direction_blend" / "blend_results.csv").set_index("name")
    T = {}
    for name in variants():
        for ph in ("dev", "test"):
            T[(name, ph)] = X = trades(name, ph)
            n, r = int(saved.loc[name, f"{ph}_trades"]), float(saved.loc[name, f"{ph}_R"])
            if len(X) != n or abs(X.R.mean() - r) > 1e-3:
                raise SystemExit(f"{name} {ph}: {len(X)} trades {X.R.mean():.4f}, saved {n} {r:.4f}")
    say("All 12 blends reproduce exp_direction_blend/blend_results.csv (trades and R per trade).")

    # ------------------------------------------------------------ trial universes
    base = ov.build_trials(D, feat, cfg, ex.load_P(D, cfg, "dev", quiet), dev_end, False, say)
    extended = {**base, **{f"blend12|{n}": T[(n, "dev")] for n in variants()}}

    def universe(trials):
        M, info = ov.weekly_matrix(trials, *DEV_WEEKS)
        sd = M.std(ddof=1)
        M, info = M.loc[:, sd > 0], info.loc[sd[sd > 0].index]
        dup = M.T.duplicated(keep="first").to_numpy()
        Mu, info = M.loc[:, ~dup], info.loc[M.columns[~dup]].copy()
        info["valid"] = info.min_trades_year >= cfg.min_trades_per_year
        info["weekly_SR"] = ov.sharpe(Mu.to_numpy())
        return Mu, info

    U = {"original": universe(base), "with 12 blends": universe(extended)}
    pbo = []
    for lab, (M, info) in U.items():
        for sub, cols in (("all", M.columns), ("valid", M.columns[info.valid.to_numpy()]),
                          ("grid only", [c for c in M.columns if c.startswith("grid|")])):
            r = ov.cscv(M[list(cols)].to_numpy(), 12)
            pbo.append({"universe": lab, "subset": sub, **{k: r[k] for k in (
                "trials", "PBO", "IS_best_SR_mean", "OOS_of_IS_best_SR_mean", "OOS_median_trial_SR", "P_OOS_loss")}})
    PB = pd.DataFrame(pbo)
    PB.to_csv(OUT / "pbo.csv", index=False)
    say("\n== PBO (CSCV, 12 blocks)")
    say(PB.round(3).to_string(index=False))
    saved_pbo = pd.read_csv(ex.V2 / "exp_overfit" / "pbo.csv").PBO.iloc[0]
    assert abs(PB.PBO.iloc[0] - saved_pbo) < 0.002, "the PBO of exp_overfit was not reproduced"

    # ------------------------------------------------------------ DSR of both blends, in the extended universe
    M, info = U["with 12 blends"]
    var_sr, n_eff, N = float(np.var(info.weekly_SR, ddof=1)), ov.effective_n(M.to_numpy()), M.shape[1]
    say(f"\nExtended universe: {N} unique trials, Var[SR] {var_sr:.5f}, N_eff {n_eff:.1f}, "
        f"weekly SR range {info.weekly_SR.min():.3f} .. {info.weekly_SR.max():.3f}, median {info.weekly_SR.median():.3f}")
    rows = []
    for label, name in (("dev-leading (clean)", CLEAN), ("deployed", DEPLOYED)):
        for ph, span, Ns in (("dev", DEV_WEEKS, {"N_eff": n_eff, "unique trials": N, "250": 250, "500": 500, "1000": 1000}),
                             ("test", ("2025-01-06", str((cut - pd.Timedelta(hours=1)).date())), {"40": 40, "100": 100})):
            r = ov.weekly_matrix({"x": T[(name, ph)]}, *span)[0]["x"].to_numpy()
            sr, n = float(r.mean() / r.std(ddof=1)), len(r)
            sk, ku = ov.moments(r)
            for lab, k in Ns.items():
                s0 = ov.expected_max_sr(var_sr, k)
                rows.append({"config": label, "phase": ph, "N": lab, "N_value": round(float(k), 1), "weeks": n, "weekly_SR": sr,
                             "annualised_SR": sr * sqrt(52), "skew": sk, "kurtosis": ku, "SR0": s0,
                             "DSR": ov.psr(sr, s0, n, sk, ku), "DSR_if_normal": ov.psr(sr, s0, n, 0.0, 3.0),
                             "PSR0": ov.psr(sr, 0.0, n, sk, ku)})
        print(f"  {label}: done")
    DS = pd.DataFrame(rows)
    DS.to_csv(OUT / "dsr.csv", index=False)
    say("\n== DSR")
    say(DS.round(4).to_string(index=False))
    for label, name in (("dev-leading (clean)", CLEAN), ("deployed", DEPLOYED)):
        sr = float(ov.sharpe(ov.weekly_matrix({"x": T[(name, "dev")]}, *DEV_WEEKS)[0].to_numpy())[0])
        say(f"{label}: dev weekly SR {sr:.3f} is above {float((info.weekly_SR < sr).mean()) * 100:.0f}% of the {N} trials")
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

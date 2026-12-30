"""Reduce the score drift behind the long/short one-sidedness: raw-level positioning features -> long-window z-scores.
Diagnosis: in the XGB direction model the raw levels (long/short ratios, premium, funding) explain most of the month-to-month
drift of the score, which the 90-day rolling thresholds cannot follow.
Variants (everything else as locked: touch, XGB + LSTM blend, thresholds, execution):
  Z30 / Z90 : d_funding, p_top_acct_ls, p_top_pos_ls, p_acct_ls, p_prem, p_prem_24 replaced by their rolling z-score over the
              previous 30 / 90 days (past and current value only). d_funding_z is already a z-score and is kept.
Selection on dev 2022-2024 only (ensemble + 5 seeds), same rule as exp_side_balance: 'good' = valid (>= 150 trades/year),
seed-mean R/trade >= 90% of base, ensemble R/DD >= 85% of base, fewer one-sided 44-day windows than base.
Test 2025 -> 2026-10-08 run once, both variants reported. The test period has been looked at before (the diagnosis used it).
Own fold cache in artifacts/1h_strategy_v2/exp_side_drift/folds (resumable); the production cache is only read.
    python model_training/exp_side_drift.py [--smoke]
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import nn_models  # noqa: E402
import strategy_h1 as st  # noqa: E402
import exp_exec_variants as ex  # noqa: E402
import exp_side_balance as sb  # noqa: E402

OUT = ex.V2 / "exp_side_drift"
LEVELS = ("d_funding", "p_top_acct_ls", "p_top_pos_ls", "p_acct_ls", "p_prem", "p_prem_24")
VARIANTS = {"Z30": 30, "Z90": 90}


def zscore_data(D, days: int):
    """Copy of D with the LEVELS columns replaced by rolling z-scores (time window, needs >= half of its hours)."""
    X = D.xd.copy()
    idx = pd.DatetimeIndex(pd.to_datetime(D.ds.timestamp_ns, utc=True))
    for n in LEVELS:
        j = D.dir_names.index(n)
        x = pd.Series(D.xd[:, j].astype(np.float64), index=idx)
        r = x.rolling(f"{days}D", min_periods=days * 12)
        z = (x - r.mean()) / r.std()
        X[:, j] = z.replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    names = tuple(f"{n}_z{days}d" if n in LEVELS else n for n in D.dir_names)
    return replace(D, xd=X, dir_names=names)


def fold_scores(D, cfg, sp: dict, sample: np.ndarray, seed: int, path: Path) -> dict:
    """p_up of XGB and LSTM on the hours `sample`, trained on the fold sp."""
    if path.exists():
        z = np.load(path)
        if np.array_equal(z["sample"], sample):
            return {"xgb": z["xgb"], "lstm": z["lstm"]}
    m, best = st.fit_direction(D, sp, cfg, seed)
    a = st.direction_score(m, best, D.xd[sample]).astype(np.float32)
    c2 = replace(cfg, model_kind="lstm")
    b = nn_models.scores(nn_models.fit_direction_nn(D, sp, c2, seed).predict_proba(sample))[0].astype(np.float32)
    np.savez_compressed(path, sample=sample, xgb=a, lstm=b)
    return {"xgb": a, "lstm": b}


def variant_P(D, cfg, base: pd.DataFrame, phase: str, name: str, say) -> pd.DataFrame:
    """base predictions with p_up (ensemble + per seed) replaced by the blend of the retrained direction models."""
    P = base.copy()
    t0 = time.time()
    for q, F in base.groupby("fold", sort=False):
        sp = st.fold_split(D, pd.Period(q, "Q"), cfg)
        sample = F["sample"].to_numpy()
        ups = []
        for s in cfg.seeds:
            r = fold_scores(D, cfg, sp, sample, s, OUT / "folds" / f"{name}_{phase}_{q}_s{s}.npz")
            u = 0.5 + sum(w * (r[k].astype(np.float64) - 0.5) for k, w in cfg.direction_blend.items())
            P.loc[F.index, f"p_up_s{s}"] = u.astype(np.float32)
            ups.append(u)
        P.loc[F.index, "p_up"] = np.mean(ups, axis=0).astype(np.float32)
        say(f"  {name} {phase} {q} done ({time.time() - t0:.0f}s)")
    return P


def score_stats(D, P: pd.DataFrame) -> dict:
    """Mean per-quarter AUC of the first touch, Spearman correlation of p_up with the past 3-day return."""
    from sklearn.metrics import roc_auc_score
    T = P[P.is_test]
    ok = T[(T.y_touch == 1) & (T["first"] != 0)]
    auc = np.mean([roc_auc_score(g["first"] > 0, g.p_up) for _, g in ok.groupby("fold")])
    t = np.asarray(D.ds.timestamp_ns, np.int64)
    lc = np.log(np.asarray(D.ds.close, np.float64))
    r3 = (lc - lc[np.searchsorted(t, t - 3 * st.NS_DAY)])[T["sample"].to_numpy()]
    return {"AUC first-touch": float(auc),
            "corr ret3d": float(T.p_up.astype(float).corr(pd.Series(r3, index=T.index), method="spearman"))}


def main():
    os.chdir(ROOT)
    (OUT / "folds").mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say)
    feat = ex.feature_table(D)
    data = {nm: zscore_data(D, d) for nm, d in VARIANTS.items()}
    base = {ph: ex.load_P(D, cfg, ph, say) for ph in ("dev", "test")}

    if "--smoke" in sys.argv:
        q, F = next(iter(base["test"].groupby("fold", sort=False)))
        t0 = time.time()
        fold_scores(data["Z30"], cfg, st.fold_split(D, pd.Period(q, "Q"), cfg), F["sample"].to_numpy(), cfg.seeds[0],
                    OUT / "folds" / f"Z30_test_{q}_s{cfg.seeds[0]}.npz")
        say(f"one fold-seed ({q}): {time.time() - t0:.0f}s")
        return

    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    test_end = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    seeds = [f"_s{s}" for s in cfg.seeds]
    names = ["base", *VARIANTS]
    key = (float(cfg.touch_top), float(cfg.dir_top))
    tables = {}
    for ph, years, end_ns, cut in (("dev", ex.DEV_YEARS, st._ns(cfg.dev_end), lambda R: R),
                                   ("test", (2025, 2026), None, lambda R: R[R.t_ns < test_end.value])):
        P = {"base": base[ph], **{nm: variant_P(data[nm], cfg, base[ph], ph, nm, say) for nm in VARIANTS}}
        sets = {s: {} for s in ("", *seeds)}
        for nm in names:
            for s in sets:
                S = st.make_signals(P[nm], cfg, suffix=s)
                sets[s][nm] = S["rows"][S[key]].copy()
        G = sb.evaluate(D, feat, cfg, sets, names, years, end_ns, cut)
        extra = pd.DataFrame([score_stats(D, P[nm]) for nm in names])
        G = pd.concat([G.reset_index(drop=True), extra], axis=1)
        if ph == "dev":
            b0 = G.iloc[0]
            say(f"base dev: {int(b0.trades)} trades, {b0.total_R:.2f} R (expected 575 / 115.23)")
            G["valid"] = [ex.score(r, years, cfg.select_weight_worst, cfg.min_trades_per_year)[1] for _, r in G.iterrows()]
            G["good"] = ((G.variant != "base") & G.valid & (G.seed_mean >= 0.9 * b0.seed_mean)
                         & (G["R/DD"] >= 0.85 * b0["R/DD"]) & (G["one-sided windows"] < b0["one-sided windows"]))
            good = G[G.good]
            pick = (good.sort_values(["one-sided windows", "seed_min"], ascending=[True, False]).iloc[0].variant
                    if len(good) else "base")
        G.to_csv(OUT / f"{ph}.csv", index=False)
        tables[ph] = G
        say(f"\n== {ph}")
        say(G.round(3).to_string(index=False))
        if ph == "dev":
            say(f"\nLocked on dev: {pick}" + ("" if len(good) else " (no variant met the dev criteria -> keep base)"))
        (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

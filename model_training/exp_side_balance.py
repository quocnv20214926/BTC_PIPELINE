"""Reduce regime-driven one-sidedness of the signals (long/short balance). The base configuration is kept as the reference.
Variants (touch top 20%, dir top 10% unchanged):
  W60 / W45 / W30 : direction-threshold window of 60 / 45 / 30 days instead of 90 (cfg.dir_window_days)
  DM              : demeaned direction score: p_up' = p_up - median(p_up over the touch-passed candles of the previous 30 days) + 0.5,
                    then the usual 90-day per-side thresholds on p_up'
  CAP65 / CAP75   : after the usual gates, drop a signal if more than 65% / 75% of the last 20 kept signals have the same side
                    (needs >= 10 kept signals in history)
Selection on dev 2022-2024 only (ensemble + 5 seeds); test 2025 -> 2026-10-08 run once, all variants reported.
'good' (dev) = >= 150 trades/year, seed-mean R/trade >= 90% of base, ensemble R/DD >= 85% of base, and fewer one-sided 44-day windows than base.
    python model_training/exp_side_balance.py
"""
from __future__ import annotations
import os, sys
from collections import deque
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))
import strategy_h1 as st
import exp_exec_variants as ex
import exp_dir_union as du

OUT = ex.V2 / "exp_side_balance"
WINDOWS = {"W60": 60, "W45": 45, "W30": 30}
CAPS = {"CAP65": 0.65, "CAP75": 0.75}
DM_DAYS, DM_MIN_N = 30, 20
CAP_LAST, CAP_MIN = 20, 10
WIN_DAYS, WIN_STEP, WIN_MIN_TRADES, ONE_SIDED = 44, 7, 10, 0.8


def demean(P: pd.DataFrame, cfg, suffix: str) -> pd.DataFrame:
    """p_up' = p_up - median(p_up of the touch-passed candles in [t - 30d, t)) + 0.5 (past only), per fold."""
    P2 = P.copy()
    col_t, col_u = f"p_touch{suffix}", f"p_up{suffix}"
    P2[col_u] = P2[col_u].astype(np.float64)
    W_t, n_t = cfg.touch_gate_days * st.NS_DAY, int(cfg.thr_min_frac * cfg.touch_gate_days * st.BPD)
    for _, F in P.groupby("fold", sort=False):
        F = F.sort_values("t_ns")
        t, p, pu = F.t_ns.to_numpy(np.int64), F[col_t].to_numpy(np.float64), F[col_u].to_numpy(np.float64)
        TT = st._touch_thresholds(t, p, np.arange(len(t), dtype=np.int64), W_t, n_t, np.array([cfg.touch_top]))[:, 0]
        with np.errstate(invalid="ignore"):
            ok = p >= TT
        lo_idx = np.searchsorted(t, t - DM_DAYS * st.NS_DAY, side="left")
        med = np.full(len(t), 0.5)
        for i in range(len(t)):
            sel = ok[lo_idx[i]:i]
            if sel.sum() >= DM_MIN_N:
                med[i] = np.median(pu[lo_idx[i]:i][sel])
        P2.loc[F.index, col_u] = pu - med + 0.5
    return P2


def cap_filter(R: pd.DataFrame, cap: float) -> pd.DataFrame:
    """Drop a signal when > cap of the last CAP_LAST kept signals share its side (chronological over all folds)."""
    R = R.sort_values("t_ns")
    hist, keep = deque(maxlen=CAP_LAST), []
    for s in R.side.to_numpy():
        same = sum(1 for x in hist if x == s)
        ok = len(hist) < CAP_MIN or same / len(hist) <= cap
        keep.append(ok)
        if ok:
            hist.append(s)
    return R[np.array(keep, bool)]


def variants(P, cfg, suffix: str) -> dict:
    out = {}
    base = st.make_signals(P, cfg, suffix=suffix)
    key = (float(cfg.touch_top), float(cfg.dir_top))
    out["base"] = base["rows"][base[key]].copy()
    for nm, days in WINDOWS.items():
        c2 = replace(cfg, dir_window_days=days)
        S = st.make_signals(P, c2, suffix=suffix)
        out[nm] = S["rows"][S[key]].copy()
    S = st.make_signals(demean(P, cfg, suffix), cfg, suffix=suffix)
    out["DM"] = S["rows"][S[key]].copy()
    for nm, cap in CAPS.items():
        out[nm] = cap_filter(out["base"], cap)
    return out


def balance(T: pd.DataFrame) -> dict:
    """Side balance of the trades: share of 44-day windows with >= 80% one side; mean |long% - 50%| per month."""
    if not len(T):
        return {"long share": np.nan, "one-sided windows": np.nan, "month |long%-50|": np.nan}
    ts = pd.to_datetime(T.t_ns, utc=True)
    s = pd.Series((T.side.to_numpy() > 0).astype(float), index=ts).sort_index()
    wins = []
    for a in pd.date_range(s.index.min(), s.index.max() - pd.Timedelta(days=WIN_DAYS), freq=f"{WIN_STEP}D"):
        x = s[a:a + pd.Timedelta(days=WIN_DAYS)]
        if len(x) >= WIN_MIN_TRADES:
            wins.append(x.mean())
    w = np.array(wins)
    m = s.groupby(s.index.strftime("%Y-%m")).agg(["mean", "size"])
    m = m[m["size"] >= 5]
    return {"long share": float(s.mean()),
            "one-sided windows": float(((w >= ONE_SIDED) | (w <= 1 - ONE_SIDED)).mean()) if len(w) else np.nan,
            "month |long%-50|": float((m["mean"] - 0.5).abs().mean() * 100) if len(m) else np.nan}


def evaluate(D, feat, cfg, sets_by_seed, names, years, end_ns, cut):
    rows = []
    for nm in names:
        T = ex.run(D, cut(sets_by_seed[""][nm]), feat, {}, cfg, end_ns)
        sm = st.summarize(T, st.equity_curve(T, cfg.risk_per_trade))
        r = du.stats_row(nm, T, years)
        r.update(balance(T))
        r["R/DD"] = sm["total_R"] / sm["max_dd_R"] if sm["max_dd_R"] > 0 else np.nan
        sr_ = [float(ex.run(D, cut(sets_by_seed[s][nm]), feat, {}, cfg, end_ns).R.mean()) for s in sets_by_seed if s]
        r["seed_mean"], r["seed_min"] = float(np.mean(sr_)), float(np.min(sr_))
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    os.chdir(ROOT); OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); lines.append(s)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say); feat = ex.feature_table(D)
    dev_end = st._ns(cfg.dev_end)
    P_dev, P_test = ex.load_P(D, cfg, "dev", say), ex.load_P(D, cfg, "test", say)
    seeds = [f"_s{s}" for s in cfg.seeds]
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    sr = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    cut = lambda R: R[R.t_ns < sr.value]
    ident = lambda R: R
    say("building the variants (dev, test; ensemble + 5 seeds) ...")
    sd = {s: variants(P_dev, cfg, s) for s in ("", *seeds)}
    stt = {s: variants(P_test, cfg, s) for s in ("", *seeds)}
    names = list(sd[""].keys())

    G = evaluate(D, feat, cfg, sd, names, ex.DEV_YEARS, dev_end, ident)
    b0 = G.iloc[0]
    say(f"base dev: {int(b0.trades)} trades, {b0.total_R:.2f} R (expected 571 / 119.69)")
    G["valid"] = [ex.score(r, ex.DEV_YEARS, cfg.select_weight_worst, cfg.min_trades_per_year)[1] for _, r in G.iterrows()]
    G["good"] = (G.variant != "base") & G.valid & (G.seed_mean >= 0.9 * b0.seed_mean) & (G["R/DD"] >= 0.85 * b0["R/DD"]) \
        & (G["one-sided windows"] < b0["one-sided windows"])
    G.to_csv(OUT / "dev_grid.csv", index=False)
    say("\n== Dev 2022-2024"); say(G.round(3).to_string(index=False))
    good = G[G.good]
    pick = (good.sort_values(["one-sided windows", "seed_min"], ascending=[True, False]).iloc[0].variant if len(good) else "base")
    say(f"\nLocked on dev: {pick}" + ("" if len(good) else " (no variant met the dev criteria -> keep base)"))

    TS = evaluate(D, feat, cfg, stt, names, (2025, 2026), None, cut)
    TS.to_csv(OUT / "test.csv", index=False)
    say("\n== Test 2025 -> 2026-10-08 (run once, all variants)"); say(TS.round(3).to_string(index=False))
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

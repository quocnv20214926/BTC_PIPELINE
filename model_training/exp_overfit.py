"""Quantify selection overfit on the dev period (2022-2024): PBO (CSCV) and Deflated Sharpe Ratio.

Trial universe = every configuration that can be re-simulated from the cached walk-forward folds (no retraining):
  grid     the strategy_h1.GRID cells (touch_top x dir_top x entry_mode x max_positions x min_gap_bars)
  blend    XGB/LSTM direction blend weights 0.0 .. 1.0 (step 0.1)
  exec     exp_exec_variants variants (A: entry mode by volatility, B: trend-conditional exit)
  dirtop   exp_dir_top / exp_dir_union / exp_gate_union signal sets
  side     exp_side_balance variants
  regime   exp_regime_gate variants
Older experiments whose code no longer exists (m15 layer, label variants, news filters, ...) cannot be re-simulated.
They are NOT in the PBO matrix; they only enter DSR through the number of trials N (see --n-extra and the N table).

Every trial is reduced to a weekly series of summed R (weeks without trades = 0). Then:
  PBO  : Combinatorially Symmetric Cross-Validation (Bailey, Borwein, Lopez de Prado, Zhu 2017) on S contiguous blocks,
         performance = Sharpe of the weekly series, reported for all trials and for the "valid" subset
         (>= min_trades_per_year trades in every dev year, the same rule the strategy selection used).
  DSR  : Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) of the locked configuration, for several N.

Pre-registered reading: PBO < 0.30 and DSR > 0.95 at N_eff  ->  selection does not explain the result.

    python model_training/exp_overfit.py            # full run
    python model_training/exp_overfit.py --quick    # smoke test (small grid, 3 blends), numbers are NOT results
"""
from __future__ import annotations
import argparse, itertools, os, sys
from dataclasses import replace
from math import e as E, sqrt
from pathlib import Path
from statistics import NormalDist
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))
import strategy_h1 as st
import exp_exec_variants as ex
import exp_dir_top as dtop
import exp_dir_union as du
import exp_gate_union as gu
import exp_side_balance as sb
import exp_regime_gate as rg

OUT = ex.V2 / "exp_overfit"
ND = NormalDist()
EULER = 0.5772156649015329


# ----------------------------------------------------------------------------- trial construction
def simulate_grid(D, P, cfg, dev_end, grid, quick):
    """Same loops as strategy_h1.grid_search, but keeps the trades of every cell."""
    tts, dts = grid["touch_top"], grid["dir_top"]
    if quick:
        tts, dts = tts[:2], dts[:2]
    sig = st.make_signals(P, cfg, tts, dts)
    out = {}
    for tt in tts:
        for dt in dts:
            for em in grid["entry_mode"]:
                S = st.simulate(D, sig["rows"][sig[(float(tt), float(dt))]], replace(cfg, entry_mode=em), dev_end)
                for mp in grid["max_positions"]:
                    for gp in grid["min_gap_bars"]:
                        out[f"grid|tt{tt}_dt{dt}_{em}_mp{mp}_gap{gp}"] = S[st.select_trades(S, mp, gp)]
    return out


def simulate_sets(D, feat, cfg, dev_end, sets: dict, prefix: str) -> dict:
    return {f"{prefix}|{k}": ex.run(D, v, feat, {}, cfg, dev_end) for k, v in sets.items()}


def build_trials(D, feat, cfg, P_dev, dev_end, quick, say) -> dict:
    trials = {}
    trials.update(simulate_grid(D, P_dev, cfg, dev_end, st.GRID, quick)); say(f"  grid    : {len(trials)} trials")
    n0 = len(trials)
    base_rows = ex.signal_rows(P_dev, cfg)
    for w in ((0.0, 0.5, 1.0) if quick else tuple(np.round(np.arange(0, 1.01, 0.1), 1))):
        cw = replace(cfg, direction_blend={"xgb": float(1 - w), "lstm": float(w)})
        Pw = ex.load_P(D, cw, "dev", lambda *a: None)
        trials[f"blend|w_lstm{w}"] = ex.run(D, ex.signal_rows(Pw, cw), feat, {}, cw, dev_end)
    say(f"  blend   : {len(trials) - n0} trials"); n0 = len(trials)
    if not quick:
        for name, var in ex.variants().items():
            trials[f"exec|{name}"] = ex.run(D, base_rows, feat, var, cfg, dev_end)
        say(f"  exec    : {len(trials) - n0} trials"); n0 = len(trials)
        for mod, tag in ((dtop, "dirtop"), (du, "dirunion"), (gu, "gateunion")):
            fn = mod.sets if mod is dtop else mod.build_sets
            trials.update(simulate_sets(D, feat, cfg, dev_end, fn(P_dev, cfg, ""), tag))
        say(f"  dirtop/union/gate: {len(trials) - n0} trials"); n0 = len(trials)
        trials.update(simulate_sets(D, feat, cfg, dev_end, sb.variants(P_dev, cfg, ""), "side"))
        say(f"  side    : {len(trials) - n0} trials"); n0 = len(trials)
        F = rg.regime_table(D)
        trials.update(simulate_sets(D, feat, cfg, dev_end, rg.variants(P_dev, cfg, F, ""), "regime"))
        say(f"  regime  : {len(trials) - n0} trials")
    return trials


# ----------------------------------------------------------------------------- weekly matrix
def weekly_matrix(trials: dict, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    weeks = pd.period_range(start, end, freq="W")
    cols, info = {}, []
    for name, T in trials.items():
        if T is None or not len(T):
            continue
        p = pd.to_datetime(T.t_ns, utc=True).dt.tz_localize(None).dt.to_period("W")
        s = pd.Series(T.R.to_numpy(), index=p).groupby(level=0).sum().reindex(weeks, fill_value=0.0)
        cols[name] = s.to_numpy()
        yr = pd.to_datetime(T.t_ns, utc=True).dt.year.value_counts()
        info.append({"trial": name, "family": name.split("|")[0], "trades": len(T), "R_per_trade": float(T.R.mean()),
                     "total_R": float(T.R.sum()), "min_trades_year": int(min(yr.get(y, 0) for y in ex.DEV_YEARS))})
    M = pd.DataFrame(cols, index=weeks)
    return M, pd.DataFrame(info).set_index("trial")


def sharpe(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=0, ddof=1)
    return np.where(sd > 0, X.mean(axis=0) / np.where(sd > 0, sd, 1.0), -np.inf)


# ----------------------------------------------------------------------------- PBO (CSCV)
def cscv(M: np.ndarray, S: int = 12) -> dict:
    W, N = M.shape
    blocks = np.array_split(np.arange(W), S)
    logits, sr_is_best, sr_oos_best, oos_loss, oos_med, oos_top = [], [], [], [], [], []
    for comb in itertools.combinations(range(S), S // 2):
        iis = np.concatenate([blocks[i] for i in comb])
        ioo = np.concatenate([blocks[i] for i in range(S) if i not in comb])
        a, b = sharpe(M[iis]), sharpe(M[ioo])
        n = int(np.argmax(a))
        rank = int((b <= b[n]).sum())                      # 1 .. N
        w = rank / (N + 1)
        logits.append(np.log(w / (1 - w)))
        sr_is_best.append(a[n]); sr_oos_best.append(b[n]); oos_loss.append(float(M[ioo, n].sum() < 0))
        oos_med.append(float(np.median(b[np.isfinite(b)]))); oos_top.append(float(b.max()))
    L, x, y = np.array(logits), np.array(sr_is_best), np.array(sr_oos_best)
    slope = float(np.polyfit(x, y, 1)[0]) if x.std() > 0 else np.nan
    return {"trials": N, "weeks": W, "blocks": S, "combinations": len(L), "PBO": float((L <= 0).mean()),
            "median_logit": float(np.median(L)), "IS_best_SR_mean": float(x.mean()), "OOS_of_IS_best_SR_mean": float(y.mean()),
            "degradation_slope": slope, "P_OOS_loss": float(np.mean(oos_loss)),
            "OOS_median_trial_SR": float(np.mean(oos_med)), "OOS_best_possible_SR": float(np.mean(oos_top)), "logits": L}


# ----------------------------------------------------------------------------- DSR
def moments(r: np.ndarray) -> tuple[float, float]:
    z = (r - r.mean()) / r.std(ddof=1)
    return float((z ** 3).mean()), float((z ** 4).mean())           # skewness, kurtosis (non-excess)


def psr(sr: float, sr_star: float, T: int, skew: float, kurt: float) -> float:
    den = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    return float(ND.cdf((sr - sr_star) * sqrt(T - 1) / sqrt(den))) if den > 0 else np.nan


def expected_max_sr(var_sr: float, N: float) -> float:
    N = max(float(N), 1.0000001)
    return sqrt(var_sr) * ((1 - EULER) * ND.inv_cdf(1 - 1 / N) + EULER * ND.inv_cdf(1 - 1 / (N * E)))


def effective_n(M: np.ndarray) -> float:
    lam = np.clip(np.linalg.eigvalsh(np.corrcoef(M, rowvar=False)), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def dsr_table(r: np.ndarray, var_sr: float, Ns: dict) -> pd.DataFrame:
    sr, T = float(r.mean() / r.std(ddof=1)), len(r)
    sk, ku = moments(r)
    rows = []
    for lab, N in Ns.items():
        s0 = expected_max_sr(var_sr, N)
        rows.append({"N": lab, "N_value": round(float(N), 1), "SR0 (expected max under null)": s0, "SR_hat": sr,
                     "PSR(0)": psr(sr, 0.0, T, sk, ku), "DSR": psr(sr, s0, T, sk, ku)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--n-extra", type=int, default=0, help="trials that cannot be re-simulated (added to N in DSR)")
    ap.add_argument("--n-test", type=int, default=40, help="variants whose test result was looked at (DSR on test)")
    a = ap.parse_args()
    os.chdir(ROOT); OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); lines.append(s)
    pd.set_option("display.width", 250, "display.max_columns", 40)

    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say); feat = ex.feature_table(D)
    dev_end = st._ns(cfg.dev_end)
    P_dev, P_test = ex.load_P(D, cfg, "dev", say), ex.load_P(D, cfg, "test", say)

    T_lock = ex.run(D, ex.signal_rows(P_dev, cfg), feat, {}, cfg, dev_end)
    ref = pd.read_csv(ex.V2 / "dev" / "trades.csv")
    say(f"Reproduction check (dev): locked config {len(T_lock)} trades, {T_lock.R.sum():.2f} R | dev/trades.csv {len(ref)} trades, {ref.R.sum():.2f} R")

    say("\nBuilding trials from cached folds ...")
    trials = build_trials(D, feat, cfg, P_dev, dev_end, a.quick, say)
    start, end = "2022-01-03", "2024-12-29"
    M, info = weekly_matrix(trials, start, end)
    sd = M.std(ddof=1)
    M, info = M.loc[:, sd > 0], info.loc[sd[sd > 0].index]
    dup = M.T.duplicated(keep="first").to_numpy()
    say(f"\nTrials: {len(trials)} simulated, {M.shape[1]} with non-zero variance, {int((~dup).sum())} unique weekly series, {M.shape[0]} weeks")
    Mu, infou = M.loc[:, ~dup], info.loc[M.columns[~dup]].copy()
    infou["valid"] = infou.min_trades_year >= cfg.min_trades_per_year
    infou["weekly_SR"] = sharpe(Mu.to_numpy())
    infou.to_csv(OUT / "trials.csv"); Mu.to_csv(OUT / "weekly_R_matrix.csv")
    say(infou.groupby("family").agg(trials=("trades", "size"), valid=("valid", "sum"), best_R_per_trade=("R_per_trade", "max"),
                                     median_R_per_trade=("R_per_trade", "median")).round(3).to_string())

    # ---- PBO
    res = {}
    for lab, cols in (("all trials", Mu.columns), ("valid trials (>= %d trades/yr)" % cfg.min_trades_per_year, Mu.columns[infou.valid.to_numpy()]),
                      ("grid only", [c for c in Mu.columns if c.startswith("grid|")])):
        if len(cols) < 3:
            continue
        res[lab] = cscv(Mu[list(cols)].to_numpy(), a.blocks)
    tab = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "logits"} for k, v in res.items()}).T
    say("\n== PBO (CSCV)"); say(tab.round(3).to_string())
    tab.to_csv(OUT / "pbo.csv")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(res), figsize=(4.5 * len(res), 3.4), squeeze=False)
        for i, (k, v) in enumerate(res.items()):
            ax[0, i].hist(v["logits"], bins=30, color="#4C72B0"); ax[0, i].axvline(0, color="k", lw=1)
            ax[0, i].set_title(f"{k}\nPBO={v['PBO']:.2f}, N={v['trials']}", fontsize=9); ax[0, i].set_xlabel("logit of OOS relative rank")
        fig.tight_layout(); fig.savefig(OUT / "pbo_logits.png", dpi=150)
    except Exception as ex_:
        say(f"(plot skipped: {ex_})")

    # ---- DSR of the locked configuration (dev)
    r_dev = weekly_matrix({"lock": T_lock}, start, end)[0]["lock"].to_numpy()
    var_sr = float(np.var(infou.weekly_SR[np.isfinite(infou.weekly_SR)], ddof=1))
    n_eff = effective_n(Mu.to_numpy())
    Ns = {"1 (no correction)": 1, "N_eff (eigenvalue)": n_eff, "N unique simulated": Mu.shape[1],
          f"N unique + {a.n_extra} not re-simulable": Mu.shape[1] + a.n_extra, "250": 250, "500": 500, "1000": 1000}
    if a.n_extra == 0:
        Ns.pop("N unique + 0 not re-simulable")
    d = dsr_table(r_dev, var_sr, Ns)
    say(f"\n== DSR of the locked config on dev (weekly SR={d.SR_hat.iloc[0]:.3f}, skew/kurt={moments(r_dev)}, weeks={len(r_dev)}, "
        f"Var[SR across trials]={var_sr:.5f}, N_eff={n_eff:.1f})")
    say(d.round(4).to_string(index=False)); d.to_csv(OUT / "dsr_dev.csv", index=False)

    # ---- DSR on test (contaminated: many variants were looked at on test)
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    cut = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    rows_t = ex.signal_rows(P_test, cfg); rows_t = rows_t[rows_t.t_ns < cut.value]
    T_t = ex.run(D, rows_t, feat, {}, cfg)
    r_t = weekly_matrix({"t": T_t}, "2025-01-06", str((cut - pd.Timedelta(hours=1)).date()))[0]["t"].to_numpy()
    Nt = {"1 (no correction)": 1, f"{a.n_test} (variants seen on test)": a.n_test, "100": 100}
    dt_ = dsr_table(r_t, var_sr, Nt)
    say(f"\n== DSR of the locked config on test ({len(T_t)} trades, {len(r_t)} weeks; Var[SR] taken from the dev trial matrix)")
    say(dt_.round(4).to_string(index=False)); dt_.to_csv(OUT / "dsr_test.csv", index=False)

    # ---- inflation summary
    best = infou.sort_values("R_per_trade", ascending=False).head(5)[["trades", "R_per_trade", "total_R", "weekly_SR"]]
    say("\n== Top 5 trials by dev R/trade (all families)"); say(best.round(3).to_string())
    say(f"\nLocked config: dev R/trade {T_lock.R.mean():.3f}, test R/trade {T_t.R.mean():.3f}")
    pbo_all = res.get("all trials", {}).get("PBO", np.nan)
    pbo_val = [v["PBO"] for k, v in res.items() if k.startswith("valid")]
    dsr_eff = float(d.loc[d.N.str.startswith("N_eff"), "DSR"].iloc[0])
    ok = (min([pbo_all] + pbo_val) < 0.30) and dsr_eff > 0.95
    say(f"\nPre-registered rule (PBO < 0.30 and DSR(N_eff) > 0.95): {'MET' if ok else 'NOT MET'}  "
        f"[PBO all={pbo_all:.2f}, PBO valid={pbo_val[0] if pbo_val else float('nan'):.2f}, DSR(N_eff)={dsr_eff:.3f}]")
    if a.quick:
        say("\n(--quick run: smoke test only, these numbers are not results)")
    (OUT / ("report_quick.txt" if a.quick else "report.txt")).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

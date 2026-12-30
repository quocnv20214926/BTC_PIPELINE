"""Market-regime gate on top of the locked strategy (touch top 20%, dir top 10%; no retraining, filters the final signals).
Regime indicators use only information known at the decision time (hourly closes up to that hour; sigma_ratio) and trailing
90-day quantiles (no look-ahead):
  ER_1d / ER_3d / ER_7d : trend efficiency ratio |net log move| / sum of |hourly log moves|  (low = choppy)
  VOL                   : sigma_ratio (fast / slow volatility)
  ALIGN_3d/7d/14d       : the side agrees with the sign of the 3 / 7 / 14-day return
Step 1 (diagnostic, nothing is selected): R/trade of the executed base trades by indicator tercile (ALIGN: aligned vs counter), dev and test.
Step 2 (12 fixed variants): TREND30_{1d,3d,7d}, TREND50_{1d,3d,7d} (keep only if ER >= trailing 30% / 50% quantile), VOL30, VOL50
  (keep only if sigma_ratio >= trailing 30% / 50% quantile), ALIGN_{3d,7d,14d}, and base.
Dev (2022-2024, ensemble + 5 seeds): good = >= 150 trades/year, seed-mean R/trade > base, worst seed >= base, ensemble R/DD >= base.
Test 2025 -> 2026-10-08 run once (all variants reported). Observational check on the recent window (Oct-Nov 2026) for every variant.
    python model_training/exp_regime_gate.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))
import strategy_h1 as st
import exp_exec_variants as ex
import exp_side_balance as sb

OUT = ex.V2 / "exp_regime_gate"
ER_DAYS, ALIGN_DAYS = (1, 3, 7), (3, 7, 14)
PAST = "90D"


def regime_table(D) -> pd.DataFrame:
    """Per sample (index = sample id): ER_xd, ret_xd, sigma_ratio and the trailing-90d quantiles (past only)."""
    t = np.asarray(D.ds.timestamp_ns, np.int64)
    lc = np.log(np.asarray(D.ds.close, np.float64))
    cs = np.cumsum(np.abs(np.diff(lc, prepend=lc[0])))
    idx = pd.DatetimeIndex(pd.to_datetime(t, utc=True))
    F = pd.DataFrame(index=np.arange(len(t)))
    F["sigma_ratio"] = D.ds.x[:, list(D.ds.names).index("sigma_ratio")].astype(np.float64)

    def lookback(n):
        j = np.maximum(np.searchsorted(t, t - n * st.NS_DAY, side="left"), 0)
        ok = t[j] >= t - n * st.NS_DAY - 2 * 3_600_000_000_000
        return j, ok
    for n in sorted(set(ER_DAYS + ALIGN_DAYS)):
        j, ok = lookback(n)
        net = lc - lc[j]
        F[f"ret_{n}d"] = np.where(ok, net, np.nan)
        if n in ER_DAYS:
            path = cs - cs[j]
            F[f"er_{n}d"] = np.where(ok & (path > 0), np.abs(net) / np.where(path > 0, path, 1.0), np.nan)
    for c in [f"er_{n}d" for n in ER_DAYS] + ["sigma_ratio"]:
        past = pd.Series(F[c].to_numpy(), index=idx).shift(1).rolling(PAST, min_periods=30 * 24)
        for q in (0.30, 0.33, 0.50, 0.67):
            F[f"{c}_q{int(q * 100)}"] = past.quantile(q).to_numpy()
    return F


def gate(R: pd.DataFrame, F: pd.DataFrame, name: str) -> pd.DataFrame:
    f = F.iloc[R["sample"].to_numpy()].reset_index(drop=True)
    side = R.side.to_numpy()
    with np.errstate(invalid="ignore"):
        if name.startswith("TREND"):
            q, n = int(name[5:7]), name.split("_")[1]
            keep = f[f"er_{n}"].to_numpy() >= f[f"er_{n}_q{q}"].to_numpy()
        elif name.startswith("VOL"):
            q = int(name[3:])
            keep = f["sigma_ratio"].to_numpy() >= f[f"sigma_ratio_q{q}"].to_numpy()
        elif name.startswith("ALIGN"):
            keep = np.sign(f[f"ret_{name.split('_')[1]}"].to_numpy()) == side
        else:
            keep = np.ones(len(R), bool)
    return R[np.where(np.isnan(f["sigma_ratio"].to_numpy()), False, keep)]


NAMES = (["base"] + [f"TREND30_{n}d" for n in ER_DAYS] + [f"TREND50_{n}d" for n in ER_DAYS] + ["VOL30", "VOL50"]
         + [f"ALIGN_{n}d" for n in ALIGN_DAYS])


def variants(P, cfg, F, suffix):
    S = st.make_signals(P, cfg, suffix=suffix)
    base = S["rows"][S[(float(cfg.touch_top), float(cfg.dir_top))]].copy()
    return {nm: gate(base, F, nm) for nm in NAMES}


def diagnostic(T: pd.DataFrame, F: pd.DataFrame, D, say, label: str):
    """R/trade of the executed base trades by regime bucket (terciles from the trailing 90d quantiles)."""
    t_ns = np.asarray(D.ds.timestamp_ns, np.int64)
    s = np.searchsorted(t_ns, T.t_ns.to_numpy())
    f = F.iloc[s].reset_index(drop=True)
    rows = []
    for c in [f"er_{n}d" for n in ER_DAYS] + ["sigma_ratio"]:
        v, lo, hi = f[c].to_numpy(), f[f"{c}_q33"].to_numpy(), f[f"{c}_q67"].to_numpy()
        with np.errstate(invalid="ignore"):
            b = np.where(v < lo, "low", np.where(v >= hi, "high", "mid"))
        b = np.where(np.isnan(v) | np.isnan(lo), "n/a", b)
        for k in ("low", "mid", "high"):
            m = b == k
            rows.append((c, k, m))
    for n in ALIGN_DAYS:
        a = np.sign(f[f"ret_{n}d"].to_numpy()) == T.side.to_numpy()
        rows.append((f"align_{n}d", "aligned", a)); rows.append((f"align_{n}d", "counter", ~a))
    out = []
    for c, k, m in rows:
        R = T.R.to_numpy()[m]
        out.append({"indicator": c, "bucket": k, "trades": int(m.sum()), "R/trade": float(R.mean()) if len(R) else np.nan,
                    "se": float(R.std(ddof=1) / np.sqrt(len(R))) if len(R) > 1 else np.nan,
                    "win": float((R > 0).mean()) if len(R) else np.nan, "long share": float((T.side.to_numpy()[m] > 0).mean()) if m.any() else np.nan})
    d = pd.DataFrame(out)
    say(f"\n== Diagnostic {label}: executed base trades by regime bucket"); say(d.round(3).to_string(index=False))
    return d


def main():
    os.chdir(ROOT); OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); lines.append(s)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say); feat = ex.feature_table(D)
    F = regime_table(D)
    dev_end = st._ns(cfg.dev_end)
    P_dev, P_test = ex.load_P(D, cfg, "dev", say), ex.load_P(D, cfg, "test", say)
    seeds = [f"_s{s}" for s in cfg.seeds]
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    sr = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    cut = lambda R: R[R.t_ns < sr.value]
    ident = lambda R: R
    sd = {s: variants(P_dev, cfg, F, s) for s in ("", *seeds)}
    stt = {s: variants(P_test, cfg, F, s) for s in ("", *seeds)}

    # step 1: diagnostic on the executed base trades
    T_dev = ex.run(D, sd[""]["base"], feat, {}, cfg, dev_end)
    T_test = ex.run(D, cut(stt[""]["base"]), feat, {}, cfg)
    d1 = diagnostic(T_dev, F, D, say, "dev 2022-2024"); d2 = diagnostic(T_test, F, D, say, "test 2025 -> 2026-10-08")
    d1.assign(phase="dev").pipe(lambda x: pd.concat([x, d2.assign(phase="test")])).to_csv(OUT / "diagnostic.csv", index=False)

    # step 2: variants
    G = sb.evaluate(D, feat, cfg, sd, NAMES, ex.DEV_YEARS, dev_end, ident)
    b0 = G.iloc[0]
    say(f"\nbase dev: {int(b0.trades)} trades, {b0.total_R:.2f} R (expected 575 / 115.23)")
    G["valid"] = [ex.score(r, ex.DEV_YEARS, cfg.select_weight_worst, cfg.min_trades_per_year)[1] for _, r in G.iterrows()]
    G["good"] = (G.variant != "base") & G.valid & (G.seed_mean > b0.seed_mean) & (G.seed_min >= b0.seed_min) & (G["R/DD"] >= b0["R/DD"])
    G.to_csv(OUT / "dev_grid.csv", index=False)
    cols = ["variant", "trades", "R_per_trade", "total_R", "R/DD", "seed_mean", "seed_min", "long share", "valid", "good"]
    say("\n== Dev 2022-2024"); say(G[cols].round(3).to_string(index=False))
    good = G[G.good]
    pick = good.sort_values("R/DD", ascending=False).iloc[0].variant if len(good) else "base"
    say(f"\nLocked on dev: {pick}" + ("" if len(good) else " (no variant met the dev criteria -> keep base)"))

    TS = sb.evaluate(D, feat, cfg, stt, NAMES, (2025, 2026), None, cut)
    TS.to_csv(OUT / "test.csv", index=False)
    say("\n== Test 2025 -> 2026-10-08 (run once, all variants)"); say(TS[[c for c in cols if c in TS]].round(3).to_string(index=False))

    # observational: recent window (Oct-Nov 2026), trades of recent/trades.csv kept / dropped by each gate
    rp = ex.V2 / "recent" / "trades.csv"
    if rp.exists():
        Rr = pd.read_csv(rp)
        t_ns = np.asarray(D.ds.timestamp_ns, np.int64)
        Rr["sample"] = np.searchsorted(t_ns, Rr.t_ns.to_numpy())
        out = []
        for nm in NAMES:
            kept = gate(Rr, F, nm)
            out.append({"variant": nm, "kept": len(kept), "kept R": float(kept.R.sum()), "dropped": len(Rr) - len(kept),
                        "dropped R": float(Rr.R.sum() - kept.R.sum())})
        say("\n== Recent window (observation only, not used for selection; shadow gate on the executed trades)")
        say(pd.DataFrame(out).round(2).to_string(index=False))
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

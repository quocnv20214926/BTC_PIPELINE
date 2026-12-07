"""Comparison baselines for Chapter 4: the same executor (rolling_thresholds + simulate + select_trades), only the score is replaced.
Group 0 Random (exactly the real signal hours, side by coin flip, 100 seeds) | 1 Momentum | 2 Mean-reversion | 3 Positioning/Flow
| 4 walk-forward Logistic Regression (replaces p_up, keeps ML touch) | 5 Buy & Hold BTC.
Mode A: ML touch + rule-based direction (main table). Mode B: rule-based touch (sigma_ratio / rvol) + rule-based direction.
The list of rules is fixed in advance, all are run on dev 2022-2024 and test 2025 -> 2026-10-08, and all are reported;
the 'representative' rule of each group is chosen by R/trade on DEV. Day-block bootstrap (7 days, 10,000 draws), paired (ML - baseline).
    python model_training/exp_baselines.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))
import strategy_h1 as st
import exp_exec_variants as ex

OUT = ex.V2 / "exp_baselines"
N_RANDOM, BLOCK, N_BOOT = 100, 7, 10_000

# (group, name, direction feature, sign)
RULES = [
    ("1.Momentum", "ret_12", "d_ret_12", +1), ("1.Momentum", "ret_24", "d_ret_24", +1), ("1.Momentum", "ret_6", "d_ret_6", +1),
    ("2.MeanRev", "-ret_6", "d_ret_6", -1), ("2.MeanRev", "-ret_24", "d_ret_24", -1), ("2.MeanRev", "-close_loc", "d_close_loc", -1),
    ("3.Flow", "top_minus_crowd", "p_top_minus_crowd", +1), ("3.Flow", "-acct_ls_z7d", "p_acct_ls_z7d", -1),
    ("3.Flow", "taker_6", "d_taker_6", +1), ("3.Flow", "-funding_z", "d_funding_z", -1),
]
TOUCH_RULES = [("sigma_ratio", "sigma_ratio"), ("rvol", "rvol")]


def squash(x: np.ndarray, scale: float) -> np.ndarray:
    """Rule score -> (0.01, 0.99) monotonic, NaN -> 0.5 (neutral, does not pass the gate)."""
    x = np.nan_to_num(np.asarray(x, np.float64), nan=0.0)
    return 0.5 + 0.49 * np.tanh(x / (3.0 * scale))


def with_scores(P: pd.DataFrame, p_up=None, p_touch=None) -> pd.DataFrame:
    Q = P.copy()
    if p_up is not None:
        Q["p_up"] = p_up
    if p_touch is not None:
        Q["p_touch"] = p_touch
    return Q


def sig_rows(P, cfg, cut):
    return cut(ex.signal_rows(P, cfg))


def lr_scores(D, cfg, P, phase, say) -> np.ndarray:
    """Walk-forward Logistic Regression: same folds/purging as XGB, 37 direction features, only candles with a touch (1 vs 2)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    y = st.direction_labels(D.ds, "3class")
    out = np.full(len(P), np.nan)
    for q in st.quarters(cfg, phase, D):
        sp = st.fold_split(D, q, cfg)
        tr = sp["train"][np.isin(y[sp["train"]], (1, 2))]
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, penalty="l2", max_iter=2000))
        m.fit(D.xd[tr], (y[tr] == 1).astype(int))
        sel = (P.fold == str(q)).to_numpy()
        out[sel] = m.predict_proba(D.xd[P["sample"].to_numpy()[sel]])[:, 1]
        say(f"  LR {phase} {q}: train touched {len(tr)}")
    return out


def daily_R(T: pd.DataFrame, days: pd.DatetimeIndex) -> np.ndarray:
    if not len(T):
        return np.zeros(len(days))
    d = pd.to_datetime(T.exit_ns, utc=True).dt.floor("D").dt.tz_localize(None)
    s = pd.Series(T.R.to_numpy(), index=d).groupby(level=0).sum().reindex(days, fill_value=0.0)
    return s.to_numpy()


def boot(Tm, Tb, rng) -> dict:
    lo = min(pd.to_datetime(T.exit_ns, utc=True).min() for T in (Tm, Tb) if len(T)).floor("D").tz_localize(None)
    hi = max(pd.to_datetime(T.exit_ns, utc=True).max() for T in (Tm, Tb) if len(T)).floor("D").tz_localize(None)
    days = pd.date_range(lo, hi, freq="D")
    d = daily_R(Tm, days) - daily_R(Tb, days)
    N = len(d); k = int(np.ceil(N / BLOCK))
    starts = rng.integers(0, N - BLOCK + 1, size=(N_BOOT, k))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(N_BOOT, -1)[:, :N]
    tot = d[idx].sum(axis=1)
    return {"dR_total": float(d.sum()), "ci_lo": float(np.percentile(tot, 2.5)), "ci_hi": float(np.percentile(tot, 97.5)),
            "P_ml_gt": float((tot > 0).mean())}


def metrics(T, risk) -> dict:
    if not len(T):
        return {"trades": 0}
    s = st.summarize(T, st.equity_curve(T, risk))
    return {"trades": s["trades"], "R/trade": s["R_per_trade"], "total R": s["total_R"], "DD_R": s["max_dd_R"],
            "R/DD": s["total_R"] / s["max_dd_R"] if s["max_dd_R"] > 0 else np.nan, "equity x": s["equity_multiple"],
            "DD%": s["max_dd_pct"], "neg quarters": f"{s['negative_quarters']}/{s['quarters']}", **ex.year_R(T, (2022, 2023, 2024, 2025, 2026))}


def buy_hold(t0, t1) -> dict:
    df = pd.read_csv(ROOT / "historical_data" / "BTCUSDT_5m_all.csv", usecols=["open_time_ms", "close"])
    t = pd.to_datetime(df.open_time_ms, unit="ms", utc=True)
    c = df.close.to_numpy(float)[(t >= t0) & (t < t1)]
    mult = c[-1] / c[0]
    dd = float(((np.maximum.accumulate(c) - c) / np.maximum.accumulate(c)).max())
    return {"equity x": mult, "DD%": dd * 100, "profit/DD": (mult - 1) / dd}


def main():
    os.chdir(ROOT); OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); lines.append(s)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say); feat = ex.feature_table(D)
    dev_end = st._ns(cfg.dev_end)
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    sr = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    cutT = lambda R: R[R.t_ns < sr.value]
    ident = lambda R: R
    phases = {"dev": (ex.load_P(D, cfg, "dev", say), ident, dev_end), "test": (ex.load_P(D, cfg, "test", say), cutT, None)}
    risk = cfg.risk_per_trade
    dn, tn = list(D.dir_names), list(D.ds.names)
    run = lambda P_rows, ph: ex.run(D, P_rows, feat, {}, cfg, phases[ph][2])

    # rule scores over the whole sample (the scaling only changes values, not ranks)
    dscore = {}
    for g, nm, f, sg in RULES:
        x = sg * D.xd[:, dn.index(f)].astype(np.float64)
        dscore[(g, nm)] = (x, float(np.nanstd(x)) or 1.0)
    tscore = {}
    for nm, f in TOUCH_RULES:
        x = D.ds.x[:, tn.index(f)].astype(np.float64)
        tscore[nm] = (x, float(np.nanstd(x)) or 1.0)

    rows_ml, res, Ts = {}, [], {}
    for ph, (P, cut, _) in phases.items():
        T = run(sig_rows(P, cfg, cut), ph); Ts[(ph, "ML")] = T
        m = metrics(T, risk); say(f"[{ph}] ML base: {m['trades']} trades, {m['total R']:.2f}R, R/trade {m['R/trade']:.3f}")
        res.append({"phase": ph, "mode": "ML", "group": "ML", "rule": "ML base", **m})
        # group 0: random on exactly the real signal hours
        base = sig_rows(P, cfg, cut); rng = np.random.default_rng(12345)
        rr = []
        for i in range(N_RANDOM):
            R = base.copy(); R["side"] = rng.choice([-1, 1], size=len(R))
            rr.append(metrics(run(R, ph), risk))
        RD = pd.DataFrame(rr)
        pct = float((RD["R/trade"] < m["R/trade"]).mean() * 100)
        say(f"[{ph}] Random (100 seed, {len(base)} signals): mean R/trade {RD['R/trade'].mean():.3f}, 5-95% "
            f"[{RD['R/trade'].quantile(.05):.3f}, {RD['R/trade'].quantile(.95):.3f}]; mean total R {RD['total R'].mean():.1f} "
            f"[{RD['total R'].quantile(.05):.1f}, {RD['total R'].quantile(.95):.1f}]; ML higher than {pct:.0f}% of seeds; "
            f"DD_R mean {RD['DD_R'].mean():.1f}")
        RD.to_csv(OUT / f"random_{ph}.csv", index=False)
        res.append({"phase": ph, "mode": "A", "group": "0.Random", "rule": "mean 100 seed",
                    **{k: RD[k].mean() for k in ("trades", "R/trade", "total R", "DD_R", "R/DD", "equity x", "DD%")}})
        # group 4: LR
        lr = lr_scores(D, cfg, P, ph, say)
        T = run(sig_rows(with_scores(P, p_up=lr), cfg, cut), ph); Ts[(ph, "A", "4.LogReg", "LR")] = T
        res.append({"phase": ph, "mode": "A", "group": "4.LogReg", "rule": "LR C=1", **metrics(T, risk)})
        # groups 1-3, mode A and B
        for g, nm, _, _ in RULES:
            x, s = dscore[(g, nm)]
            pu = squash(x[P["sample"].to_numpy()], s)
            T = run(sig_rows(with_scores(P, p_up=pu), cfg, cut), ph); Ts[(ph, "A", g, nm)] = T
            res.append({"phase": ph, "mode": "A", "group": g, "rule": nm, **metrics(T, risk)})
            for tn_, (tx, ts) in tscore.items():
                pt = squash(tx[P["sample"].to_numpy()], ts)
                T = run(sig_rows(with_scores(P, p_up=pu, p_touch=pt), cfg, cut), ph); Ts[(ph, "B", g, f"{nm}|{tn_}")] = T
                res.append({"phase": ph, "mode": "B", "group": g, "rule": f"{nm}|touch={tn_}", **metrics(T, risk)})
    R = pd.DataFrame(res); R.to_csv(OUT / "all_results.csv", index=False)

    # representative of each group: chosen by R/trade on DEV (mode A)
    dev = R[(R.phase == "dev") & (R["mode"] == "A") & R.group.str[0].isin(list("1234"))]
    pick = dev.loc[dev.groupby("group")["R/trade"].idxmax()][["group", "rule"]]
    say("\nRepresentative of each group (chosen by R/trade on dev, mode A):\n" + pick.to_string(index=False))
    cols = ["group", "rule", "trades", "R/trade", "total R", "DD_R", "R/DD", "equity x", "DD%", "neg quarters"]
    for ph in ("dev", "test"):
        say(f"\n== {ph.upper()} — MODE A (ML touch + rule-based direction), all rules")
        say(R[(R.phase == ph) & (R["mode"].isin(["ML", "A"]))][cols].round(3).to_string(index=False))
        say(f"\n== {ph.upper()} — MODE B (rule-based touch + rule-based direction)")
        say(R[(R.phase == ph) & (R["mode"] == "B")][cols].round(3).to_string(index=False))
        say(f"\n== {ph.upper()} — R by year (mode A)")
        yc = ["group", "rule"] + [f"R_{y}" for y in (2022, 2023, 2024, 2025, 2026)]
        say(R[(R.phase == ph) & (R["mode"].isin(["ML", "A"]))][yc].round(3).to_string(index=False))

    # paired day-block bootstrap
    rng = np.random.default_rng(777); bt = []
    for ph in ("dev", "test"):
        Tm = Ts[(ph, "ML")]
        for key, T in Ts.items():
            if key[0] != ph or len(key) == 2:
                continue
            bt.append({"phase": ph, "mode": key[1], "group": key[2], "rule": key[3], **boot(Tm, T, rng)})
    B = pd.DataFrame(bt); B.to_csv(OUT / "bootstrap.csv", index=False)
    sel = B.merge(pick, on=["group", "rule"]).query("mode == 'A'")
    for ph in ("dev", "test"):
        say(f"\n== {ph.upper()} bootstrap (ML - baseline, total R, {BLOCK}-day blocks, {N_BOOT} draws) — representative of each group")
        say(sel[sel.phase == ph][["group", "rule", "dR_total", "ci_lo", "ci_hi", "P_ml_gt"]].round(3).to_string(index=False))
        say(f"\n== {ph.upper()} bootstrap — all mode A")
        say(B[(B.phase == ph) & (B["mode"] == "A")][["group", "rule", "dR_total", "ci_lo", "ci_hi", "P_ml_gt"]].round(3).to_string(index=False))
        say(f"\n== {ph.upper()} bootstrap — all mode B")
        say(B[(B.phase == ph) & (B["mode"] == "B")][["group", "rule", "dR_total", "ci_lo", "ci_hi", "P_ml_gt"]].round(3).to_string(index=False))

    # group 5: Buy & Hold
    t_dev0, t_test0 = pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")
    say("\n== Buy & Hold BTC (100% of capital, no leverage) vs the strategy (1% risk/trade)")
    for ph, a, b in (("dev", t_dev0, t_test0), ("test", t_test0, sr)):
        bh = buy_hold(a, b); m = metrics(Ts[(ph, "ML")], risk)
        say(f"[{ph}] B&H {a.date()} -> {b.date()}: equity x{bh['equity x']:.3f}, DD {bh['DD%']:.1f}%, (profit)/DD {bh['profit/DD']:.2f} | "
            f"ML: equity x{m['equity x']:.3f}, DD {m['DD%']:.1f}%, (profit)/DD {(m['equity x']-1)/(m['DD%']/100):.2f}")
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

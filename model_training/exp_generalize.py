"""Generalisation test: the LOCKED BTC strategy applied unchanged to another asset (default ETHUSDT).

Nothing is tuned on the new asset. Only data paths, the output directory, data_start and the first walk-forward quarter change
(ETH positioning data starts 2021-12-01, so the first quarter is 2023Q3 = ~11 months of training, the same budget as BTC's first fold).
The code path is the one used for BTC: st.walk_forward_blend('dev' for 2023Q3-2024Q4, 'test' for 2025Q1-latest), then ex.run.

Stages
  train  walk-forward training (5 seeds x XGB + LSTM per quarter), cached in <out_dir>/folds (resumable, long)
  eval   evaluation + baselines from the cache (fast)
  all    train then eval (default)

Pre-registered reading (fixed before any ETH result was seen), on the whole evaluation window (dev + test parts):
  SUPPORTS generalisation : R/trade > 0, week-block bootstrap 95% CI lower bound > 0, and R/trade above the 95th percentile of the
                            100 random-side runs on the same signal hours.
  INCONCLUSIVE            : R/trade > 0 but the CI contains 0 (or not above the random 95th percentile).
  BTC-SPECIFIC            : R/trade <= 0.
All baselines (random, 10 rules, logistic regression) are reported, none is selected on ETH.

    python model_training/exp_generalize.py                       # ETHUSDT, train + eval
    python model_training/exp_generalize.py --stage eval
    python model_training/exp_generalize.py --symbol SOLUSDT --data-start 2021-12-01 --first-dev-quarter 2023Q3
"""
from __future__ import annotations
import argparse, os, sys
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))
import strategy_h1 as st
import exp_exec_variants as ex
import exp_baselines as eb

N_RANDOM, N_BOOT = 100, 10_000


def make_cfg(a):
    base = st.load_locked(str(ROOT / "artifacts" / "1h_strategy_v2" / "config_locked.json"))
    s = a.symbol.upper()
    return replace(base, csv_5m=f"historical_data/{s}_5m_all.csv", positioning_csv=f"historical_data/{s}_positioning_5m.csv",
                   funding_csv=f"historical_data/{s}_funding.csv", output_dir=a.out_dir or f"artifacts/{s.lower()}_h1_v2",
                   data_start=a.data_start, first_dev_quarter=a.first_dev_quarter)


def boot_weeks(T: pd.DataFrame, seed: int = 1) -> dict:
    """Week-block bootstrap of R/trade (weeks resampled with replacement)."""
    wk = pd.to_datetime(T.t_ns, utc=True).dt.tz_localize(None).dt.to_period("W")
    g = pd.DataFrame({"wk": wk, "R": T.R.to_numpy()}).groupby("wk").R.agg(["sum", "count"])
    S, C = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), size=(N_BOOT, len(g)))
    r = S[idx].sum(axis=1) / C[idx].sum(axis=1)
    return {"ci_lo": float(np.percentile(r, 2.5)), "ci_hi": float(np.percentile(r, 97.5)), "P_gt0": float((r > 0).mean())}


def stats(T: pd.DataFrame, cfg, name: str, years) -> dict:
    if not len(T):
        return {"name": name, "trades": 0}
    s = st.summarize(T, st.equity_curve(T, cfg.risk_per_trade))
    return {"name": name, "trades": s["trades"], "R_per_trade": s["R_per_trade"], "total_R": s["total_R"],
            "win": s["win_rate"], "long": s["long_share"], "max_dd_R": s["max_dd_R"],
            "R/DD": s["total_R"] / s["max_dd_R"] if s["max_dd_R"] > 0 else np.nan, "equity_x": s["equity_multiple"],
            "max_dd_pct": s["max_dd_pct"], "neg_quarters": f"{s['negative_quarters']}/{s['quarters']}", **ex.year_R(T, years)}


def buy_hold(cfg, t0, t1) -> dict:
    df = pd.read_csv(ROOT / cfg.csv_5m, usecols=["open_time_ms", "close"])
    t = pd.to_datetime(df.open_time_ms, unit="ms", utc=True)
    c = df.close.to_numpy(float)[(t >= t0) & (t < t1)]
    dd = float(((np.maximum.accumulate(c) - c) / np.maximum.accumulate(c)).max())
    return {"equity_x": float(c[-1] / c[0]), "max_dd_pct": dd * 100}


def train(D, cfg, say, out):
    for phase in ("dev", "test"):
        P, R = st.walk_forward_blend(D, cfg, phase, log=say)
        R.to_csv(out / f"fold_report_{phase}.csv", index=False)
        say(f"{phase}: {len(P)} signal-window rows, quarters {sorted(P.fold.unique())}")


def evaluate(D, cfg, a, say, out):
    feat = ex.feature_table(D)
    dev_end = st._ns(cfg.dev_end)
    risk = cfg.risk_per_trade
    ph = {"dev": (ex.load_P(D, cfg, "dev", say), dev_end), "test": (ex.load_P(D, cfg, "test", say), None)}
    years = tuple(range(int(cfg.first_dev_quarter[:4]), 2027))
    run = lambda R, p: ex.run(D, R, feat, {}, cfg, ph[p][1])
    both = lambda d: pd.concat([d["dev"], d["test"]]).sort_values("t_ns", kind="stable").reset_index(drop=True)
    seeds = [f"_s{s}" for s in cfg.seeds]

    # ---- ML (locked config)
    Tm = {p: run(ex.signal_rows(P, cfg), p) for p, (P, _) in ph.items()}
    Tm["all"] = both(Tm)
    rows = [stats(Tm[k], cfg, k, years) for k in ("dev", "test", "all")]
    for r, k in zip(rows, ("dev", "test", "all")):
        r.update(boot_weeks(Tm[k]) if len(Tm[k]) else {})
    S = pd.DataFrame(rows); S.to_csv(out / "ml_summary.csv", index=False)
    say("\n== Locked strategy on", cfg.csv_5m.split("/")[-1].split("_")[0], "(no tuning)")
    say(S.round(3).to_string(index=False))
    Tm["all"].to_csv(out / "trades_all.csv", index=False)

    # ---- seeds
    sd = []
    for s in seeds:
        T = both({p: run(ex.signal_rows(P, cfg, s), p) for p, (P, _) in ph.items()})
        sd.append({"seed": s, "trades": len(T), "R_per_trade": float(T.R.mean()), "total_R": float(T.R.sum())})
    SD = pd.DataFrame(sd); SD.to_csv(out / "seeds.csv", index=False)
    say("\n== Single seeds (whole window)"); say(SD.round(3).to_string(index=False))

    # ---- random side on the real signal hours
    rr = []
    for i in range(N_RANDOM):
        rng = np.random.default_rng(12345 + i)
        parts = {}
        for p, (P, _) in ph.items():
            R = ex.signal_rows(P, cfg); R["side"] = rng.choice([-1, 1], size=len(R)); parts[p] = run(R, p)
        T = both(parts); rr.append({"seed": i, "trades": len(T), "R_per_trade": float(T.R.mean()), "total_R": float(T.R.sum())})
    RD = pd.DataFrame(rr); RD.to_csv(out / "random.csv", index=False)
    r95 = float(RD.R_per_trade.quantile(0.95)); ml = float(Tm["all"].R.mean())
    say(f"\n== Random side ({N_RANDOM} runs, same hours): R/trade mean {RD.R_per_trade.mean():.3f}, 5-95% "
        f"[{RD.R_per_trade.quantile(.05):.3f}, {r95:.3f}]; ML above {(RD.R_per_trade < ml).mean() * 100:.0f}% of runs")

    # ---- rule baselines + LR (touch ML, direction replaced), all fixed in advance
    dn = list(D.dir_names)
    base_res, Tb = [], {}
    lr = {p: eb.lr_scores(D, cfg, P, p, lambda *x: None) for p, (P, _) in ph.items()}
    cands = [("4.LogReg", "LR C=1", None)] + [(g, nm, (f, sg)) for g, nm, f, sg in eb.RULES]
    for g, nm, spec in cands:
        parts = {}
        for p, (P, _) in ph.items():
            if spec is None:
                pu = lr[p]
            else:
                x = spec[1] * D.xd[:, dn.index(spec[0])].astype(np.float64)
                pu = eb.squash(x[P["sample"].to_numpy()], float(np.nanstd(x)) or 1.0)
            parts[p] = run(ex.signal_rows(eb.with_scores(P, p_up=pu), cfg), p)
        T = both(parts); Tb[(g, nm)] = T
        base_res.append({"group": g, "rule": nm, **{k: v for k, v in stats(T, cfg, nm, years).items() if k != "name"}})
    B = pd.DataFrame(base_res)
    rng = np.random.default_rng(777)
    bt = [{"group": g, "rule": nm, **eb.boot(Tm["all"], T, rng)} for (g, nm), T in Tb.items()]
    B = B.merge(pd.DataFrame(bt), on=["group", "rule"]); B.to_csv(out / "baselines.csv", index=False)
    say("\n== Baselines on the same asset/window (touch from ML, direction replaced); dR = ML - baseline total R, daily-block bootstrap")
    say(B[["group", "rule", "trades", "R_per_trade", "total_R", "R/DD", "dR_total", "ci_lo", "ci_hi", "P_ml_gt"]].round(3).to_string(index=False))

    # ---- context: buy & hold and barrier clipping in the window
    t0 = pd.Period(cfg.first_dev_quarter, "Q").start_time.tz_localize("UTC")
    t1 = pd.to_datetime(D.ds.timestamp_ns[-1], utc=True)
    bh = buy_hold(cfg, t0, t1)
    ts = np.asarray(D.ds.timestamp_ns, np.int64); b = np.asarray(D.ds.barrier_pct, float)[ts >= st._ns(t0)]
    say(f"\n== Context: buy&hold {t0.date()} -> {t1.date()}: x{bh['equity_x']:.2f}, max DD {bh['max_dd_pct']:.1f}% | "
        f"barrier b: mean {b.mean() * 100:.2f}%, at 1% floor {np.mean(b <= 0.0100001) * 100:.1f}%, at 5% cap {np.mean(b >= 0.0499999) * 100:.1f}% "
        f"(BTC full sample: floor 17.2%, cap 0.3%)")

    # ---- pre-registered verdict
    A = S[S.name == "all"].iloc[0]
    ok = bool(A.R_per_trade > 0 and A.ci_lo > 0 and ml > r95)
    verdict = "SUPPORTS generalisation" if ok else ("BTC-SPECIFIC (R/trade <= 0)" if A.R_per_trade <= 0 else "INCONCLUSIVE")
    say(f"\nPre-registered verdict: {verdict}  [R/trade {A.R_per_trade:.3f}, CI95 [{A.ci_lo:.3f}, {A.ci_hi:.3f}], random 95th pct {r95:.3f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="ETHUSDT")
    ap.add_argument("--stage", choices=("train", "eval", "all"), default="all")
    ap.add_argument("--data-start", default="2021-12-01")
    ap.add_argument("--first-dev-quarter", default="2023Q3")
    ap.add_argument("--out-dir", default="", help="artifacts directory (default artifacts/<symbol>_h1_v2)")
    ap.add_argument("--results-dir", default="", help="where reports go (default <out-dir>/exp_generalize)")
    a = ap.parse_args()
    os.chdir(ROOT)
    cfg = make_cfg(a)
    out = Path(a.results_dir or Path(cfg.output_dir) / "exp_generalize"); out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); lines.append(s)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    D = st.build(cfg, log=say)
    say(f"{a.symbol}: {len(D.ds.timestamp_ns)} samples, {pd.to_datetime(D.ds.timestamp_ns[0], utc=True):%Y-%m-%d} -> "
        f"{pd.to_datetime(D.ds.timestamp_ns[-1], utc=True):%Y-%m-%d}; config = locked BTC config, data_start {cfg.data_start}, "
        f"first quarter {cfg.first_dev_quarter}, output {cfg.output_dir}")
    if a.stage in ("train", "all"):
        train(D, cfg, say, out)
    if a.stage in ("eval", "all"):
        evaluate(D, cfg, a, say, out)
        (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

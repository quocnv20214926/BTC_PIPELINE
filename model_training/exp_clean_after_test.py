"""The dev-leading blend (z-scored XGB + LSTM + TabM) on the period after the test (2026-10-08 -> end of data), next to
the deployed blend through the identical pipeline. Fixed before the run: the headline is R per trade after fees; about
40 trades cannot separate the two; whatever comes out is reported and no configuration is changed because of it.
XGB / LSTM predictions come from the live 2026Q4 bundle. No TabM predictions exist for these hours, so the 2026Q4 TabM
direction fold is trained again on the same split into exp_clean_after_test/ (the folds cache is never written).
    python model_training/exp_clean_after_test.py
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import backtest_recent as br  # noqa: E402
import exp_clean_config as cc  # noqa: E402
import exp_exec_variants as ex  # noqa: E402
import nn_models  # noqa: E402
import sensitivity as sv  # noqa: E402
import strategy_h1 as st  # noqa: E402

OUT = ex.V2 / "exp_clean_after_test"


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say)
    ds = D.ds
    feat = ex.feature_table(D)
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    recent0 = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    pos = pd.read_csv(cfg.positioning_csv, usecols=["open_time_ms", "m_ok"])
    pos_end = int(pos.open_time_ms[pos.m_ok == 1].max()) * 1_000_000
    t_all = ds.timestamp_ns.astype(np.int64)
    q = pd.Period("2026Q4", "Q")
    sp = st.fold_split(D, q, cfg)
    win = sp["window"][t_all[sp["window"]] + ex.H_NS <= pos_end + 300_000_000_000]
    say(f"2026Q4 window: {len(win)} hours, {pd.Timestamp(t_all[win[0]], tz='UTC')} -> {pd.Timestamp(t_all[win[-1]], tz='UTC')}")

    # ------------------------------------------------------------ predictions of the three direction models
    b = st.load_bundle(str(ex.V2 / "models_final.joblib"))
    assert len(b["models"]) == len(cfg.seeds)
    p_touch, p_up = [], {k: [] for k in ("xgb", "lstm", "tabm")}
    for i, s in enumerate(cfg.seeds):
        one = {**b, "models": [b["models"][i]]}
        pt, pu = br.predict({**one, "direction_blend": {"xgb": 1.0}}, D, win)
        _, pl = br.predict({**one, "direction_blend": {"lstm": 1.0}}, D, win)
        p_touch.append(pt); p_up["xgb"].append(pu); p_up["lstm"].append(pl)
        f = OUT / f"tabm_2026Q4_s{s}.npz"
        if f.exists():
            pm = np.load(f)["p_up"]
        else:
            c = replace(cfg, model_kind="tabm")
            dm = nn_models.fit_direction_nn(D, sp, c, s)
            pm = nn_models.scores(dm.predict_proba(sp["window"]))[0].astype(np.float32)
            np.savez_compressed(f, p_up=pm, n_train=len(sp["train"]))
            say(f"  trained TabM direction, seed {s}")
        p_up["tabm"].append(pm[:len(win)].astype(np.float64))

    # reproduction checks against the cached folds
    folds = Path(cfg.output_dir) / "folds"
    check = {}
    for k, prefix in (("xgb", ""), ("lstm", "lstm_"), ("tabm", "tabm_")):
        old = [np.load(folds / f"{prefix}test_2026Q4_s{s}.npz")["p_up"].astype(np.float64) for s in cfg.seeds]
        n = min(len(old[0]), len(win))
        d = np.abs(np.mean(p_up[k], axis=0)[:n] - np.mean(old, axis=0)[:n])
        before = t_all[win[:n]] < recent0.value
        check[k] = float(d[before].max())
        say(f"  {k}: new vs cached p_up: {before.sum()} hours before the end of the test max |diff| {d[before].max():.2e}, "
            f"mean {d[before].mean():.2e}; {(~before).sum()} cached hours after it: max {d[~before].max() if (~before).any() else 0:.2e}, "
            f"{int((d[~before] > 1e-5).sum())} differ (positioning data revised since the cache was made)")
    if max(check["xgb"], check["lstm"]) > 1e-4:
        raise SystemExit("the bundle does not reproduce the cached XGB / LSTM predictions up to the end of the test")

    frames = {}
    for k in p_up:
        F = pd.DataFrame({"fold": str(q), "sample": win, "t_ns": t_all[win], "close": ds.close[win], "b": ds.barrier_pct[win],
                          "y_touch": ds.labels["y_touch"][win], "first": ds.labels["first"][win],
                          "is_test": t_all[win] >= sp["test_start_ns"], "p_touch": np.mean(p_touch, axis=0).astype(np.float32)})
        for i, s in enumerate(cfg.seeds):
            F[f"p_touch_s{s}"], F[f"p_up_s{s}"] = p_touch[i].astype(np.float32), p_up[k][i].astype(np.float32)
        F["p_up"] = np.mean(p_up[k], axis=0).astype(np.float32)
        frames[k] = F

    # ------------------------------------------------------------ test trades + after-test trades, one portfolio
    quiet = lambda *a: None  # noqa: E731
    test_models = cc.load_models(D, cfg, "test", quiet)
    suffixes = [""] + [f"_s{s}" for s in cfg.seeds]
    funding = pd.read_csv(cfg.funding_csv)
    obs_end = pd.Timestamp(int(t_all[win[-1]]) + ex.H_NS, tz="UTC")
    days = int(round((obs_end - recent0).total_seconds() / 86400))
    test_window = ("2025-01-01", str((recent0.floor("D") + pd.Timedelta(days=1)).date()))
    after_window = (str(recent0.floor("D").date()), str((obs_end.floor("D") + pd.Timedelta(days=2)).date()))
    results, after = [], {}
    for label, name in (("dev-leading (clean)", cc.CLEAN), ("deployed", cc.DEPLOYED)):
        w, mode = cc.variants()[name]
        for suf in suffixes:
            tr = ex.signal_rows(cc.blend(test_models, w, mode, suffixes), cfg, suf)
            tr = tr[tr.t_ns < recent0.value]
            new = ex.signal_rows(cc.blend(frames, w, mode, suffixes), cfg, suf)
            new = new[new.t_ns >= recent0.value]
            cols = ["t_ns", "b", "side", "sample"]
            T = ex.run(D, pd.concat([tr[cols], new[cols]], ignore_index=True), feat, {}, cfg)
            t_test, A = T[T.t_ns < recent0.value], T[T.t_ns >= recent0.value].reset_index(drop=True)
            if suf == "":
                Ws = sv.window_totals(t_test, *test_window, days=days)
                after[label] = A
                s = st.summarize(A, st.equity_curve(A, cfg.risk_per_trade))
                fc = sv.funding_cost_R(A, funding)
                results.append({"config": label, "signals": len(new), "trades": len(A), "win": s["win_rate"],
                                "R_per_trade": s["R_per_trade"], "total_R": s["total_R"], "max_dd_R": s["max_dd_R"],
                                "long": s["long_share"], "R_per_trade_after_funding": float((A.R - fc).mean()),
                                "test_trades": len(t_test), "test_R_per_trade": float(t_test.R.mean()),
                                "windows_at_or_below_pct": float((Ws.total_R <= A.R.sum()).mean() * 100),
                                "window_median_R": float(Ws.total_R.median())})
                A.to_csv(OUT / f"trades_{'clean' if name == cc.CLEAN else 'deployed'}.csv", index=False)
            else:
                results[-1][f"R_per_trade{suf}"] = float(A.R.mean()) if len(A) else np.nan
    R = pd.DataFrame(results).set_index("config")
    R.to_csv(OUT / "after_test.csv")
    say(f"\n== After the test ({recent0:%Y-%m-%d %H:%M} -> {obs_end:%Y-%m-%d %H:%M} UTC, {days} days)")
    say(R.T.to_string(float_format=lambda v: f"{v:.3f}"))
    d = sv.paired_block_bootstrap(after["dev-leading (clean)"], after["deployed"], *after_window)
    say("\nclean minus deployed, 7-day block bootstrap on the after-test calendar (few blocks: rough):")
    say("  " + ", ".join(f"{k} {v:.3f}" for k, v in d.items()))
    A = after["dev-leading (clean)"].R.to_numpy()
    say(f"standard error of the clean mean R per trade: {A.std(ddof=1) / np.sqrt(len(A)):.3f}")
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

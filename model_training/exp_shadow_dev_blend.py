"""Shadow run: the blend that led on dev (z-scored XGB + LSTM + TabM, 1/3 each) next to the deployed blend on the newest data.

Question: did the dev-leading blend trade while production was silent, and with what result?
Both blends use the live 2026Q4 bundle for Touch, XGB and LSTM. The bundle has no TabM, so the 2026Q4 TabM direction fold is
trained again on the same split (labels end before 2026Q4). Nothing in the bundle, the folds cache or production is changed.
Descriptive only: a few weeks of trades cannot rank the two blends, and no configuration is changed because of the result.

Refresh the data first, then run from the BTC_PIPELINE root:
    python collect_historical.py
    python collect_positioning.py
    python model_training/exp_shadow_dev_blend.py
Output: artifacts/1h_strategy_v2/exp_shadow_dev_blend/{report.txt, signals.csv, trades.csv, tabm_2026Q4_s*.npz}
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
import strategy_h1 as st  # noqa: E402

OUT = ex.V2 / "exp_shadow_dev_blend"
BLENDS = {"dev-leading": cc.CLEAN, "deployed": cc.DEPLOYED}
PERIOD_FROM = "2026-11-01"
SILENT_FROM = "2026-12-07 14:00"        # the hour after the last signal of the deployed blend


def tabm_scores(D, sp, cfg, seed: int, n: int, say) -> np.ndarray:
    """p_up of the TabM direction fold on the window; trained once, trained again only when the window has grown."""
    f = OUT / f"tabm_{sp['q']}_s{seed}.npz"
    if f.exists():
        p = np.load(f)["p_up"]
        if len(p) >= n:
            return p[:n].astype(np.float64)
    model = nn_models.fit_direction_nn(D, sp, replace(cfg, model_kind="tabm"), seed)
    p = nn_models.scores(model.predict_proba(sp["window"]))[0].astype(np.float32)
    np.savez_compressed(f, p_up=p)
    say(f"  trained TabM direction, seed {seed}, best epoch {model.best_epoch:.0f}")
    return p[:n].astype(np.float64)


def summary(T: pd.DataFrame) -> dict:
    c = np.r_[0.0, T.R.cumsum()] if len(T) else np.zeros(1)
    return {"trades": len(T), "long": int((T.side > 0).sum()) if len(T) else 0, "wins": int((T.R > 0).sum()) if len(T) else 0,
            "R_per_trade": T.R.mean() if len(T) else np.nan, "total_R": c[-1], "max_dd_R": (np.maximum.accumulate(c) - c).max()}


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    b = st.load_bundle(ex.V2 / "models_final.zip")
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say)
    ds, feat = D.ds, ex.feature_table(D)
    if list(ds.names) != b["touch_names"] or list(D.dir_names) != b["dir_names"] or len(b["models"]) != len(cfg.seeds):
        raise SystemExit("features or seeds differ from the bundle")
    pos = pd.read_csv(cfg.positioning_csv, usecols=["open_time_ms", "m_ok"])
    pos_end = int(pos.open_time_ms[pos.m_ok == 1].max()) * 1_000_000
    t_all = ds.timestamp_ns.astype(np.int64)
    sp = st.fold_split(D, pd.Period("2026Q4", "Q"), cfg)
    win = sp["window"][t_all[sp["window"]] + ex.H_NS <= pos_end + 300_000_000_000]
    t = t_all[win]

    # one prediction table per direction model
    p_touch, p_up = [], {k: [] for k in ("xgb", "lstm", "tabm")}
    for i, s in enumerate(cfg.seeds):
        one = {**b, "models": [b["models"][i]]}
        pt, px = br.predict({**one, "direction_blend": {"xgb": 1.0}}, D, win)
        _, pl = br.predict({**one, "direction_blend": {"lstm": 1.0}}, D, win)
        p_touch.append(pt)
        for k, v in (("xgb", px), ("lstm", pl), ("tabm", tabm_scores(D, sp, cfg, s, len(win), say))):
            p_up[k].append(v)
    base = pd.DataFrame({"fold": "2026Q4", "sample": win, "t_ns": t, "close": ds.close[win], "b": ds.barrier_pct[win],
                         "y_touch": ds.labels["y_touch"][win], "first": ds.labels["first"][win],
                         "is_test": t >= sp["test_start_ns"]})
    suffixes = [""] + [f"_s{s}" for s in cfg.seeds]
    frames = {}
    for k in p_up:
        F = base.copy()
        for suf, pt, pu in zip(suffixes, [np.mean(p_touch, axis=0), *p_touch], [np.mean(p_up[k], axis=0), *p_up[k]]):
            F[f"p_touch{suf}"], F[f"p_up{suf}"] = pt, pu
        frames[k] = F

    # the deployed blend must agree with the prediction history that production started from
    H = b["history"].drop_duplicates("t_ns", keep="last").set_index("t_ns")
    P0 = cc.blend(frames, *cc.variants()[cc.DEPLOYED], suffixes).set_index("t_ns")
    both = P0.index.intersection(H.index)
    say(f"deployed p_up vs bundle history: {len(both)} hours, max |diff| {np.abs(P0.p_up[both] - H.p_up[both]).max():.4f}")

    end = pd.Timestamp(int(t[-1]) + ex.H_NS, tz="UTC")
    silent = pd.Timestamp(SILENT_FROM, tz="UTC")
    start = pd.Timestamp(PERIOD_FROM, tz="UTC")
    periods = {f"{start:%m-%d} -> {end:%m-%d}": (start, end),
               f"production silent {silent:%m-%d} -> {end:%m-%d}": (silent, end)}
    say(f"data to {end:%Y-%m-%d %H:%M} UTC")
    signals, trades, rows, per_seed = [], [], [], []
    for label, name in BLENDS.items():
        P = cc.blend(frames, *cc.variants()[name], suffixes)
        for suf in suffixes:
            S = ex.signal_rows(P, cfg, suf)
            T = ex.run(D, S[["t_ns", "b", "side", "sample"]].reset_index(drop=True), feat, {}, cfg)
            for period, (a, z) in periods.items():
                s, u = (X[(X.t_ns >= a.value) & (X.t_ns < z.value)] for X in (S, T))
                if suf:
                    per_seed.append({"period": period, "blend": label, "seed": suf[2:], "signals": len(s), "total_R": u.R.sum()})
                else:
                    rows.append({"period": period, "blend": label, "signals": len(s), **summary(u)})
            if suf == "":
                signals.append(S.assign(blend=label))
                trades.append(T.assign(blend=label))
    S, T = pd.concat(signals, ignore_index=True), pd.concat(trades, ignore_index=True)
    S.insert(0, "hour_utc", pd.to_datetime(S.t_ns, utc=True))
    S.to_csv(OUT / "signals.csv", index=False)
    T.to_csv(OUT / "trades.csv", index=False)
    say("\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    say("\nsingle seeds: signals / total R\n" + pd.DataFrame(per_seed).assign(
        v=lambda x: x.signals.astype(str) + " / " + x.total_R.map("{:+.1f}".format)).pivot(
        index=["period", "blend"], columns="seed", values="v").to_string())
    new = T[T.t_ns >= silent.value]
    say("\ntrades while production was silent:\n" + (new[["blend", "signal_time", "side_name", "entry", "exit", "result", "R"]]
                                                      .round(3).to_string(index=False) if len(new) else "none"))
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

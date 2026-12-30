"""Rebuild every trading table that depends on the locked trading parameters from the cached walk-forward predictions (no training).
Run it after a change of a trading parameter in config_locked.json, before the exp_*.py scripts.

    python model_training/rebuild_from_folds.py
Output (artifacts/1h_strategy_v2): dev/, test_walkforward/, test_frozen/, backtest_trades.csv, grid_dev.csv,
compare_models/cross_touch_direction.csv, exp_direction_blend/blend_results.csv, exp_direction_2class/reselected.csv,
exp_touch_gate/B_reselected.csv, exp_lstm_overfit/hyperparam_robustness.csv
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

import exp_clean_config as cc  # noqa: E402
import exp_exec_variants as ex  # noqa: E402
import strategy_h1 as st  # noqa: E402

LSTM_VARIANTS = {"seq 24, hidden 64": {}, "hidden 32, proj 32, dropout 0.3": {"hidden": 32, "in_proj": 32, "dropout": 0.3},
                 "seq 12": {"seq_len": 12}, "seq 48": {"seq_len": 48}, "weight decay 1e-3": {"weight_decay": 1e-3}}


def load(D, cfg, phase: str, prefix: str = "", seeds=None, cut_ns: int | None = None) -> pd.DataFrame:
    """Cached predictions of one model family; a fold cached before the last data refresh covers the first hours of its window."""
    import nn_models  # noqa: F401  (the parameter hash of the cache names)
    ds, lab, seeds = D.ds, D.ds.labels, seeds or cfg.seeds
    qs = st.quarters(cfg, phase, D)
    end = min(st._ns((qs[1] + 1).start_time), int(ds.timestamp_ns.max()) + 1) if phase == "frozen" else None
    frames = []
    for q in qs[:1] if phase == "frozen" else qs:
        sp = st.fold_split(D, q, cfg, end)
        z = [np.load(Path(cfg.output_dir) / "folds" / f"{prefix}{phase}_{q}_s{s}.npz") for s in seeds]
        w = sp["window"][:min(len(x["p_up"]) for x in z)]
        t = ds.timestamp_ns[w]
        F = pd.DataFrame({"fold": str(q), "sample": w, "t_ns": t, "label_end_ns": ds.label_end_ns[w], "close": ds.close[w],
                          "b": ds.barrier_pct[w], "y_touch": lab["y_touch"][w], "first": lab["first"][w],
                          "is_test": (t >= sp["test_start_ns"]) & (t < sp["test_end_ns"])})
        for c in ("p_touch", "p_up", "p_dtouch"):
            if c in z[0].files:
                for s, x in zip(seeds, z):
                    F[f"{c}_s{s}"] = x[c][:len(w)]
                F[c] = np.mean([x[c][:len(w)] for x in z], axis=0)
        frames.append(F)
    P = pd.concat(frames, ignore_index=True)
    return P[P.t_ns < cut_ns].reset_index(drop=True) if cut_ns else P


def with_direction(P: pd.DataFrame, Q: pd.DataFrame) -> pd.DataFrame:
    """Touch of P, direction of Q, on the hours that both have."""
    cols = [c for c in Q.columns if c.startswith(("p_up", "p_dtouch"))]
    return P.drop(columns=[c for c in P.columns if c.startswith(("p_up", "p_dtouch"))]).merge(
        Q[["fold", "t_ns", *cols]], on=["fold", "t_ns"], how="inner", validate="one_to_one")


def gate(P: pd.DataFrame, col: str | None) -> pd.DataFrame:
    Q = P.copy()
    for c in [c for c in P.columns if c == "p_touch" or c.startswith("p_touch_s")]:
        Q[c] = 1.0 if col is None else P[c.replace("p_touch", col)]
    return Q


def row(D, name, c, P_dev, P_test) -> dict:
    out = {"name": name, **{a: getattr(c, a) for a in st.GRID}}
    for ph, P in (("dev", P_dev), ("test", P_test)):
        s = st.evaluate(D, P, c, ph)["summary"]
        S = st.seed_table(D, P, c, ph)["R/trade"]
        out.update({f"{ph}_trades": s["trades"], f"{ph}_R": s["R_per_trade"], f"{ph}_total_R": s["total_R"], f"{ph}_seed_mean": S["seed mean"],
                    f"{ph}_seed_std": S["std seed"], f"{ph}_worst_seed": S["worst seed"], f"{ph}_dd_pct": s["max_dd_pct"],
                    f"{ph}_timeout": s["timeout_share"]})
    return out


def main():
    os.chdir(ROOT)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg)
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv", usecols=["t_ns"])
    cut = int(W.t_ns.iloc[-1]) + ex.H_NS                                   # end of the locked test period
    get = lambda ph, prefix="", seeds=None: load(D, cfg, ph, prefix, seeds, None if ph == "dev" else cut)  # noqa: E731
    P = {(k, ph): get(ph, p) for k, p in (("xgb", ""), ("lstm", "lstm_"), ("tabm", "tabm_")) for ph in ("dev", "test")}
    mix = lambda ph: st.blend_direction({"xgb": P["xgb", ph], "lstm": P["lstm", ph]}, cfg.direction_blend)  # noqa: E731

    # the locked strategy
    fx, fl = get("frozen"), get("frozen", "lstm_")
    for name, ph, X in (("dev", "dev", mix("dev")), ("test_walkforward", "test", mix("test")),
                        ("test_frozen", "frozen", st.blend_direction({"xgb": fx, "lstm": fl}, cfg.direction_blend))):
        r = st.evaluate(D, X, cfg, ph)
        st.save_result(r, cfg, name)
        st.seed_table(D, X, cfg, ph).to_csv(ex.V2 / name / "seeds.csv")
        s = r["summary"]
        print(f"{name}: {s['trades']} trades, {s['R_per_trade']:+.4f} R/trade, {s['total_R']:+.2f} R, DD {s['max_dd_R']:.2f} R")
        if name == "test_walkforward":
            T = r["trades"]
            cols = ["signal_time", "entry_time", "exit_time", "side_name", "side", "entry", "exit", "b", "p_touch", "p_up", "maker",
                    "result", "R_gross", "R", "fold"]
            T[cols].to_csv(ex.V2 / "backtest_trades.csv", index=False)
    G = st.grid_search(D, P["xgb", "dev"], replace(cfg, locked_from=""))
    G.to_csv(ex.V2 / "grid_dev.csv", index=False)
    print("best grid cell (XGB):", st.select_best(G)[list(st.GRID)].to_dict())
    Gb = st.grid_search(D, mix("dev"), replace(cfg, locked_from=""))
    print("best grid cell (blend):", st.select_best(Gb)[list(st.GRID)].to_dict())

    # touch of one family with the direction of another
    X = pd.DataFrame([{"touch": a, "direction": b, **row(D, f"{a}+{b}", cfg, *(with_direction(P[a, ph], P[b, ph]) for ph in ("dev", "test")))}
                      for a in ("xgb", "tabm", "lstm") for b in ("xgb", "tabm", "lstm")])
    X.to_csv(ex.V2 / "compare_models" / "cross_touch_direction.csv", index=False)

    # direction blends
    suf = [""] + [f"_s{s}" for s in cfg.seeds]
    rows = []
    for name, spec in cc.variants().items():
        B = []
        for ph in ("dev", "test"):
            fr = {k: P[k, ph] for k in ("xgb", "lstm", "tabm")}
            n = {q: min(int((f.fold == q).sum()) for f in fr.values()) for q in fr["xgb"].fold.unique()}
            fr = {k: f[f.groupby("fold").cumcount() < f.fold.map(n)].reset_index(drop=True) for k, f in fr.items()}
            B.append(cc.blend(fr, *spec, suf))
        rows.append(row(D, name, cfg, *B))
    pd.DataFrame(rows).to_csv(ex.V2 / "exp_direction_blend" / "blend_results.csv", index=False)

    # direction label x gate order, and the touch gate: trading parameters selected again on dev
    def reselect(folder, name, slug, base, Pd, Pt, grid=None):
        Gx = st.grid_search(D, Pd, replace(base, locked_from=""), grid)
        Gx.to_csv(ex.V2 / folder / f"grid_dev_{slug}.csv", index=False)
        c = st.lock_config(replace(base, locked_from=""), st.select_best(Gx), Gx, path=str(ex.V2 / folder / f"config_locked_{slug}.json"))
        return row(D, name, c, Pd, Pt)

    rows = []
    for lab in ("3class", "ret8", "tb_sign"):
        Z = {ph: P["xgb", ph] if lab == "3class" else with_direction(P["xgb", ph], get(ph, f"dir_{lab}_")) for ph in ("dev", "test")}
        rows += [reselect("exp_direction_2class", f"{lab} | {go}", f"{lab}_{go}", replace(cfg, direction_label=lab, gate_order=go), Z["dev"], Z["test"])
                 for go in ("touch_first", "dir_first")]
    L = pd.DataFrame(rows)
    L.to_csv(ex.V2 / "exp_direction_2class" / "reselected.csv", index=False)
    rows = [reselect("exp_touch_gate", n, s, cfg, gate(P["xgb", "dev"], c), gate(P["xgb", "test"], c), g) for n, s, c, g in (
        ("touch + direction", "touch_direction", "p_touch", None), ("direction self-gate", "direction_selfgate", "p_dtouch", None),
        ("direction only", "direction_only", None, {**st.GRID, "touch_top": (1.0,)}))]
    TG = pd.DataFrame(rows)
    TG.to_csv(ex.V2 / "exp_touch_gate" / "B_reselected.csv", index=False)

    # LSTM settings, 3 seeds, alone and blended with XGB
    import hashlib
    import json
    rows, s3 = [], cfg.seeds[:3]
    for name, over in LSTM_VARIANTS.items():
        pre = "lstm_" if not over else f"dir_lstm{hashlib.sha1(json.dumps(over, sort_keys=True).encode()).hexdigest()[:6]}_3class_"
        Z = {ph: with_direction(get(ph, "", s3), get(ph, pre, s3)) for ph in ("dev", "test")}
        B = {ph: st.blend_direction({"xgb": get(ph, "", s3), "lstm": Z[ph]}, cfg.direction_blend) for ph in ("dev", "test")}
        rows += [{"direction": "LSTM", **row(D, name, cfg, Z["dev"], Z["test"])}, {"direction": "XGB + LSTM", **row(D, name, cfg, B["dev"], B["test"])}]
    H = pd.DataFrame(rows)
    H.to_csv(ex.V2 / "exp_lstm_overfit" / "hyperparam_robustness.csv", index=False)
    for title, t in (("touch x direction", X), ("labels and gate order", L), ("touch gate", TG), ("LSTM settings", H)):
        print(f"\n== {title}\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()

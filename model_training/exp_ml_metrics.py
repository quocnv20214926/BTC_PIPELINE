"""ML metrics for the touch and direction models (thesis: ML evaluation alongside R).

The models are TRAINED with log-loss (XGBoost early stopping, LSTM/TabM cross-entropy, temperature scaling on log-loss);
R/trade is only used to choose the decision thresholds and to compare variants. This script reports the standard ML metrics
of the cached walk-forward predictions, without retraining anything:

  touch (binary y_touch, all hours)
      AUC, log-loss, Brier, skill vs. a constant base rate (train-fold touch rate), ECE before / after temperature scaling,
      touch rate in the top 20% of p_touch of each quarter (precision@20%) and its lift over the quarter's touch rate
  direction (3 classes: +b first / -b first / no touch, all hours)
      multi-class log-loss and skill vs. the train-fold class frequencies,
      AUC first-touch on touched hours, Brier + ECE of P(+b first | touch) = P1 / (P1 + P2) on touched hours
  decision tail (bridge to R)
      top 20% touch x top 10% |p_up - 0.5| within each quarter: share of hours whose predicted side is touched first
      production signal hours (locked rolling thresholds, same executor input as the backtest): same hit rate

Families: xgb, lstm, tabm (each used for touch AND direction, as in compare_models) and the production model
(touch xgb, direction 0.5 xgb + 0.5 lstm). Ensemble = mean of the 5 seeds; seed mean / worst are reported for AUC and log-loss.
Phases: dev (2022Q1 -> 2024Q4, labels end before dev_end) and test (2025Q1 -> last hour of walkforward_signals.csv, as in the
R tables). Base rates come from the TRAIN rows of each fold only (no look-ahead).

    python model_training/exp_ml_metrics.py

Outputs: artifacts/1h_strategy_v2/exp_ml_metrics/{summary.csv, seeds.csv, by_quarter.csv, reliability.csv, report.txt, reliability.png}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))
import strategy_h1 as st  # noqa: E402
import exp_exec_variants as ex  # noqa: E402

OUT = ex.V2 / "exp_ml_metrics"
FAMILIES = ("xgb", "lstm", "tabm")
TOUCH_TOP, DIR_TOP, N_BINS = 0.20, 0.10, 10
EPS = 1e-7


# --------------------------------------------------------------------------- metrics (numpy only, except AUC)
def auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan


def logloss(y, p) -> float:
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    y = np.asarray(y, np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, np.float64) - np.asarray(y, np.float64)) ** 2))


def mlogloss(y, P) -> float:
    P = np.clip(np.asarray(P, np.float64), EPS, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(P[np.arange(len(y)), np.asarray(y, int)])))


def reliability(y, p, n_bins: int = N_BINS) -> pd.DataFrame:
    """Equal-frequency bins: mean prediction, observed rate, count."""
    p = np.asarray(p, np.float64)
    y = np.asarray(y, np.float64)
    order = np.argsort(p, kind="mergesort")
    rows = []
    for k, idx in enumerate(np.array_split(order, n_bins)):
        if len(idx):
            rows.append({"bin": k, "n": len(idx), "pred": float(p[idx].mean()), "obs": float(y[idx].mean())})
    return pd.DataFrame(rows)


def ece(y, p, n_bins: int = N_BINS) -> float:
    r = reliability(y, p, n_bins)
    return float(np.sum(r.n * np.abs(r.pred - r.obs)) / r.n.sum())


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def three_class(p_up, p_dtouch) -> np.ndarray:
    """(P0 no touch, P1 +b first, P2 -b first) from the cached scores: p_up = 0.5 + 0.5 (P1 - P2), p_dtouch = P1 + P2."""
    p_up = np.asarray(p_up, np.float64)
    pdt = np.asarray(p_dtouch, np.float64)
    d = 2.0 * p_up - 1.0
    P1, P2 = (pdt + d) / 2.0, (pdt - d) / 2.0
    P = np.column_stack([1.0 - pdt, P1, P2])
    P = np.clip(P, EPS, 1.0)
    return P / P.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- loading the cached folds
def load_family(D, cfg, phase: str, kind: str, say) -> pd.DataFrame:
    """Cached predictions of one family (touch + direction of the same family), all seeds, rows = window of each quarter.
    Adds raw (pre-temperature) touch probabilities and the train-fold base rates."""
    ds, lab = D.ds, D.ds.labels
    folds = Path(cfg.output_dir) / "folds"
    ydir = st.direction_labels(ds, "3class")
    pre = "" if kind == "xgb" else kind + "_"
    frames = []
    for q in st.quarters(cfg, phase, D):
        sp = st.fold_split(D, q, cfg)
        z = [np.load(folds / f"{pre}{phase}_{q}_s{s}.npz") for s in cfg.seeds]
        n = len(z[0]["p_touch"])
        if n > len(sp["window"]):
            raise SystemExit(f"{kind} {phase} {q}: cache longer than the window ({n} > {len(sp['window'])})")
        w = sp["window"][:n]
        t = ds.timestamp_ns[w]
        tr = sp["train"]
        F = pd.DataFrame({"fold": str(q), "sample": w, "t_ns": t, "label_end_ns": ds.label_end_ns[w],
                          "close": ds.close[w], "b": ds.barrier_pct[w], "y_touch": lab["y_touch"][w],
                          "first": lab["first"][w], "y_dir": ydir[w],
                          "is_test": (t >= sp["test_start_ns"]) & (t < sp["test_end_ns"]),
                          "base_touch": float(lab["y_touch"][tr].mean())})
        for c in range(3):
            F[f"base_dir{c}"] = float(np.mean(ydir[tr] == c))
        for s, zz in zip(cfg.seeds, z):
            T = float(json.loads(str(zz["meta"]))["T_touch"])
            F[f"p_touch_s{s}"] = zz["p_touch"].astype(np.float64)
            F[f"raw_touch_s{s}"] = sigmoid(logit(zz["p_touch"]) * T)       # p = sigmoid(logit(raw) / T)
            F[f"p_up_s{s}"] = zz["p_up"].astype(np.float64)
            F[f"p_dtouch_s{s}"] = zz["p_dtouch"].astype(np.float64)
        frames.append(F)
    P = pd.concat(frames, ignore_index=True)
    return ensemble(P, cfg)


def ensemble(P: pd.DataFrame, cfg) -> pd.DataFrame:
    for c in ("p_touch", "raw_touch", "p_up", "p_dtouch"):
        P[c] = np.mean([P[f"{c}_s{s}"].to_numpy(np.float64) for s in cfg.seeds], axis=0)
    return P


def production(parts: dict, cfg) -> pd.DataFrame:
    """Touch of cfg.model_kind, direction = blend cfg.direction_blend (same formula as strategy_h1.blend_direction),
    applied to p_up AND p_dtouch so that the 3-class distribution is the weighted mean of the families' distributions."""
    base = parts[cfg.model_kind]
    blend = cfg.direction_blend or {cfg.model_kind: 1.0}
    Q = base.copy()
    for k in blend:
        if not np.array_equal(parts[k].t_ns.to_numpy(), base.t_ns.to_numpy()):
            raise SystemExit(f"{k}: predictions are not row-aligned with {cfg.model_kind}")
    for s in cfg.seeds:
        Q[f"p_up_s{s}"] = 0.5 + sum(w * (parts[k][f"p_up_s{s}"].to_numpy() - 0.5) for k, w in blend.items())
        Q[f"p_dtouch_s{s}"] = sum(w * parts[k][f"p_dtouch_s{s}"].to_numpy() for k, w in blend.items()) / sum(blend.values())
    return ensemble(Q, cfg)


# --------------------------------------------------------------------------- evaluation
def eval_rows(P: pd.DataFrame, end_ns: int) -> pd.DataFrame:
    """Quarter hours before end_ns whose label is known before end_ns."""
    return P[P.is_test & (P.t_ns < end_ns) & (P.label_end_ns < end_ns)].copy()


def tail_hit(E: pd.DataFrame, pt: str = "p_touch", pu: str = "p_up") -> dict:
    """Top TOUCH_TOP of p_touch, then top DIR_TOP of |p_up - 0.5| among them, within each quarter."""
    hits, touched, n = [], [], 0
    for _, g in E.groupby("fold", sort=False):
        g = g[g[pt] >= g[pt].quantile(1 - TOUCH_TOP)]
        conf = (g[pu] - 0.5).abs()
        g = g[conf >= conf.quantile(1 - DIR_TOP)]
        side = np.where(g[pu] > 0.5, 1, -1)
        hits.append(g["first"].to_numpy() == side)
        touched.append((g.y_touch == 1).to_numpy() & (g["first"] != 0).to_numpy())
        n += len(g)
    h, t = np.concatenate(hits), np.concatenate(touched)
    return {"tail hours": n, "tail hit (all)": float(h.mean()), "tail hit (touched)": float(h[t].mean()) if t.any() else np.nan}


def signal_hit(P: pd.DataFrame, cfg, end_ns: int) -> dict:
    """Hours that pass the locked rolling thresholds (exactly the rows given to the executor), label known before end_ns."""
    R = ex.signal_rows(P, cfg)
    lab_end = dict(zip(P["sample"], P.label_end_ns))
    R = R[(R.t_ns < end_ns) & (R["sample"].map(lab_end) < end_ns)]
    hit = (R["first"].to_numpy() == R.side.to_numpy())
    tch = (R.y_touch == 1).to_numpy() & (R["first"] != 0).to_numpy()
    return {"signal hours": int(len(R)), "signal touch rate": float(tch.mean()) if len(R) else np.nan,
            "signal hit (all)": float(hit.mean()) if len(R) else np.nan,
            "signal hit (touched)": float(hit[tch].mean()) if tch.any() else np.nan}


def metrics(E: pd.DataFrame, suffix: str = "") -> dict:
    """All metrics on evaluation rows E; suffix '' = ensemble, '_s1000' = one seed."""
    y = E.y_touch.to_numpy()
    p = E[f"p_touch{suffix}"].to_numpy()
    raw = E[f"raw_touch{suffix}"].to_numpy()
    base = E.base_touch.to_numpy()
    P3 = three_class(E[f"p_up{suffix}"], E[f"p_dtouch{suffix}"])
    B3 = E[["base_dir0", "base_dir1", "base_dir2"]].to_numpy()
    yd = E.y_dir.to_numpy()
    tch = (E.y_touch == 1).to_numpy() & (E["first"] != 0).to_numpy()
    pc = P3[tch, 1] / (P3[tch, 1] + P3[tch, 2])           # P(+b first | touch)
    yc = (E["first"].to_numpy()[tch] == 1).astype(float)
    bc = (B3[tch, 1] / (B3[tch, 1] + B3[tch, 2]))
    ll, ll0 = logloss(y, p), logloss(y, base)
    mll, mll0 = mlogloss(yd, P3), mlogloss(yd, B3)
    top = []
    for _, g in E.groupby("fold", sort=False):
        top.append(g.y_touch[g[f"p_touch{suffix}"] >= g[f"p_touch{suffix}"].quantile(1 - TOUCH_TOP)].mean() / g.y_touch.mean())
    m = {"hours": int(len(E)), "touch rate": float(y.mean()),
         "touch AUC": auc(y, p), "touch logloss": ll, "touch logloss base": ll0, "touch logloss skill": 1 - ll / ll0,
         "touch Brier": brier(y, p), "touch Brier skill": 1 - brier(y, p) / brier(y, base),
         "touch ECE raw": ece(y, raw), "touch ECE calibrated": ece(y, p),
         "touch precision@20%": float(np.mean([g.y_touch[g[f'p_touch{suffix}'] >= g[f'p_touch{suffix}'].quantile(1 - TOUCH_TOP)].mean()
                                                for _, g in E.groupby('fold', sort=False)])),
         "touch lift@20%": float(np.mean(top)),
         "dir mlogloss": mll, "dir mlogloss base": mll0, "dir mlogloss skill": 1 - mll / mll0,
         "dir AUC (touched)": auc(yc, pc), "dir Brier (touched)": brier(yc, pc),
         "dir Brier skill (touched)": 1 - brier(yc, pc) / brier(yc, bc), "dir ECE (touched)": ece(yc, pc)}
    if suffix == "":
        Et = E.assign(p_touch=E[f"p_touch{suffix}"], p_up=E[f"p_up{suffix}"])
        m.update(tail_hit(Et))
    return m


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.4f}".format)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say)
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    test_cut = (pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)).value
    ends = {"dev": st._ns(cfg.dev_end), "test": test_cut}

    summ, seeds, byq, rel = [], [], [], []
    for phase in ("dev", "test"):
        parts = {k: load_family(D, cfg, phase, k, say) for k in FAMILIES}
        models = {{"xgb": "XGBoost", "lstm": "LSTM", "tabm": "TabM"}[k]: v for k, v in parts.items()}
        models["Production (XGB touch, XGB+LSTM dir)"] = production(parts, cfg)
        for name, P in models.items():
            E = eval_rows(P, ends[phase])
            m = metrics(E)
            m.update(signal_hit(P, cfg, ends[phase]))
            summ.append({"phase": phase, "model": name, **m})
            for s in cfg.seeds:
                ms = metrics(E, f"_s{s}")
                seeds.append({"phase": phase, "model": name, "seed": s, **{k: ms[k] for k in
                              ("touch AUC", "touch logloss skill", "dir mlogloss skill", "dir AUC (touched)")}})
            if name.startswith("Production"):
                for q, g in E.groupby("fold", sort=False):
                    mq = metrics(g)
                    byq.append({"phase": phase, "quarter": q, **{k: mq[k] for k in
                                ("hours", "touch AUC", "touch logloss skill", "touch ECE calibrated", "touch lift@20%",
                                 "dir mlogloss skill", "dir AUC (touched)", "tail hit (all)")}})
                if phase == "test":
                    y = E.y_touch.to_numpy()
                    for kind, col in (("touch raw", "raw_touch"), ("touch calibrated", "p_touch")):
                        rel.append(reliability(y, E[col].to_numpy()).assign(curve=kind))
                    P3 = three_class(E.p_up, E.p_dtouch)
                    tch = (E.y_touch == 1).to_numpy() & (E["first"] != 0).to_numpy()
                    rel.append(reliability((E["first"].to_numpy()[tch] == 1).astype(float),
                                           P3[tch, 1] / (P3[tch, 1] + P3[tch, 2])).assign(curve="direction | touch"))
        say(f"[{phase}] done")

    S, SD, BQ, RL = pd.DataFrame(summ), pd.DataFrame(seeds), pd.DataFrame(byq), pd.concat(rel, ignore_index=True)
    agg = SD.groupby(["phase", "model"]).agg(**{
        "touch AUC seed mean": ("touch AUC", "mean"), "touch AUC seed worst": ("touch AUC", "min"),
        "dir AUC seed mean": ("dir AUC (touched)", "mean"), "dir AUC seed worst": ("dir AUC (touched)", "min"),
        "dir mlogloss skill seed mean": ("dir mlogloss skill", "mean"),
        "dir mlogloss skill seed worst": ("dir mlogloss skill", "min")}).reset_index()
    S.to_csv(OUT / "summary.csv", index=False)
    SD.to_csv(OUT / "seeds.csv", index=False)
    agg.to_csv(OUT / "seeds_agg.csv", index=False)
    BQ.to_csv(OUT / "by_quarter.csv", index=False)
    RL.to_csv(OUT / "reliability.csv", index=False)

    show = ["phase", "model", "hours", "touch AUC", "touch logloss skill", "touch Brier skill", "touch ECE raw",
            "touch ECE calibrated", "touch lift@20%", "dir mlogloss skill", "dir AUC (touched)", "dir Brier skill (touched)",
            "dir ECE (touched)", "tail hit (all)", "signal hours", "signal hit (all)", "signal hit (touched)"]
    say("\n=== Summary (ensemble of 5 seeds) ===")
    say(S[show].to_string(index=False))
    say("\n=== Seeds ===")
    say(agg.to_string(index=False))
    say("\n=== Production by quarter ===")
    say(BQ.to_string(index=False))
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
        for kind, c, mk in (("touch raw", "#9AA0AC", "s"), ("touch calibrated", "#2F62C9", "o")):
            r = RL[RL.curve == kind]
            ax[0].plot(r.pred, r.obs, marker=mk, color=c, label=kind)
        r = RL[RL.curve == "direction | touch"]
        ax[1].plot(r.pred, r.obs, marker="o", color="#D9731A", label="P(+b first | touch)")
        for a, t in zip(ax, ("Touch (test)", "Direction given touch (test)")):
            lo = min(a.get_xlim()[0], a.get_ylim()[0]); hi = max(a.get_xlim()[1], a.get_ylim()[1])
            a.plot([lo, hi], [lo, hi], ls=":", color="#5A6378", lw=1)
            a.set_title(t); a.set_xlabel("mean predicted probability"); a.set_ylabel("observed frequency"); a.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / "reliability.png", dpi=160)
    except Exception as e:  # the figure is optional
        say(f"(no figure: {e})")
    say(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()

"""Two newer Direction models (xLSTM, TabICLv2) against the deployed XGB + LSTM, on the same folds, features,
labels and trade simulator. Touch is unchanged (cached XGBoost). Nothing here changes the live bundle.

Rule fixed before any run: on dev (2022-2024) a new model passes only if its Direction AUC (touched hours) beats the
LSTM in at least 2 of 3 years AND the R per trade of XGB + new (50/50) is not below XGB + LSTM.
Only passing models may run on the test period (2025 onwards), which has been looked at before -> indicative only.

    python model_training/exp_new_models.py --quick     # 1 quarter, 1 seed: check set-up and timing
    python model_training/exp_new_models.py             # dev
    python model_training/exp_new_models.py --phase test
*_raw: the same LSTM / xLSTM fed with hourly raw channels over 72 h instead of the 37 engineered features over 24 h
(the features were developed with XGBoost, which may put sequence models at a disadvantage).
TabICLv2: code and weights are BSD-3 (no login, no licence step); weights download on first run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import nn_models as nnm  # noqa: E402

NEW = ("xlstm", "tabicl", "lstm_raw", "xlstm_raw")
RAW_HOURS = 72


# --------------------------------------------------------------------------- tables and rule
def with_direction(P: pd.DataFrame, by_seed: dict) -> pd.DataFrame:
    """Copy of P with p_up replaced by the mean over seeds; p_touch is kept."""
    Q = P.copy()
    for s, a in by_seed.items():
        Q[f"p_up_s{s}"] = a.astype(np.float32)
    Q["p_up"] = np.mean(list(by_seed.values()), axis=0).astype(np.float32)
    return Q


def half_blend(P: pd.DataFrame, other: np.ndarray) -> pd.DataFrame:
    """0.5 * P's p_up + 0.5 * other (the deployed blend formula)."""
    Q = P.copy()
    Q["p_up"] = (0.5 * P["p_up"].to_numpy(np.float64) + 0.5 * other).astype(np.float32)
    return Q


def passes(auc_new: dict, auc_lstm: dict, R_new: float, R_lstm: float) -> bool:
    better = sum(auc_new[y] > auc_lstm[y] for y in auc_lstm)
    return bool(better >= 2 and R_new >= R_lstm)


# --------------------------------------------------------------------------- models
def _skip_slstm_cuda_kernels():
    """On a GPU machine xlstm looks for a CUDA toolkit (CUDA_HOME) at import, to compile kernels that the
    "vanilla" backend never uses -> put a stand-in for that loader module."""
    def load(**kw):
        raise RuntimeError("sLSTM CUDA kernels are disabled; use backend='vanilla'")

    name = "xlstm.blocks.slstm.src.cuda_init"
    sys.modules.setdefault(name, types.ModuleType(name)).load = load


def build_xlstm(d_in: int, n_out: int, p):
    """mLSTM block + sLSTM block (plain PyTorch backend), same input, width and sequence length as the LSTM."""
    import torch.nn as nn
    _skip_slstm_cuda_kernels()
    from xlstm import (FeedForwardConfig, mLSTMBlockConfig, mLSTMLayerConfig, sLSTMBlockConfig, sLSTMLayerConfig,
                       xLSTMBlockStack, xLSTMBlockStackConfig)

    stack = xLSTMBlockStackConfig(
        mlstm_block=mLSTMBlockConfig(mlstm=mLSTMLayerConfig(conv1d_kernel_size=4, qkv_proj_blocksize=4, num_heads=4)),
        slstm_block=sLSTMBlockConfig(slstm=sLSTMLayerConfig(backend="vanilla", num_heads=4),
                                     feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu")),
        context_length=p.seq_len, num_blocks=2, slstm_at=[1], embedding_dim=p.hidden, dropout=p.dropout)

    class XLSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Sequential(nn.Linear(d_in + 1, p.hidden), nn.GELU())   # +1: "candles with data" flag
            self.body = xLSTMBlockStack(stack)
            self.head = nn.Sequential(nn.Dropout(p.dropout), nn.Linear(p.hidden, n_out))

        def forward(self, x):                                                   # (B, L, d+1) -> (B, 1, C)
            return self.head(self.body(self.proj(x))[:, -1]).unsqueeze(1)

    return XLSTMNet()


_build_original = nnm._build_net
nnm._build_net = lambda kind, d_in, n_out, p: (build_xlstm(d_in, n_out, p) if kind == "xlstm"
                                               else _build_original(kind, d_in, n_out, p))


def params_of(kind: str):
    return nnm.LSTMParams(seq_len=RAW_HOURS) if kind.endswith("_raw") else nnm.LSTMParams()


def raw_channels(df: pd.DataFrame, positioning_5m: pd.DataFrame) -> pd.DataFrame:
    """11 plain channels per 1h candle, known at its close. Only normalisation: volume relative to its 30-day median."""
    P = positioning_5m.set_index(pd.to_datetime(positioning_5m["open_time_ms"], unit="ms", utc=True))
    Q = P.reindex(pd.to_datetime(df["timestamp"], utc=True) + pd.Timedelta(minutes=55)).reset_index(drop=True)
    d = df.reset_index(drop=True)
    log = lambda x: np.log(x.where(x > 0))                                      # noqa: E731
    vol = log(d["volume"])
    return pd.DataFrame({
        "ret": log(d["close"] / d["open"]), "up": log(d["high"] / d["open"]), "down": log(d["low"] / d["open"]),
        "volume": vol - vol.rolling(720, min_periods=100).median(),
        "taker": 2 * d["taker_buy_volume"] / d["volume"].where(d["volume"] > 0) - 1,
        "oi": log(Q["oi"]).diff(), "top_acct_ls": log(Q["top_acct_ls"]), "top_pos_ls": log(Q["top_pos_ls"]),
        "acct_ls": log(Q["acct_ls"]), "prem": Q["prem_close"] * 1e4, "funding": d["funding_rate"] * 1e4})


def model_input(kind: str, D, cfg) -> np.ndarray:
    if not kind.endswith("_raw"):
        return D.xd
    if not hasattr(D, "raw"):
        D.raw = raw_channels(D.df, pd.read_csv(cfg.positioning_csv)).to_numpy(np.float32)[D.ds.decision_idx]
    return D.raw


def tabicl_proba(clf, X, y, train, window, max_train: int = 0, chunk: int = 1000) -> np.ndarray:
    """Fit on the train rows (only the latest max_train if set), predict the window in chunks."""
    tr = train[-max_train:] if max_train else train
    clf.fit(X[tr], y[tr])
    return np.concatenate([clf.predict_proba(X[window[i:i + chunk]]) for i in range(0, len(window), chunk)])


def predict_fold(kind: str, D, sp: dict, cfg, seed: int, args) -> np.ndarray:
    """p_up over sp['window'] for one quarter and seed."""
    import strategy_h1 as st
    y = st.direction_labels(D.ds, cfg.direction_label)
    if kind != "tabicl":                             # training loop, early stopping and parameters of the LSTM
        tr, es, win = sp["train"], sp["es"], sp["window"]
        X = model_input(kind, D, cfg)
        prep = nnm.Prep().fit(X[tr])
        m = nnm.NNClassifier(kind.removesuffix("_raw"), params_of(kind), int(y.max()) + 1, seed, device="auto", threads=cfg.nn_threads)
        m.fit(prep.transform(X), D.ds.timestamp_ns, tr, y[tr], es, y[es])
        pr = np.concatenate([m.predict_proba(win[i:i + 1024]) for i in range(0, len(win), 1024)])   # small GPUs
        return nnm.scores(pr)[0]
    from tabicl import TabICLClassifier
    clf = TabICLClassifier(random_state=seed, batch_size=1)        # 1 ensemble member at a time: small GPUs
    pr = tabicl_proba(clf, D.xd, y, sp["train"], sp["window"], args.tabicl_max_train, args.tabicl_chunk)
    return nnm.scores(pr)[0]


# --------------------------------------------------------------------------- run
def load_baselines(D, cfg, phase: str, quarters: list) -> dict:
    """Cached XGB and LSTM folds -> one table per model, cut to the same hours."""
    import strategy_h1 as st
    folds, ds, lab = Path(cfg.output_dir) / "folds", D.ds, D.ds.labels
    out = {"xgb": [], "lstm": []}
    for q in quarters:
        sp = st.fold_split(D, q, cfg)
        z = {k: [np.load(folds / f"{pre}{phase}_{q}_s{s}.npz") for s in cfg.seeds]
             for k, pre in (("xgb", ""), ("lstm", "lstm_"))}
        n = min([len(sp["window"])] + [len(a["p_up"]) for v in z.values() for a in v])
        w = sp["window"][:n]
        t = ds.timestamp_ns[w]
        F = pd.DataFrame({"fold": str(q), "sample": w, "t_ns": t, "label_end_ns": ds.label_end_ns[w],
                          "close": ds.close[w], "b": ds.barrier_pct[w], "y_touch": lab["y_touch"][w],
                          "first": lab["first"][w], "is_test": (t >= sp["test_start_ns"]) & (t < sp["test_end_ns"])})
        F["p_touch"] = np.mean([a["p_touch"][:n] for a in z["xgb"]], axis=0).astype(np.float32)
        for k in out:
            out[k].append(with_direction(F, {s: a["p_up"][:n] for s, a in zip(cfg.seeds, z[k])}))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def new_model_table(kind: str, D, cfg, phase: str, base: pd.DataFrame, seeds, args, out: Path, say) -> pd.DataFrame:
    import strategy_h1 as st
    frames = []
    for qs, F in base.groupby("fold", sort=False):
        sp = st.fold_split(D, pd.Period(qs, "Q"), cfg)
        by_seed = {}
        for s in seeds:
            extra = [args.tabicl_max_train] if kind == "tabicl" else params_of(kind).__dict__
            key = st._cache_key(D, cfg, sp, s) + hashlib.sha1(json.dumps(extra).encode()).hexdigest()[:8]
            f = out / f"{kind}_{phase}_{qs}_s{s}.npz"
            if f.exists() and (args.cached or str(np.load(f)["key"]) == key):
                p = np.load(f)["p_up"]
            else:
                t0 = time.time()
                p = predict_fold(kind, D, sp, cfg, s, args).astype(np.float32)
                np.savez_compressed(f, key=key, p_up=p)
                say(f"  {kind} {phase} {qs} seed {s}: {time.time() - t0:.0f}s")
            by_seed[s] = p[:len(F)]
        frames.append(with_direction(F, by_seed))
    return pd.concat(frames, ignore_index=True)


def auc_by_year(P: pd.DataFrame, end_ns) -> dict:
    from sklearn.metrics import roc_auc_score
    T = P[P.is_test & (P.y_touch == 1) & (P["first"] != 0)]
    if end_ns:
        T = T[T.label_end_ns < end_ns]
    years = pd.to_datetime(T.t_ns, utc=True).dt.year
    return {int(y): float(roc_auc_score(g["first"] == 1, g.p_up)) for y, g in T.groupby(years)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(NEW), choices=NEW)
    ap.add_argument("--phase", default="dev", choices=("dev", "test"))
    ap.add_argument("--quick", action="store_true", help="last quarter and first seed only; no verdict")
    ap.add_argument("--tabicl-max-train", type=int, default=0, help="use only the latest N train rows (if out of GPU memory)")
    ap.add_argument("--cached", action="store_true", help="trading results from the saved predictions, no training after a data refresh")
    ap.add_argument("--tabicl-chunk", type=int, default=500)
    args = ap.parse_args()

    os.chdir(ROOT)
    import torch

    import exp_exec_variants as ex
    import strategy_h1 as st

    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    out = ex.V2 / "exp_new_models" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    say("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (slow)")
    verdict_file = ex.V2 / "exp_new_models" / "dev_verdict.json"
    if args.phase == "test":
        if not verdict_file.exists():
            raise SystemExit("Run the dev phase first.")
        verdict = json.loads(verdict_file.read_text())
        args.models = [m for m in args.models if verdict.get(m)]
        if not args.models:
            raise SystemExit("No model passed on dev -> nothing to run on test.")

    D = st.build(cfg, log=say)
    feat = ex.feature_table(D)
    end_ns = st._ns(cfg.dev_end) if args.phase == "dev" else None
    quarters = st.quarters(cfg, args.phase, D)
    quarters = quarters[-1:] if args.quick else quarters
    quarters = [q for q in quarters
                if all((Path(cfg.output_dir) / "folds" / f"lstm_{args.phase}_{q}_s{s}.npz").exists() for s in cfg.seeds)]
    B = load_baselines(D, cfg, args.phase, quarters)

    tables = {"XGB": B["xgb"], "LSTM": B["lstm"], "XGB+LSTM (deployed)": half_blend(B["xgb"], B["lstm"].p_up.to_numpy())}
    for kind in args.models:
        seeds = cfg.seeds[:1] if (args.quick or kind == "tabicl") else cfg.seeds     # TabICL ensembles internally
        try:
            P = new_model_table(kind, D, cfg, args.phase, B["xgb"], seeds, args, out, say)
        except Exception as e:                                                        # one model failing keeps the other
            say(f"{kind} FAILED: {type(e).__name__}: {e}")
            continue
        tables[kind] = P
        tables[f"XGB+{kind}"] = half_blend(B["xgb"], P.p_up.to_numpy())

    rows = []
    for name, P in tables.items():
        auc = auc_by_year(P, end_ns)
        T = ex.run(D, ex.signal_rows(P, cfg), feat, {}, cfg, end_ns)
        years = pd.to_datetime(T.t_ns, utc=True).dt.year if len(T) else pd.Series(dtype=int)
        row = {"model": name, "trades": len(T), "R/trade": float(T.R.mean()) if len(T) else np.nan,
               "total R": float(T.R.sum()) if len(T) else 0.0}
        for y, a in auc.items():
            row[f"AUC {y}"] = a
            row[f"R/trade {y}"] = float(T.R[(years == y).to_numpy()].mean()) if len(T) else np.nan
        rows.append(row)
    R = pd.DataFrame(rows)
    say(R.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    R.to_csv(out / f"results_{args.phase}_{len(args.models)}models.csv", index=False)

    if args.phase == "dev" and not args.quick:
        get = R.set_index("model")
        yrs = [int(c.split()[1]) for c in R.columns if c.startswith("AUC ")]
        verdict = json.loads(verdict_file.read_text()) if verdict_file.exists() else {}
        for kind in args.models:
            if kind not in tables:
                continue
            verdict[kind] = passes({y: get.loc[kind, f"AUC {y}"] for y in yrs},
                                   {y: get.loc["LSTM", f"AUC {y}"] for y in yrs},
                                   get.loc[f"XGB+{kind}", "R/trade"], get.loc["XGB+LSTM (deployed)", "R/trade"])
            say(f"{kind}: {'PASS' if verdict[kind] else 'FAIL'} (dev rule)")
        verdict_file.write_text(json.dumps(verdict))
    (out / f"report_{args.phase}_{len(args.models)}models.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

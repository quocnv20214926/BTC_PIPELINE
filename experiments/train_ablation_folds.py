"""Train the walk-forward folds that only the ablation tables need, into the same fold cache as the strategy (resumable, slow):
  - TabM as touch and direction model (the XGBoost and LSTM folds come from model_training/train_strategy_h1.ipynb);
  - XGBoost direction with the two other labels, ret8 and tb_sign;
  - LSTM direction with four other settings, 3 seeds.
rebuild_from_folds.py then turns the cached predictions into the result tables.

    python experiments/train_ablation_folds.py
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import exp_common as cm
import nn_models
import strategy_h1 as st

LABELS = ("ret8", "tb_sign")
LSTM_VARIANTS = {"seq 24, hidden 64": {}, "hidden 32, proj 32, dropout 0.3": {"hidden": 32, "in_proj": 32, "dropout": 0.3},
                 "seq 12": {"seq_len": 12}, "seq 48": {"seq_len": 48}, "weight decay 1e-3": {"weight_decay": 1e-3}}


def params_tag(params: dict) -> str:
    """Short name of a set of network parameters in the cache file names."""
    return hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:6]


def walk_forward_direction(D, cfg, P_base: pd.DataFrame, phase: str, seeds=None,
                           log=print) -> pd.DataFrame:
    """Retrain only Direction (label cfg.direction_label, model cfg.model_kind) on exactly the folds of P_base, keeping
    p_touch unchanged. Returns P_base with p_up (ensemble + per seed) and p_dtouch replaced by those of the new Direction.
    Cached in output_dir/folds/dir_{label}_{phase}_{quarter}_s{seed}.npz."""
    seeds = tuple(cfg.seeds if seeds is None else seeds)
    out = Path(cfg.output_dir) / "folds"
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for qs, F in P_base.groupby("fold", sort=False):
        q = pd.Period(qs, "Q")
        sp = st.fold_split(D, q, cfg, int(F.t_ns.max()) + 1 if phase == "frozen" else None)
        win = sp["window"]
        if not np.array_equal(win, F["sample"].to_numpy()):
            raise ValueError(f"{q}: window differs from P_base")
        F = F.copy()
        pu, pdt = [], []
        t0 = time.time()
        for s in seeds:
            pre = "" if cfg.model_kind == "xgb" else \
                f"{cfg.model_kind}{params_tag(cfg.nn_params)}_"
            f = out / f"dir_{pre}{cfg.direction_label}_{phase}_{q}_s{s}.npz"
            key = st._cache_key(D, cfg, sp, s)
            if f.exists():
                z = np.load(f, allow_pickle=False)
                if str(z["key"]) == key:
                    pu.append(z["p_up"])
                    pdt.append(z["p_dtouch"])
                    continue
            if cfg.model_kind == "xgb":
                dm, dbest = st.fit_direction(D, sp, cfg, s)
                a, c = st.direction_proba(dm, dbest, D.xd[win])
            else:
                a, c = nn_models.scores(nn_models.fit_direction_nn(D, sp, cfg, s).predict_proba(win))
            np.savez_compressed(f, key=key, p_up=a.astype(np.float32), p_dtouch=c.astype(np.float32))
            pu.append(a.astype(np.float32))
            pdt.append(c.astype(np.float32))
        for s, a, c in zip(seeds, pu, pdt):
            F[f"p_up_s{s}"], F[f"p_dtouch_s{s}"] = a, c
        F["p_up"], F["p_dtouch"] = np.mean(pu, axis=0), np.mean(pdt, axis=0)
        frames.append(F)
        log(f"direction {cfg.model_kind} {cfg.direction_label} {phase} {q}: {time.time() - t0:.0f}s")
    return pd.concat(frames, ignore_index=True)


def main():
    os.chdir(cm.ROOT)
    cfg = cm.locked_config()
    D = st.build(cfg)
    for phase in ("dev", "test"):
        base = st.walk_forward(D, cfg, phase)[0]
        st.walk_forward(D, replace(cfg, model_kind="tabm"), phase)
        for label in LABELS:
            walk_forward_direction(D, replace(cfg, direction_label=label), base, phase)
        for params in LSTM_VARIANTS.values():
            if params:
                walk_forward_direction(D, replace(cfg, model_kind="lstm", nn_params=params), base, phase, cfg.seeds[:3])


if __name__ == "__main__":
    main()

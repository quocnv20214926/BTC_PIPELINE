"""Quarterly live-bundle retrain CLI (e.g. for 2027Q1 on 2027-01-01) using the strictly locked strategy config.

Does NOT tune or modify any trading parameter or hyperparameter in config_locked.json.
Trains the current quarter's walk-forward fold (train up to Q - 2 quarters, val = Q - 2Q .. Q - 1Q, 5 seeds,
XGB touch + XGB/LSTM blended direction), verifies PyTorch vs ONNX parity (<= 1e-4), writes a staging bundle
`models_final.<quarter>.zip`, and optionally swaps it into `models_final.zip` (backing up the previous bundle).

Usage (from BTC_PIPELINE root, after collect_historical.py and collect_positioning.py):
    python model_training/retrain_quarter.py --check-only
    python model_training/retrain_quarter.py                   # builds staging zip without replacing production bundle
    python model_training/retrain_quarter.py --replace         # backs up old bundle and promotes new quarter bundle
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import strategy_h1 as st  # noqa: E402

ART = ROOT / "artifacts" / "1h_strategy_v2"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ART / "config_locked.json"))
    ap.add_argument("--bundle", default=str(ART / "models_final.zip"))
    ap.add_argument("--check-only", action="store_true", help="only inspect current quarter vs active bundle quarter")
    ap.add_argument("--replace", action="store_true", help="promote newly built bundle over --bundle (with backup)")
    a = ap.parse_args()
    os.chdir(ROOT)

    cur_bundle = Path(a.bundle)
    now_q = pd.Period(pd.Timestamp.now(tz="UTC").tz_localize(None), "Q")
    old_q = None
    if cur_bundle.exists():
        ob = st.load_bundle(cur_bundle)
        old_q = ob.get("trained_quarter")
        print(f"Active bundle: {cur_bundle.name} | trained_quarter={old_q} | "
              f"data_end={pd.to_datetime(ob['data_end_ns'], utc=True):%Y-%m-%d %H:%M UTC}")
    print(f"Current UTC quarter: {now_q}")

    if a.check_only:
        if old_q == str(now_q):
            print("Status: UP TO DATE (no quarterly retrain needed yet).")
        else:
            print(f"Status: RETRAIN RECOMMENDED ({old_q} -> {now_q}).")
        return

    cfg = st.load_locked(a.config)
    print(f"Loaded locked config from {cfg.locked_from} (blend={cfg.direction_blend}, embargo_hours={cfg.embargo_hours})")
    D = st.build(cfg)
    data_q = pd.Period(pd.to_datetime(D.ds.timestamp_ns[-1], utc=True).tz_localize(None), "Q")
    stage = cur_bundle.with_name(f"{cur_bundle.stem}.{data_q}{cur_bundle.suffix}")
    print(f"Training & exporting staging bundle for quarter {data_q} -> {stage.name} ...")
    st.export_bundle(D, cfg, str(stage))
    nb = st.load_bundle(stage)
    print(f"Staging bundle ready: {stage} | quarter={nb['trained_quarter']} | "
          f"data_end={pd.to_datetime(nb['data_end_ns'], utc=True):%Y-%m-%d %H:%M UTC} | "
          f"history_rows={len(nb['history'])}")

    if a.replace:
        if cur_bundle.exists():
            backup = cur_bundle.with_name(f"{cur_bundle.stem}.prev_{old_q or 'old'}{cur_bundle.suffix}")
            shutil.copy2(cur_bundle, backup)
            print(f"Backed up previous bundle -> {backup.name}")
        shutil.copy2(stage, cur_bundle)
        print(f"Promoted {stage.name} -> {cur_bundle.name}")
    else:
        print("Staging only (--replace not set). Inspect staging bundle, then re-run with --replace to promote.")


if __name__ == "__main__":
    main()

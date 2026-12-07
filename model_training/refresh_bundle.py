"""Append prediction history to the live bundle up to the latest data, without retraining.

Live computes rolling thresholds (touch 14 days, Direction 90 days) from the prediction history stored in the bundle plus the live predictions
already logged. If the bundle stops at day X but the pipeline starts running many days later, the 14-day window will not have 50% of the hours, so
the pipeline emits no signal until live accumulates enough on its own (about 7 days). This script uses the bundle's OWN models
(same quarter) to predict the hours from data_end_ns to the end of the new historical data, then appends them to bundle['history'].

The models are unchanged: the current quarter's fold trains on labels up to Q - 2 quarters earlier, the new data only lies inside the prediction window.
On a new quarter, retrain with train_strategy_h1.ipynb (the worker will warn about an old bundle).

Steps:
    python collect_historical.py --timeframes 5m 1h      # 5m / 1h candles + funding up to the latest closed candle
    python collect_positioning.py                        # positioning (data.binance.vision, about 1 day lag) + build the table
    python model_training/refresh_bundle.py              # default bundle artifacts/1h_strategy_v2/models_final.zip
The old version is saved as models_final.<old data_end>.zip.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import modelv2 as mv2  # noqa: E402
import nn_models  # noqa: E402
import strategy_h1 as st  # noqa: E402


def extend(bundle_path: Path, log=print) -> Path:
    import bundle_io
    raw = bundle_io.load_raw(bundle_path)
    b = st.load_bundle(bundle_path)
    cfg: st.StrategyConfig = b["config"]
    D = st.build(cfg, log=log)
    ds = D.ds
    pos = pd.read_csv(cfg.positioning_csv, usecols=["open_time_ms", "m_ok"])
    pos_end_ns = int(pos.open_time_ms[pos.m_ok == 1].max()) * 1_000_000          # last 5m candle with real metrics data
    end_old = int(b["data_end_ns"])
    # only hours that already have complete positioning data (the 1h candle [t, t + 1h) needs positioning up to t + 55 minutes)
    new = np.flatnonzero((ds.timestamp_ns > end_old) & (ds.timestamp_ns + 3_600_000_000_000 <= pos_end_ns + 300_000_000_000))
    if not len(new):
        log(f"no new hours after {pd.to_datetime(end_old, utc=True)} (positioning up to {pd.to_datetime(pos_end_ns, utc=True)})")
        return bundle_path
    if list(ds.names) != b["touch_names"] or list(D.dir_names) != b["dir_names"]:
        raise ValueError("features differ from the bundle")
    blend = b.get("direction_blend") or {"xgb": 1.0}
    pt = np.mean([mv2.predict_touch(m["touch"], ds.x[new]) for m in b["models"]], axis=0)
    pus = []
    for m in b["models"]:
        d = blend.get("xgb", 0.0) * (st.direction_score(*m["direction"], D.xd[new]) - 0.5)
        for k, w in blend.items():
            if k != "xgb":
                d = d + w * (nn_models.scores(nn_models.predict_model(m["nn"][k], D.xd, ds.timestamp_ns, new))[0] - 0.5)
        pus.append(0.5 + d)
    add = pd.DataFrame({"t_ns": ds.timestamp_ns[new], "p_touch": pt, "p_up": np.mean(pus, axis=0)})
    # check: hours overlapping the old history must give the same predictions (same models, same features)
    chk = np.flatnonzero((ds.timestamp_ns > end_old - 48 * 3_600_000_000_000) & (ds.timestamp_ns <= end_old))
    if len(chk):
        old = raw["history"].set_index("t_ns")
        ptc = np.mean([mv2.predict_touch(m["touch"], ds.x[chk]) for m in b["models"]], axis=0)
        dt = float(np.nanmax(np.abs(ptc - old.reindex(ds.timestamp_ns[chk]).p_touch.to_numpy())))
        log(f"checking the last 48 hours of the old history: max |Δp_touch| = {dt:.2e}")
        if dt > 1e-4:
            raise RuntimeError("predictions differ from the old history - did the historical data change? Retrain with the notebook")
    backup = bundle_path.with_name(f"{bundle_path.stem}.{pd.to_datetime(end_old, utc=True):%Y%m%dT%H%M}{bundle_path.suffix}")
    shutil.copy2(bundle_path, backup)
    raw["history"] = pd.concat([raw["history"], add], ignore_index=True).drop_duplicates("t_ns", keep="last")
    raw["data_end_ns"] = int(add.t_ns.iloc[-1])
    bundle_io.save_raw(raw, bundle_path)
    q_now = pd.Period(pd.Timestamp.now(tz="UTC").tz_localize(None), "Q")
    log(f"appended {len(add)} hours: {pd.to_datetime(add.t_ns.iloc[0], utc=True)} -> {pd.to_datetime(add.t_ns.iloc[-1], utc=True)}; "
        f"history {len(raw['history'])} hours; old version: {backup.name}")
    if str(q_now) != raw["trained_quarter"]:
        log(f"WARNING: the bundle was trained for {raw['trained_quarter']}, current quarter {q_now} -> rerun train_strategy_h1.ipynb")
    return bundle_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="artifacts/1h_strategy_v2/models_final.zip")
    a = ap.parse_args()
    import os
    os.chdir(ROOT)
    extend(Path(a.bundle))

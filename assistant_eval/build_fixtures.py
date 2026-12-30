"""Build fixtures/trades.json once from the 2025-2026 walk-forward test backtest.
    python assistant_eval/build_fixtures.py
Feature contributions come from the XGBoost models of each trade's quarter, retrained in memory (no fold cache is written).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "artifacts" / "1h_strategy_v2"
OUT = ROOT / "assistant_eval" / "fixtures" / "trades.json"
SOURCE = "strategy_h1_v2"
H_MS = 3_600_000
PER_CELL, N_OPEN, RISK = 5, 2, 0.01


def select(trades: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(30 closed trades: 5 per status x side, 2 later trades that will be shown as open)."""
    T = trades.copy()
    T["status"] = np.where(T.result.isin(["TP", "SL"]), T.result, "TIMEOUT")
    T = T.sort_values("signal_time", kind="stable").reset_index(drop=True)

    def pick(pool):
        rng = np.random.default_rng(seed)
        parts = [G.iloc[np.sort(rng.choice(len(G), PER_CELL, replace=False))]
                 for _, G in pool.groupby(["status", "side_name"], sort=True)]
        return pd.concat(parts).sort_values("signal_time", kind="stable")

    closed = pick(T)
    later = T[T.signal_time > closed.signal_time.max()]
    if len(later) < N_OPEN:                                   # keep the last trades free for the open ones
        closed = pick(T.iloc[:-N_OPEN])
        later = T.iloc[-N_OPEN:]
    return closed.reset_index(drop=True), later.iloc[-N_OPEN:].reset_index(drop=True)


def _ms(x) -> int:
    return int(pd.Timestamp(x).value // 1_000_000)


def _num(x):
    return None if x is None or not math.isfinite(float(x)) else float(x)


def to_rows(closed: pd.DataFrame, open_: pd.DataFrame, signals: pd.DataFrame, explains: dict) -> dict:
    """strategy_trades-like rows + signal_events-like payloads. explains: {signal hour in ms: explain_contrib result}."""
    S = signals.set_index(signals.timestamp.map(_ms))
    trades, payloads = [], []
    items = [(r, r.status) for r in closed.itertuples()] + list(zip(open_.itertuples(), ("OPEN", "PENDING")))
    for r, status in items:
        h = _ms(r.signal_time)
        w = S.loc[h]
        assert abs(float(w.p_up) - float(r.p_up)) < 1e-6, f"p_up differs at {r.signal_time}"
        side = 1 if r.side_name == "long" else -1
        b = float(r.b)
        sid = hashlib.sha256(f"{SOURCE}/{h + H_MS}".encode()).hexdigest()
        is_closed = status not in ("OPEN", "PENDING")
        entry = None if status == "PENDING" else float(r.entry)
        ref = float(r.entry)
        row = {"trade_id": sid, "signal_id": sid, "hour_open_ms": h, "side": side, "status": status, "b_pct": b,
               "entry": entry, "tp": ref * math.exp(side * b), "sl": ref * math.exp(-side * b), "risk_frac": RISK,
               "entry_ms": None if entry is None else _ms(r.entry_time),
               "exit_ms": _ms(r.exit_time) if is_closed else None,
               "exit_close_ms": _ms(r.exit_time) if is_closed else None,
               "exit_price": float(r.exit) if is_closed else None,
               "r_gross": float(r.R_gross) if is_closed else None, "r_net": float(r.R) if is_closed else None,
               "equity_after": None, "state": {"maker": bool(r.maker)}}
        trades.append(row)
        payloads.append({
            "signal_id": sid, "event_time_ms": h + H_MS, "close": float(w.close),
            "signal": {"p_touch": _num(w.p_touch), "p_up": _num(w.p_up), "conf": _num(w.conf), "b_pct": b,
                       "thr_touch": _num(w.thr_touch), "thr_long": _num(w.thr_long), "thr_short": _num(w.thr_short)},
            "decision": {"good": True, "side": "LONG" if side > 0 else "SHORT", "tp_ref": row["tp"], "sl_ref": row["sl"],
                         "rule": "touch top 20% (14 days) + Direction top 10% balanced across both sides (90 days); "
                                 "TP 1.0b, SL 1.0b, entry limit_pullback, max 5 orders, hold at most 8h"},
            "explain": explains.get(h)})
    equity = 1.0
    for row in sorted((t for t in trades if t["r_net"] is not None), key=lambda t: t["exit_ms"]):
        equity *= 1 + RISK * row["r_net"]
        row["equity_after"] = equity
    now = max(t["hour_open_ms"] for t in trades) + 2 * H_MS
    return {"now_ms": now, "trades": trades, "signals": payloads,
            "state": {"equity": equity, "last_entry_hour_ms": max(t["hour_open_ms"] for t in trades)},
            "meta": {"seed": 0, "source": "test_walkforward/trades.csv + walkforward_signals.csv", "risk_per_trade": RISK}}


def explanations(D, cfg, rows: pd.DataFrame, signals: pd.DataFrame, log=print) -> dict:
    import strategy_h1 as st
    S = signals.set_index(signals.timestamp.map(_ms))
    out, models = {}, {}
    for r in rows.itertuples():
        h = _ms(r.signal_time)
        w = S.loc[h]
        sample, fold = int(w["sample"]), str(w.fold)
        assert D.ds.timestamp_ns[sample] // 1_000_000 == h, "sample index no longer matches the data"
        if fold not in models:
            sp = st.fold_split(D, pd.Period(fold, "Q"), cfg)
            models[fold] = [st.fit_fold(D, sp, cfg, s)["models"] for s in cfg.seeds]
            log(f"  trained {fold}")
        bundle = {"models": models[fold], "touch_names": list(D.ds.names), "dir_names": list(D.dir_names)}
        out[h] = st.explain_contrib(bundle, D.ds.x[sample:sample + 1], D.xd[sample:sample + 1])
    return out


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "model_training"))
    import strategy_h1 as st
    trades = pd.read_csv(V2 / "test_walkforward" / "trades.csv", encoding="utf-8")
    trades["signal_time"] = pd.to_datetime(trades.signal_time, utc=True)
    signals = pd.read_csv(V2 / "walkforward_signals.csv")
    signals["timestamp"] = pd.to_datetime(signals.timestamp, utc=True)
    closed, open_ = select(trades)
    cfg = st.load_locked(str(V2 / "config_locked.json"))
    D = st.build(cfg)
    ex = explanations(D, cfg, pd.concat([closed, open_]), signals)
    fx = to_rows(closed, open_, signals, ex)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fx, indent=1, allow_nan=False), encoding="utf-8")
    print(f"{len(fx['trades'])} trades -> {OUT}")


if __name__ == "__main__":
    main()

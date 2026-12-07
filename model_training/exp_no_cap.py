"""No limit on concurrent trades, and entry as soon as the model signals. Signals are unchanged (touch top 20%, dir top 10%),
nothing is retrained. 2 x 2:
  cap5 / nocap : at most 5 open trades (locked) / unlimited
  limit / now  : limit order 0.05b better, 10 minutes, then market (locked) / market order at the next open
Signals come at most once per hour, so the 1-hour minimum gap never removes anything. Risk stays 1% of equity per trade, so
'nocap' can carry more total risk at once; the open-risk columns show how much. Drawdown is on closed trades only (open
losses are not marked to market), which understates it when many trades overlap.
Periods: dev 2022-2024, test 2025 -> 2026-10-08, recent 2026-10-08 -> end of the live bundle history. The test and recent
periods have been looked at before: descriptive only, not a selection.
    python model_training/exp_no_cap.py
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

import strategy_h1 as st  # noqa: E402
import exp_exec_variants as ex  # noqa: E402

OUT = ex.V2 / "exp_no_cap"
NOCAP = 10**9
VARIANTS = {"cap5 limit (locked)": (5, "limit_pullback"), "nocap limit": (NOCAP, "limit_pullback"),
            "cap5 now": (5, "next_open"), "nocap now": (NOCAP, "next_open")}
RECENT_START = pd.Timestamp("2026-10-08 11:00", tz="UTC")


def recent_rows(D, cfg) -> pd.DataFrame:
    """Signals after the walk-forward, from the prediction history of the live bundle (same thresholds as live)."""
    b = st.load_bundle(ex.V2 / "models_final.zip")
    H = b["history"].sort_values("t_ns")
    pos = {v: i for i, v in enumerate(D.ds.timestamp_ns.astype(np.int64))}
    H = H[H.t_ns.isin(pos)].reset_index(drop=True)
    t, p, pu = H.t_ns.to_numpy(np.int64), H.p_touch.to_numpy(float), H.p_up.to_numpy(float)
    out = np.flatnonzero(t >= RECENT_START.value)
    tt, tl, ts = (x[:, 0, 0] for x in st.rolling_thresholds(t, p, pu, out, cfg, [cfg.touch_top], [cfg.dir_top]))
    d, ok = pu[out] - 0.5, p[out] >= tt
    long_, short = ok & (d >= tl) & (d > 0), ok & (-d >= ts) & (d < 0)
    sel = long_ | short
    smp = np.array([pos[v] for v in t[out][sel]])
    return pd.DataFrame({"t_ns": t[out][sel], "b": D.ds.barrier_pct[smp], "side": np.where(long_[sel], 1, -1), "sample": smp})


def exposure(T: pd.DataFrame, risk: float) -> dict:
    """Largest number of trades open at once (all, same side), the open risk then, and the largest position / equity."""
    ev = sorted([(r.entry_ns, 1, r.side, r.b) for r in T.itertuples()] + [(r.exit_ns, -1, r.side, r.b) for r in T.itertuples()],
                key=lambda x: (x[0], x[1]))
    n = {1: 0, -1: 0}
    notional, top, same, top_notional = 0.0, 0, 0, 0.0
    for _, kind, side, b in ev:
        n[side] += kind
        notional += kind * risk / b
        top, same, top_notional = max(top, n[1] + n[-1]), max(same, n[1], n[-1]), max(top_notional, notional)
    return {"max open": top, "max same side": same, "max open risk %": top * risk * 100, "max position x equity": top_notional}


def row(name: str, T: pd.DataFrame, cfg, years) -> dict:
    if not len(T):
        return {"variant": name, "trades": 0}
    s = st.summarize(T, st.equity_curve(T, cfg.risk_per_trade))
    return {"variant": name, "trades": s["trades"], "R/trade": s["R_per_trade"], "total R": s["total_R"], "win": s["win_rate"],
            "maker": s["maker_share"], "DD R": s["max_dd_R"], "R/DD": s["total_R"] / s["max_dd_R"] if s["max_dd_R"] else np.nan,
            "equity x": s["equity_multiple"], "DD %": s["max_dd_pct"], **exposure(T, cfg.risk_per_trade),
            **{f"R {y}": float(T.R[pd.to_datetime(T.t_ns, utc=True).dt.year == y].sum()) for y in years}}


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say)
    feat = ex.feature_table(D)
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    test_end = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    periods = {
        "dev": (ex.signal_rows(ex.load_P(D, cfg, "dev", say), cfg), st._ns(cfg.dev_end), (2022, 2023, 2024)),
        "test": (ex.signal_rows(ex.load_P(D, cfg, "test", say), cfg).query("t_ns < @test_end.value"), None, (2025, 2026)),
        "recent": (recent_rows(D, cfg), None, (2026,)),
    }
    for ph, (R, end, years) in periods.items():
        rows = []
        for name, (cap, entry) in VARIANTS.items():
            T = ex.run(D, R, feat, {}, replace(cfg, max_positions=cap, entry_mode=entry), end)
            rows.append(row(name, T, cfg, years))
        G = pd.DataFrame(rows)
        G.to_csv(OUT / f"{ph}.csv", index=False)
        say(f"\n== {ph}: {len(R)} signals")
        say(G.round(3).to_string(index=False))
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Offline demo (no network, no database, no LLM): replay from the saved walk-forward record the latest traded signal of
the test period and the latest hour before it that passed the touch gate but not the direction gate. The reason text
comes from the same code the assistant uses.
    python model_training/demo_replay.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.system_tools import describe  # noqa: E402


def pick(W: pd.DataFrame, T: pd.DataFrame) -> tuple[dict, dict]:
    """W: walk-forward hours, T: trades. Chosen by position in time only, never by the result of the trade."""
    traded_at = T.signal_time.max()
    traded = W[W.timestamp == traded_at].iloc[0].to_dict()
    traded["trade"] = T[T.signal_time == traded_at].iloc[0].to_dict()
    thr_side = W.thr_long.where(W.side > 0, W.thr_short)
    quiet = W[(W.p_touch >= W.thr_touch) & (W.conf < thr_side)]
    before = quiet[quiet.timestamp < traded_at]
    return traded, (before if len(before) else quiet).sort_values("timestamp").iloc[-1].to_dict()


def explain(h: dict) -> dict:
    open_ms = int(pd.Timestamp(h["timestamp"]).value // 1_000_000)
    return describe({"hour_open_ms": open_ms, "event_time_ms": open_ms + 3_600_000, "close": h["close"],
                     "signal": {k: h[k] for k in ("p_touch", "thr_touch", "p_up", "conf", "thr_long", "thr_short")},
                     "decision": {"good": bool(h["signal"]), "side": "LONG" if h["side"] > 0 else "SHORT"}})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = ROOT / "artifacts" / "1h_strategy_v2"
    W, T = pd.read_csv(out / "walkforward_signals.csv"), pd.read_csv(out / "backtest_trades.csv")
    traded, quiet = pick(W, T)
    for title, h in (("An hour with a trade", traded), ("An hour that did not qualify", quiet)):
        print(f"\n=== {title} (backtest record, not live, not advice)")
        for k, v in explain(h).items():
            print(f"  {k}: {round(v, 4) if isinstance(v, float) else v}")
        if "trade" in h:
            t = h["trade"]
            print(f"  trade: {t['side_name']} entry {t['entry']:.1f} at {t['entry_time']} -> exit {t['exit']:.1f} at "
                  f"{t['exit_time']}, {t['result']}, {t['R']:+.2f}R")


if __name__ == "__main__":
    main()

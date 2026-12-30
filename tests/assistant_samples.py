"""One trade with its signal, and an assistant that answers from them; shared by the assistant tests."""
from assistant import agent
from assistant.config import Settings
from assistant.store import MemoryStore

SIG = {"signal_id": "s1", "close": 100000.0, "event_time_ms": 1_700_000_000_000,
       "signal": {"p_touch": 0.62, "p_up": 0.58, "conf": 0.08, "b_pct": 0.012, "thr_touch": 0.55, "thr_long": 0.07,
                  "thr_short": 0.09, "touch_ok": True, "dir_ok": True, "history_hours": 3000},
       "decision": {"good": True, "side": "LONG", "tp_pct": 0.012, "sl_pct": 0.012, "tp_ref": 101200.0, "sl_ref": 98800.0, "rule": "x"},
       "explain": {"touch": {"bias": -1.0, "total": 0.5, "top": [{"feature": "rv_24h", "value": 0.02, "contrib": 0.4}]},
                   "direction": {"bias": 0.0, "total": 0.3, "top": [{"feature": "unknown_feat_x", "value": None, "contrib": -0.2}]},
                   "note": "n"}}
TR = {"trade_id": "t1abcdef", "signal_id": "s1", "hour_open_ms": 1_700_000_000_000 - 3_600_000, "side": 1, "b_pct": 0.012,
      "status": "TP", "entry_ms": 1, "entry": 100010.0, "entry_ref": 100000.0, "tp": 101210.0, "sl": 98810.0, "risk_frac": 0.01,
      "exit_ms": 2, "exit_close_ms": 3, "exit_price": 101210.0, "r_gross": 1.0, "r_net": 0.93, "equity_after": 1.05,
      "last_bar_ms": 3, "state": {"maker": True}, "decision_ms": 1}


def mk(llm=None, key="k"):
    return agent.Assistant(MemoryStore(trades=[TR], signals=[SIG]), Settings(api_key=key), llm)

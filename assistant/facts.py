"""Build the 'facts' for a trade from precomputed data. The LLM may only rephrase the numbers found here."""
from __future__ import annotations

from .store import ms_to_dt

# Short descriptions of feature groups (matched by prefix/keyword in the name). Unknown features -> default description.
# Keep descriptions free of digits so numcheck does not extract stray numbers from feature metadata.
_GLOSS = [
    ("top_minus_crowd", "top-trader positioning minus crowd positioning"),
    ("_x_ret", "open interest change aligned with price return"),
    ("close_loc", "close position within the candle range"),
    ("trade_size", "average size per trade"),
    ("trades_rz", "abnormal trade count"),
    ("retrace", "retracement ratio of the current leg"),
    ("barrier", "volatility barrier width"),
    ("funding", "funding rate of the perpetual contract"),
    ("sigma", "price volatility (sigma)"),
    ("trend", "normalized price trend"),
    ("pivot", "recent swing pivot structure"),
    ("taker", "aggressive (taker) buy/sell pressure"),
    ("prem", "futures-to-spot premium index"),
    ("rvol", "relative trading volume"),
    ("hour", "hour of day (session effect)"),
    ("dow", "day of week"),
    ("_adisp", "price displacement over the window or leg"),
    ("_jump", "largest single-bar jump share"),
    ("_dur", "duration of the price leg"),
    ("_rng", "recent high-low price range"),
    ("_er", "price path efficiency ratio"),
    ("_up", "distance from recent high"),
    ("_dn", "distance from recent low"),
    ("rel_", "size or duration ratio between consecutive legs"),
    ("pos1_", "time-price distance to recent confirmed pivot"),
    ("pos2_", "time-price distance to recent confirmed pivot"),
    ("ch_", "pivot channel width or convergence"),
    ("lvl_", "proximity or density of pivot price levels"),
    ("_ls", "long/short position or account ratio"),
    ("ls_", "long/short position ratio"),
    ("rv", "realized volatility of price"),
    ("vol", "volatility / trading volume"),
    ("ret", "price return over the corresponding window"),
    ("oi", "open interest (open positions)"),
    ("basis", "price gap between futures and spot"),
    ("range", "candle range"),
]
DEFAULT_GLOSS = "model input feature (no specific description yet)"


def gloss(name: str) -> str:
    n = (name or "").lower()
    for key, text in _GLOSS:
        if key in n:
            return text
    return DEFAULT_GLOSS


def _top(block: dict | None) -> list[dict]:
    if not block:
        return []
    return [{"feature": t["feature"], "meaning": gloss(t["feature"]), "value": t.get("value"),
             "contribution": t.get("contrib"), "effect": "pushes up" if (t.get("contrib") or 0) > 0 else "pulls down"}
            for t in block.get("top", [])]


def _utc_min(ms: int | None) -> str | None:
    if not ms or ms < 946_684_800_000:
        return None
    return ms_to_dt(ms).strftime("%Y-%m-%d %H:%M")


def build_trade_facts(trade: dict, signal: dict | None) -> dict:
    sg = (signal or {}).get("signal") or {}
    dc = (signal or {}).get("decision") or {}
    ex = (signal or {}).get("explain")
    closed = trade.get("r_net") is not None
    p_up = sg.get("p_up")
    conf = sg.get("conf") if sg.get("conf") is not None else (abs(p_up - 0.5) if p_up is not None else None)
    f = {
        "trade_id": trade["trade_id"][:8],
        "side": trade["side_name"],
        "status": trade["status"],
        "signal_time_utc": ms_to_dt(trade["hour_open_ms"]).strftime("%Y-%m-%d %H:%M"),
        "entry_time_utc": _utc_min(trade.get("entry_ms")),
        "close_price": (signal or {}).get("close"),
        "p_touch": sg.get("p_touch"), "thr_touch": sg.get("thr_touch"),
        "p_up": p_up, "direction_confidence": conf,
        "thr_long": sg.get("thr_long"), "thr_short": sg.get("thr_short"),
        "b_pct": trade.get("b_pct"),
        "TP": trade.get("tp") or dc.get("tp_ref"), "SL": trade.get("sl") or dc.get("sl_ref"),
        "entry_price": trade.get("entry"), "entered_via_limit_maker": trade.get("maker"),
        "risk_per_trade": trade.get("risk_frac"),
        "rule": dc.get("rule"),
        "result": ({"exit_time_utc": _utc_min(trade.get("exit_close_ms") or trade.get("exit_ms")),
                    "exit_price": trade.get("exit_price"), "r_gross": trade.get("r_gross"), "r_net": trade.get("r_net"),
                    "pct_of_account": trade.get("pnl_pct")} if closed else None),
        "explanation": ({"touch": _top(ex.get("touch")), "direction": _top(ex.get("direction")),
                         "note": ex.get("note")} if ex else None),
    }
    return f

"""Read-only tools over the rest of the system: hourly signals, backtest, pipeline freshness.
Reasons ("why no signal") are decided here, in code; the model only rephrases them."""
from __future__ import annotations

import re
from datetime import datetime, timezone

from . import charts

HOUR_MS = 3_600_000
STALE_MINUTES = 10

TOOLS = [
    {"name": "get_signals", "description": "Hourly model signals, including hours without a trade and the reason. Use hour='latest' or "
     "'YYYY-MM-DD HH:00' (UTC, candle open) for one hour, or hours=N for the last N hours.",
     "input_schema": {"type": "object", "properties": {"hour": {"type": "string"}, "hours": {"type": "integer"}}}},
    {"name": "backtest", "description": "Simulated BACKTEST trades on past data (not paper, not real). Call ONLY when the user explicitly asks about backtest or simulated historical results. period: all, YYYY or YYYY-MM.",
     "input_schema": {"type": "object", "properties": {"period": {"type": "string"}}}},
    {"name": "system_status", "description": "Whether the pipeline services and the hourly signals are up to date.",
     "input_schema": {"type": "object", "properties": {}}},
]


def _utc(ms: int, fmt: str = "%Y-%m-%d %H:%M") -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime(fmt)


def _open_ms(p: dict) -> int:
    return int(p.get("hour_open_ms") or p["event_time_ms"] - HOUR_MS)


def describe(p: dict) -> dict:
    s, d = p.get("signal") or {}, p.get("decision") or {}
    p_touch, thr, p_up = s.get("p_touch"), s.get("thr_touch"), s.get("p_up")
    side = d.get("side") or ("LONG" if (p_up or 0.5) > 0.5 else "SHORT")
    conf = s.get("conf") if s.get("conf") is not None else (None if p_up is None else abs(p_up - 0.5))
    thr_side = s.get("thr_long") if side == "LONG" else s.get("thr_short")
    touch_ok = s.get("touch_ok", None if thr is None or p_touch is None else p_touch >= thr)
    dir_ok = s.get("dir_ok", None if thr_side is None or conf is None else conf >= thr_side)
    good = bool(d.get("good", bool(touch_ok and dir_ok)))
    if thr is None or p_touch is None:
        reason = "no signal: the thresholds are not available for this hour"
    elif good and d.get("admitted") is False:
        reason = f"signal given but not traded: {d.get('skip_reason') or 'portfolio rule'}"
    elif good:
        reason = "signal given"
    elif not touch_ok:
        reason = "no signal: the touch probability is below its threshold"
    elif not dir_ok:
        reason = "no signal: the touch filter passed but the direction score is not strong enough"
    else:
        reason = "no signal"
    return {"hour_utc": _utc(_open_ms(p), "%Y-%m-%d %H:00"), "close_price": p.get("close"), "p_touch": p_touch,
            "thr_touch": thr, "touch_filter_passed": touch_ok, "p_up": p_up, "direction_confidence": conf,
            "leaning": side, "thr_direction_for_leaning_side": thr_side, "direction_filter_passed": dir_ok,
            "signal": good, "reason": reason}


def get_signals(a, args: dict, now: int) -> dict:
    rows = a.store.signals(0, 5000)
    rows = [p for p in rows if p.get("signal") and p.get("event_time_ms", 0) <= now]
    if not rows:
        return {"error": "no hourly signals are recorded"}
    rows.sort(key=lambda p: p["event_time_ms"], reverse=True)
    age = round((now - rows[0]["event_time_ms"]) / HOUR_MS, 1)
    hour = str(args.get("hour") or "").strip().lower()
    if hour == "latest":
        picked = rows[:1]
    elif hour:
        picked = [p for p in rows if _utc(_open_ms(p), "%Y-%m-%d %H:00") == hour.replace("t", " ")[:13] + ":00"]
        if not picked:
            return {"error": "no signal record for that hour"}
    else:
        n = max(1, min(int(args.get("hours") or 24), 48))
        picked = [p for p in rows if p["event_time_ms"] > now - n * HOUR_MS]
    out = [describe(p) for p in picked]
    return {"latest_age_hours": age, "hours_returned": len(out), "signals_given": sum(s["signal"] for s in out),
            "signals": out[:48]}


def backtest(a, args: dict) -> dict:
    period = str(args.get("period") or "all").strip().lower()
    if period != "all" and not re.fullmatch(r"20\d\d(-(0[1-9]|1[0-2]))?", period):
        return {"error": "period must be all, YYYY or YYYY-MM"}
    trades = charts.load_backtest(a.settings.artifacts_dir)
    if period != "all":
        trades = [t for t in trades if _utc(t["entry_ms"]).startswith(period)]
    if not trades:
        return {"error": "no backtest trades in this period"}
    r = [t["R"] for t in trades]
    cum = peak = drawdown = 0.0
    for t in sorted(trades, key=lambda t: t["exit_ms"]):
        cum += t["R"]
        peak = max(peak, cum)
        drawdown = max(drawdown, peak - cum)
    by: dict = {"TP": 0, "SL": 0, "TIMEOUT": 0}
    for t in trades:
        by[t["result"]] = by.get(t["result"], 0) + 1
    return {"kind": "backtest: simulated on past data, not paper or real trades", "period": period, "trades": len(trades),
            "total_r": round(sum(r), 2), "avg_r_per_trade": round(sum(r) / len(r), 3),
            "win_rate_pct": round(100 * sum(x > 0 for x in r) / len(r), 1), "max_drawdown_r": round(drawdown, 2),
            "best_r": round(max(r), 2), "worst_r": round(min(r), 2),
            "long": sum(t["side"] > 0 for t in trades), "short": sum(t["side"] < 0 for t in trades), "by_result": by,
            "first_entry_utc": _utc(trades[0]["entry_ms"]), "last_entry_utc": _utc(trades[-1]["entry_ms"]),
            "recent_trades": [{"entry_utc": _utc(t["entry_ms"]), "side": "LONG" if t["side"] > 0 else "SHORT",
                               "result": t["result"], "r": round(t["R"], 2)} for t in trades[-10:]]}


def system_status(a, now: int) -> dict:
    """Service names and delays only: never the heartbeat details (they may describe the infrastructure)."""
    services = []
    for b in sorted(a.store.heartbeats(), key=lambda b: b["service"]):
        minutes = round((now - b["updated_ms"]) / 60_000, 1)
        services.append({"service": b["service"], "minutes_since_update": minutes,
                         "state": "ok" if minutes <= STALE_MINUTES else "delayed"})
    rows = [p for p in a.store.signals(0, 5000) if p.get("event_time_ms", 0) <= now]
    age = round((now - max(p["event_time_ms"] for p in rows)) / HOUR_MS, 1) if rows else None
    late = not services or any(s["state"] != "ok" for s in services) or age is None or age > 2
    return {"overall": "delayed" if late else "ok", "latest_signal_age_hours": age, "services": services}

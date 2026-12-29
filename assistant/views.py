"""Data for the web page: signals (with size/TP/SL/reason), overview, charts."""
from __future__ import annotations

from . import charts, explain as E, facts as F
from .store import now_ms, ms_to_dt

STATUS_TEXT = {"PENDING": "Pending fill (limit)", "OPEN": "Open", "TP": "Closed · hit TP", "SL": "Closed · hit SL",
               "TIMEOUT": "Closed · timed out", "ANOMALY": "Closed · abnormal exit"}
TABS = {"paper": None, "90": 90, "180": 180, "360": 360}


def _sizing(t: dict, equity: float | None, settings) -> tuple[float | None, float | None]:
    entry = t.get("entry") or t.get("entry_ref")
    b = t.get("b_pct")
    if not entry or not b or not equity:
        return None, None
    risk = t.get("risk_frac") or settings.risk_per_trade
    notional = risk * equity * settings.account_usdt / b
    return notional, notional / entry


def _position_pct(t: dict, settings) -> float | None:
    """Position value / equity (%) = risk per trade / b: the size is chosen so that hitting the SL (distance b) loses exactly the `risk` share of equity."""
    b = t.get("b_pct")
    return 100 * (t.get("risk_frac") or settings.risk_per_trade) / b if b else None


def signals_view(store, settings, limit: int = 3) -> list[dict]:
    out = []
    equity = (store.state() or {}).get("equity")
    for t in [x for x in store.trades(None, limit + 5) if x["status"] != "CANCELLED"][:limit]:
        sig = store.signal(t["signal_id"]) or {}
        sg, dc = sig.get("signal") or {}, sig.get("decision") or {}
        f = F.build_trade_facts(t, sig or None)
        rec = store.get_explanation(t["trade_id"])
        why, mode = (rec["text"], rec["mode"]) if rec else (E.template_text(f), "template")
        eq_before = (t["equity_after"] / (1 + (t.get("risk_frac") or 0) * (t.get("r_net") or 0))) if t.get("equity_after") and t.get("r_net") is not None else equity
        notional, btc = _sizing(t, eq_before, settings)
        entry = t.get("entry") or t.get("entry_ref") or sig.get("close")
        r = t.get("r_net")
        out.append({
            "id": t["trade_id"][:8], "side": t["side_name"], "status": t["status"], "status_text": STATUS_TEXT.get(t["status"], t["status"]),
            "signal_time": ms_to_dt(t["hour_open_ms"]).strftime("%Y-%m-%d %H:%M"), "p_touch": sg.get("p_touch"), "p_up": sg.get("p_up"),
            "risk_pct": (t.get("risk_frac") or settings.risk_per_trade) * 100,
            "position_pct_equity": _position_pct(t, settings), "volume_btc": btc, "notional_usd": notional,
            "entry": entry, "maker": t.get("maker"), "tp": t.get("tp") or dc.get("tp_ref"), "sl": t.get("sl") or dc.get("sl_ref"),
            "tp_pct": dc.get("tp_pct") or t.get("b_pct"), "sl_pct": dc.get("sl_pct") or t.get("b_pct"),
            "why": why, "why_mode": mode, "r_net": r, "pnl_pct": t.get("pnl_pct"), "features": f.get("explanation")})
    return out


def overview(store, settings) -> dict:
    px = store.last_price()
    st = store.state() or {}
    allt = store.trades(None)
    first = store.first_signal_ms()
    if settings.paper_since:
        from datetime import datetime, timezone
        first = int(datetime.fromisoformat(settings.paper_since).replace(tzinfo=timezone.utc).timestamp() * 1000)
    eq = st.get("equity")
    return {"price": px[0] if px else None, "price_ms": px[1] if px else None, "equity": eq,
            "equity_usd": round(float(eq) * settings.account_usdt, 2) if eq is not None else None,
            "paper_since_ms": first, "trades_total": len([t for t in allt if t["status"] != "CANCELLED"]),
            "open_trades": len([t for t in allt if t["status"] in ("OPEN", "PENDING")]),
            "open_exposure_pct": round(sum(_position_pct(t, settings) or 0 for t in allt if t["status"] in ("OPEN", "PENDING")), 2), "account_usdt": settings.account_usdt,
            "now_ms": now_ms(), "llm": settings.llm_enabled}


def chart_view(store, settings, source: charts.CandleSource, tab: str) -> dict:
    if tab not in TABS:
        raise ValueError("tab must be paper | 90 | 180 | 360")
    last = source.last_ms()
    end = (last // charts.H * charts.H) if last else now_ms() // charts.H * charts.H
    if tab == "paper":
        trades = charts.paper_trades(store.trades(None))
        first = store.first_signal_ms()
        if settings.paper_since:
            from datetime import datetime, timezone
            start = int(datetime.fromisoformat(settings.paper_since).replace(tzinfo=timezone.utc).timestamp() * 1000)
        else:
            start = (first or end - 14 * charts.DAY) - charts.H
        start = min(start, end - 3 * charts.DAY)
        label = "Paper trade"
    else:
        trades = charts.load_backtest(settings.artifacts_dir)
        start = end - TABS[tab] * charts.DAY
        label = f"Backtest {tab} days"
    out = charts.build_view(trades, start, end, settings.risk_per_trade)
    out.update(tab=tab, label=label, risk_pct=settings.risk_per_trade * 100, tf=charts.pick_tf((end - start) / charts.DAY))
    return out

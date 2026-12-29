"""Read-only tools for the agent. Every number returned is precomputed; the LLM only rephrases it."""
from __future__ import annotations

from . import facts as F, metrics, system_tools as S, views
from .store import now_ms

TOOLS = [
    {"name": "get_trade", "description": "Get the facts of one PAPER trade (entry/exit times, probabilities, TP/SL, result, contributing features). ref: 'latest', 'last_loss' or a trade id.",
     "input_schema": {"type": "object", "properties": {"ref": {"type": "string"}}, "required": ["ref"]}},
    {"name": "list_trades", "description": "List recent PAPER trades (at most 20). Optional status: OPEN, PENDING, TP, SL, TIMEOUT, ANOMALY, CANCELLED.",
     "input_schema": {"type": "object", "properties": {"limit": {"type": "integer"}, "status": {"type": "string"}}}},
    {"name": "performance", "description": "Performance statistics of closed PAPER trades (the default for all questions about system results, total R, win rate, account return %, max drawdown in R or %, best/worst trade, or losing streaks — unless the user explicitly asks for backtest). period: all, 7d, 30d, 90d, month, ytd, or YYYY-MM.",
     "input_schema": {"type": "object", "properties": {"period": {"type": "string"}}}},
    {"name": "current_state", "description": "Paper trades currently open or waiting to fill, and the current paper equity.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "search_knowledge", "description": "Search the strategy documents, validation results, risks and glossary. Returns passages with ids for citation.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    *S.TOOLS,
]
READ_ONLY = {t["name"] for t in TOOLS}


def run(a, name: str, args: dict):
    st, cfg = a.store, a.settings
    if name == "get_trade":
        t = st.resolve_trade(args.get("ref", ""))
        if not t:
            return {"error": "trade not found"}
        out = F.build_trade_facts(t, st.signal(t["signal_id"]))
        out["position_pct_equity"] = views._position_pct(t, cfg)      # position value / equity (%), so investors can scale a similar size
        return out
    if name == "list_trades":
        n = max(1, min(int(args.get("limit") or 10), 20))
        sts = [args["status"].upper()] if args.get("status") else None
        return [{"trade_id": t["trade_id"][:8], "side": t["side_name"], "status": t["status"], "r_net": t.get("r_net"),
                 "hour_utc": F.ms_to_dt(t["hour_open_ms"]).strftime("%Y-%m-%d %H:%M")} for t in st.trades(sts, n)]
    if name == "performance":
        try:
            lo, hi, label = metrics.period_bounds(args.get("period") or "all", now_ms())
        except ValueError as e:
            return {"error": str(e)}
        all_trades = st.trades()
        out = metrics.performance(metrics.window(all_trades, lo, hi), cfg.start_equity)
        out["period_label"] = label
        if out.get("closed_trades") == 0:
            out["note"] = "no closed paper trades are recorded in this period"
            all_cl = metrics.closed_sorted(all_trades)
            if all_cl:
                out["recorded_from"] = metrics.iso(all_cl[0]["exit_close_ms"])
                out["recorded_to"] = metrics.iso(all_cl[-1]["exit_close_ms"])
        return out
    if name == "current_state":
        op = st.trades(["OPEN", "PENDING"])
        return {"paper_equity": st.state().get("equity"),
                "open_trades": [{"trade_id": t["trade_id"][:8], "side": t["side_name"], "status": t["status"],
                                  "TP": t.get("tp"), "SL": t.get("sl")} for t in op]}
    if name == "search_knowledge":
        return a.kb.search(args.get("query", ""))
    if name == "get_signals":
        return S.get_signals(a, args, now_ms())
    if name == "backtest":
        return S.backtest(a, args)
    if name == "system_status":
        return S.system_status(a, now_ms())
    return {"error": f"unknown tool: {name}"}

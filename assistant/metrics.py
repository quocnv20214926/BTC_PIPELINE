"""Performance metrics computed in code (the LLM never computes numbers). Same %-of-account method as the public page (public_site.py)."""

from __future__ import annotations

from datetime import datetime, timezone

CLOSED = ("TP", "SL", "ANOMALY", "TIMEOUT")
DAY_MS = 86_400_000


def pnl_pct(risk_frac: float, r_net: float, equity_after: float) -> float:
    """Profit / loss of a trade as a % of the account at the time the trade closes."""
    before = equity_after - risk_frac * r_net
    return 100.0 * risk_frac * r_net / before


def max_drawdown(values: list[float]) -> float:
    """Maximum drawdown of the cumulative curve (in R)."""
    peak = cum = dd = 0.0
    for v in values:
        cum += v
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
    return dd


def closed_sorted(trades: list[dict]) -> list[dict]:
    out = [t for t in trades if t.get("status") in CLOSED and t.get("r_net") is not None and t.get("exit_close_ms")]
    return sorted(out, key=lambda t: t["exit_close_ms"])


def performance(trades: list[dict], start_equity: float = 1.0) -> dict:
    """Summary of CLOSED trades (after fees). R unit = the trade's initial risk (1R = distance to the SL)."""
    cl = closed_sorted(trades)
    n = len(cl)
    if n == 0:
        return {"closed_trades": 0}
    r = [float(t["r_net"]) for t in cl]
    wins = sum(1 for x in r if x > 0)
    dd_r = max_drawdown(r)
    eq0 = float(cl[0]["equity_after"]) - float(cl[0]["risk_frac"]) * r[0]       # equity just before the first closed trade
    eq_start = eq0 if eq0 > 0 else start_equity
    peak, dd_pct, streak, worst_streak = eq_start, 0.0, 0, 0
    for t, x in zip(cl, r):
        eq = float(t["equity_after"])
        peak = max(peak, eq)
        dd_pct = max(dd_pct, 100.0 * (1 - eq / peak))
        streak = streak + 1 if x <= 0 else 0
        worst_streak = max(worst_streak, streak)
    eq_end = float(cl[-1]["equity_after"])
    by = {k: sum(1 for t in cl if t["status"] == k) for k in CLOSED}
    return {
        "closed_trades": n, "wins": wins, "losses": n - wins, "win_rate_pct": round(100.0 * wins / n, 1),
        "total_r": round(sum(r), 2), "avg_r_per_trade": round(sum(r) / n, 3),
        "max_drawdown_r": round(dd_r, 2), "r_over_drawdown": round(sum(r) / dd_r, 2) if dd_r > 0 else None,
        "return_pct_account": round(100.0 * (eq_end / eq_start - 1), 2),
        "max_drawdown_pct_account": round(dd_pct, 2),
        "best_trade_r": round(max(r), 2), "worst_trade_r": round(min(r), 2),
        "longest_losing_streak": worst_streak,
        "by_result": by,
        "from": iso(cl[0]["exit_close_ms"]), "to": iso(cl[-1]["exit_close_ms"]),
    }


def iso(ms: int | None) -> str | None:
    return None if ms is None else datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def window(trades: list[dict], since_ms: int | None = None, until_ms: int | None = None) -> list[dict]:
    """Trades closed within [since_ms, until_ms), by close time."""
    out = []
    for t in closed_sorted(trades):
        x = t["exit_close_ms"]
        if (since_ms is None or x >= since_ms) and (until_ms is None or x < until_ms):
            out.append(t)
    return out


def period_bounds(period: str, now_ms: int) -> tuple[int | None, int | None, str]:
    """period: all | 7d | 30d | 90d | month (this month) | ytd (year to date) | YYYY-MM. Returns (since, until, label)."""
    p = (period or "all").strip().lower()
    now = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)
    if p == "all":
        return None, None, "all time"
    if p.endswith("d") and p[:-1].isdigit():
        d = int(p[:-1])
        return now_ms - d * DAY_MS, None, f"last {d} days"
    if p == "month":
        s = datetime(now.year, now.month, 1, tzinfo=timezone.utc)
        return int(s.timestamp() * 1000), None, f"month {now.month}/{now.year}"
    if p == "ytd":
        s = datetime(now.year, 1, 1, tzinfo=timezone.utc)
        return int(s.timestamp() * 1000), None, f"year to date {now.year}"
    if len(p) == 7 and p[4] == "-" and p[:4].isdigit() and p[5:].isdigit():
        y, m = int(p[:4]), int(p[5:])
        if 1 <= m <= 12:
            s = datetime(y, m, 1, tzinfo=timezone.utc)
            e = datetime(y + (m == 12), m % 12 + 1, 1, tzinfo=timezone.utc)
            return int(s.timestamp() * 1000), int(e.timestamp() * 1000), f"month {m}/{y}"
    raise ValueError("period must be all | 7d | 30d | 90d | month | ytd | YYYY-MM")

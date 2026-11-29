"""Chỉ số hiệu năng tính bằng code (LLM không tự tính số). Cùng cách tính % tài khoản với trang công khai (public_site.py)."""

from __future__ import annotations

from datetime import datetime, timezone

CLOSED = ("TP", "SL", "ANOMALY", "TIMEOUT")
DAY_MS = 86_400_000


def pnl_pct(risk_frac: float, r_net: float, equity_after: float) -> float:
    """Lãi / lỗ của một lệnh theo % tài khoản tại lúc đóng lệnh."""
    before = equity_after - risk_frac * r_net
    return 100.0 * risk_frac * r_net / before


def max_drawdown(values: list[float]) -> float:
    """Sụt giảm tối đa của đường cộng dồn (đơn vị R)."""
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
    """Tóm tắt các lệnh ĐÃ ĐÓNG (đã tính phí). Đơn vị R = rủi ro ban đầu của lệnh (1R = khoảng cách tới SL)."""
    cl = closed_sorted(trades)
    n = len(cl)
    if n == 0:
        return {"lenh_da_dong": 0}
    r = [float(t["r_net"]) for t in cl]
    wins = sum(1 for x in r if x > 0)
    dd_r = max_drawdown(r)
    eq0 = float(cl[0]["equity_after"]) - float(cl[0]["risk_frac"]) * r[0]       # vốn ngay trước lệnh đóng đầu tiên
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
        "lenh_da_dong": n, "thang": wins, "thua": n - wins, "ti_le_thang_pct": round(100.0 * wins / n, 1),
        "tong_R": round(sum(r), 2), "R_tb_moi_lenh": round(sum(r) / n, 3),
        "sut_giam_toi_da_R": round(dd_r, 2), "R_tren_sut_giam": round(sum(r) / dd_r, 2) if dd_r > 0 else None,
        "loi_nhuan_pct_tai_khoan": round(100.0 * (eq_end / eq_start - 1), 2),
        "sut_giam_toi_da_pct_tai_khoan": round(dd_pct, 2),
        "lenh_tot_nhat_R": round(max(r), 2), "lenh_te_nhat_R": round(min(r), 2),
        "chuoi_thua_dai_nhat": worst_streak,
        "theo_ket_qua": by,
        "tu": iso(cl[0]["exit_close_ms"]), "den": iso(cl[-1]["exit_close_ms"]),
    }


def iso(ms: int | None) -> str | None:
    return None if ms is None else datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def window(trades: list[dict], since_ms: int | None = None, until_ms: int | None = None) -> list[dict]:
    """Lệnh đã đóng trong [since_ms, until_ms) theo thời điểm đóng."""
    out = []
    for t in closed_sorted(trades):
        x = t["exit_close_ms"]
        if (since_ms is None or x >= since_ms) and (until_ms is None or x < until_ms):
            out.append(t)
    return out


def period_bounds(period: str, now_ms: int) -> tuple[int | None, int | None, str]:
    """period: all | 7d | 30d | 90d | month (tháng này) | ytd (từ đầu năm) | YYYY-MM. Trả (since, until, nhãn)."""
    p = (period or "all").strip().lower()
    now = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)
    if p == "all":
        return None, None, "toàn bộ thời gian"
    if p.endswith("d") and p[:-1].isdigit():
        d = int(p[:-1])
        return now_ms - d * DAY_MS, None, f"{d} ngày gần nhất"
    if p == "month":
        s = datetime(now.year, now.month, 1, tzinfo=timezone.utc)
        return int(s.timestamp() * 1000), None, f"tháng {now.month}/{now.year}"
    if p == "ytd":
        s = datetime(now.year, 1, 1, tzinfo=timezone.utc)
        return int(s.timestamp() * 1000), None, f"từ đầu năm {now.year}"
    if len(p) == 7 and p[4] == "-" and p[:4].isdigit() and p[5:].isdigit():
        y, m = int(p[:4]), int(p[5:])
        if 1 <= m <= 12:
            s = datetime(y, m, 1, tzinfo=timezone.utc)
            e = datetime(y + (m == 12), m % 12 + 1, 1, tzinfo=timezone.utc)
            return int(s.timestamp() * 1000), int(e.timestamp() * 1000), f"tháng {m}/{y}"
    raise ValueError("period phải là all | 7d | 30d | 90d | month | ytd | YYYY-MM")

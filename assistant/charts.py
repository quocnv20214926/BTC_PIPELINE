"""Chart data: 1h candles (5m file + DB), backtest/paper trades, PnL curve, drawdown, R/DD."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

H = 3_600_000
DAY = 24 * H
MAX_CANDLES = 240
# The backtest CSVs in artifacts/ store the timeout result as a legacy Vietnamese label (the persisted value is kept unchanged;
# it is written with unicode escapes here so the source stays English). It is mapped to the English status TIMEOUT.
RESULT_MAP = {"h\u1ebft gi\u1edd": "TIMEOUT", "timeout": "TIMEOUT"}


TF_MS = {"5m": 300_000, "15m": 900_000, "1h": H, "4h": 4 * H, "1d": DAY}
MAX_REQ_CANDLES = 3000


def pick_tf(days: float, max_candles: int = 700) -> str:
    """Smallest timeframe for which the whole viewed range still fits within max_candles candles."""
    for name, ms in TF_MS.items():
        if days * DAY / ms <= max_candles:
            return name
    return "1d"


def trade_levels(t: dict) -> dict:
    """Add tp/sl (prices) to a trade. Keep them if present; for backtests derive them from the exit price (TP = SL, symmetric around the entry)."""
    out = dict(t)
    if out.get("tp") is not None and out.get("sl") is not None:
        return out
    e, side = out.get("entry"), out.get("side")
    if e is None or not side:
        out.setdefault("tp", None); out.setdefault("sl", None)
        return out
    x, res = out.get("exit"), out.get("result")
    if res in ("TP", "SL") and x is not None:
        d = abs(x - e)
    else:
        d = e * float(out.get("b") or 0)
    out["tp"], out["sl"] = e + side * d, e - side * d
    return out


def curve_stats(trades: list[dict]) -> dict:
    ts = sorted((t for t in trades if t.get("exit_ms") is not None), key=lambda t: t["exit_ms"])
    cum = peak = max_dd = 0.0
    peak_t = ts[0]["exit_ms"] if ts else None
    dd_from = dd_to = None
    pts, dds, rdd = [], [], []
    wins = 0
    for t in ts:
        cum += float(t["R"]); wins += t["R"] > 0
        if cum > peak:
            peak, peak_t = cum, t["exit_ms"]
        dd = peak - cum
        if dd > max_dd:
            max_dd, dd_from, dd_to = dd, peak_t, t["exit_ms"]
        pts.append([t["exit_ms"], round(cum, 4)]); dds.append([t["exit_ms"], round(dd, 4)])
        rdd.append([t["exit_ms"], round(cum / max_dd, 4) if max_dd >= 1.0 else 0.0])   # below 1R of drawdown the ratio is not meaningful yet
    n = len(ts)
    stats = {"n_trades": n, "wins": wins, "win_rate_pct": round(100 * wins / n, 1) if n else 0.0,
             "total_r": round(cum, 2), "r_per_trade": round(cum / n, 3) if n else 0.0,
             "max_drawdown_r": round(max_dd, 2), "r_over_dd": round(cum / max_dd, 2) if max_dd > 0 else None}
    return {"points": pts, "dd": dds, "rdd": rdd, "max_dd": round(max_dd, 4), "stats": stats,
            "dd_from_ms": dd_from, "dd_to_ms": dd_to}


def equity_stats(trades: list[dict], risk: float = 0.01) -> dict:
    """Compounded equity: each trade risks `risk` x the equity at ENTRY, so 1R = `risk` of equity. Returns % of account."""
    ts = [t for t in trades if t.get("exit_ms") is not None and t.get("R") is not None]
    ev = sorted([(t["entry_ms"], 0, i) for i, t in enumerate(ts)] + [(t["exit_ms"], 1, i) for i, t in enumerate(ts)],
                key=lambda x: (x[0], -x[1]))
    eq, peak, peak_t, max_dd, dd_from, dd_to = 1.0, 1.0, None, 0.0, None, None
    rk, pts, dds, rdd, pnl, wins = {}, [], [], [], [], 0
    for t, kind, i in ev:
        if kind == 0:
            rk[i] = risk * eq
            continue
        before = eq
        eq += rk.pop(i, risk * eq) * float(ts[i]["R"])
        pnl.append(100 * (eq - before) / before); wins += ts[i]["R"] > 0
        if peak_t is None:
            peak_t = t
        if eq > peak:
            peak, peak_t = eq, t
        dd = 100 * (peak - eq) / peak
        if dd > max_dd:
            max_dd, dd_from, dd_to = dd, peak_t, t
        ret = 100 * (eq - 1)
        pts.append([t, round(ret, 4)]); dds.append([t, round(dd, 4)])
        rdd.append([t, round(ret / max_dd, 4) if max_dd >= 1.0 else 0.0])
    n, ret = len(pnl), 100 * (eq - 1)
    stats = {"n_trades": n, "wins": wins, "win_rate_pct": round(100 * wins / n, 1) if n else 0.0,
             "return_pct": round(ret, 2), "pct_per_trade": round(sum(pnl) / n, 3) if n else 0.0,
             "max_drawdown_pct": round(max_dd, 2), "return_over_dd": round(ret / max_dd, 2) if max_dd > 0 else None}
    return {"points": pts, "dd": dds, "rdd": rdd, "max_dd_pct": round(max_dd, 4), "stats": stats, "dd_from_ms": dd_from, "dd_to_ms": dd_to}


def _ms(s: str) -> int:
    return int(datetime.fromisoformat(s.strip()).astimezone(timezone.utc).timestamp() * 1000)


def load_backtest(artifacts_dir: Path) -> list[dict]:
    """The frozen backtest + the recent (out-of-sample) period, merged into one sequence of trades."""
    out, seen = [], set()
    for p in (Path(artifacts_dir) / "backtest_trades.csv", Path(artifacts_dir) / "recent" / "trades.csv"):
        if not p.exists():
            continue
        with p.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                e = _ms(r["entry_time"])
                if e in seen:
                    continue
                seen.add(e)
                res = r.get("result", "")
                out.append({"entry_ms": e, "exit_ms": _ms(r["exit_time"]), "side": int(float(r["side"])), "entry": float(r["entry"]),
                            "exit": float(r["exit"]), "R": float(r["R"]), "result": RESULT_MAP.get(res, res), "b": float(r.get("b") or 0)})
    return sorted(out, key=lambda t: t["entry_ms"])


def paper_trades(store_trades: list[dict]) -> list[dict]:
    out = []
    for t in store_trades:
        if t["status"] in ("CANCELLED", "PENDING") or t.get("entry_ms") is None:
            continue
        closed = t.get("r_net") is not None
        out.append({"entry_ms": int(t["entry_ms"]), "exit_ms": int(t["exit_close_ms"]) if closed and t.get("exit_close_ms") else None,
                    "side": t["side"], "entry": t.get("entry"), "exit": t.get("exit_price"),
                    "R": t.get("r_net"), "result": t["status"], "trade_id": t["trade_id"][:8]})
    return sorted(out, key=lambda t: t["entry_ms"])


def _agg(t, o, h, l, c, step: int) -> list:
    import numpy as np
    if len(t) == 0:
        return []
    b = t // step * step
    idx = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    ends = np.r_[idx[1:], len(t)] - 1
    return np.column_stack([b[idx], o[idx], np.maximum.reduceat(h, idx), np.minimum.reduceat(l, idx), c[ends]]).tolist()


class CandleSource:
    """Candles for every timeframe: the historical 5m file (read once, held in numpy) + 1m candles in the DB for the part newer than the file."""

    TAIL_TTL = 20.0

    def __init__(self, csv_path: Path | None, db=None):
        self.csv_path, self.db, self._a, self._tail = csv_path, db, None, (0.0, None, [])

    def _load(self):
        import numpy as np
        rows: list = []
        p = Path(self.csv_path) if self.csv_path else None
        if p and p.exists():
            with p.open(encoding="utf-8", newline="") as f:
                rd = csv.reader(f)
                head = next(rd, None) or []
                if head:
                    it, io, ih, il, ic = (head.index(c) for c in ("open_time_ms", "open", "high", "low", "close"))
                    need = max(it, io, ih, il, ic)
                    for r in rd:
                        if len(r) <= need:
                            continue                      # blank / truncated row
                        try:
                            rows.append((int(r[it]), float(r[io]), float(r[ih]), float(r[il]), float(r[ic])))
                        except ValueError:
                            continue
        a = np.array(rows, dtype=float).reshape(-1, 5)
        a = a[np.argsort(a[:, 0], kind="stable")]
        if len(a):
            a = a[np.r_[True, a[1:, 0] != a[:-1, 0]]]      # drop duplicate timestamps
        self._a = a

    def _tail_rows(self, since_ms: int) -> list:
        import time
        if self.db is None:
            return []
        now = time.monotonic()
        if self._tail[1] != since_ms or now - self._tail[0] > self.TAIL_TTL:
            self._tail = (now, since_ms, [list(r) for r in self.db.candles_1m(since_ms) if r[0] >= since_ms])
        return self._tail[2]

    def _base(self):
        """(t, o, h, l, c) numpy arrays: CSV + the DB part newer than the CSV."""
        import numpy as np
        if self._a is None:
            self._load()
        a = self._a
        last = int(a[-1, 0]) if len(a) else -1
        tail = self._tail_rows(last + 1 if len(a) else 0)
        if tail:
            a = np.vstack([a, np.array(tail, dtype=float).reshape(-1, 5)])
            a = a[np.argsort(a[:, 0], kind="stable")]
        return a[:, 0].astype("int64"), a[:, 1], a[:, 2], a[:, 3], a[:, 4]

    def last_ms(self) -> int | None:
        t = self._base()[0]
        return int(t[-1]) if len(t) else None

    def range(self, tf: str, from_ms: int, to_ms: int, limit: int = MAX_REQ_CANDLES) -> list:
        import numpy as np
        if tf not in TF_MS:
            raise ValueError("tf must be 5m | 15m | 1h | 4h | 1d")
        step = TF_MS[tf]
        t, o, h, l, c = self._base()
        lo = np.searchsorted(t, int(from_ms) // step * step, "left")
        hi = np.searchsorted(t, int(to_ms), "right")
        rows = _agg(t[lo:hi], o[lo:hi], h[lo:hi], l[lo:hi], c[lo:hi], step)
        return [[int(r[0]), *r[1:]] for r in rows[-max(1, limit):]]

    def hourly(self, start_ms: int, end_ms: int) -> list:
        return self.range("1h", start_ms, end_ms, limit=1 << 30)


def build_view(trades: list[dict], start_ms: int, end_ms: int, risk: float = 0.01) -> dict:
    """Trades in the window (with tp/sl) + the PnL/DD/R-DD curves. Candles are fetched separately via CandleSource.range."""
    sel = [trade_levels(t) for t in trades if start_ms <= t["entry_ms"] <= end_ms]
    return {"trades": sel, "curve": {**curve_stats(sel), "pct": equity_stats(sel, risk)}, "from_ms": start_ms, "to_ms": end_ms}

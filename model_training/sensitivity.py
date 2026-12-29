"""Cost sensitivity and paired calendar-block bootstrap on trade tables (columns entry_ns, exit_ns, side, R, sl_pct)."""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY_NS = 86_400_000_000_000


def _snap_funding_ms(ts_ms: np.ndarray, tol_ms: int = 60_000) -> np.ndarray:
    """Snap exchange settlement jitter (e.g. 08:00:00.002 -> 08:00:00.000) when within tol_ms of an exact hour."""
    t = np.asarray(ts_ms, dtype=np.int64)
    nearest = ((t + 1_800_000) // 3_600_000) * 3_600_000
    return np.where(np.abs(t - nearest) <= tol_ms, nearest, t)


def funding_cost_R(T: pd.DataFrame, funding: pd.DataFrame) -> np.ndarray:
    """Funding paid by each trade, in R: side * sum of the rates settled in (entry, exit] / stop distance.
    Positive = a cost (a long pays a positive rate), negative = received.
    Settlement timestamps within +-60s of an hour boundary are snapped to the exact hour to avoid 1-3 ms jitter."""
    f = funding.copy()
    f["_t_ms"] = _snap_funding_ms(f.funding_time_ms.to_numpy(np.int64))
    f = f.sort_values("_t_ms").drop_duplicates("_t_ms", keep="last")
    t = f["_t_ms"].to_numpy(np.int64) * 1_000_000
    if len(T) and T.exit_ns.max() > t[-1] + DAY_NS // 3:
        raise ValueError("the funding history ends before the last trade exits")
    cum = np.r_[0.0, np.cumsum(f.funding_rate.to_numpy(np.float64))]
    paid = cum[np.searchsorted(t, T.exit_ns.to_numpy(np.int64), side="right")] - cum[
        np.searchsorted(t, T.entry_ns.to_numpy(np.int64), side="right")]
    return T.side.to_numpy(np.float64) * paid / T.sl_pct.to_numpy(np.float64)


def breakeven_extra_cost_bp(T: pd.DataFrame) -> float:
    """Additional round-trip cost (basis points of notional) at which the mean R per trade becomes zero."""
    return float(T.R.mean() / (1.0 / T.sl_pct).mean() * 1e4)


def calendar_daily(T: pd.DataFrame, start: str, end: str) -> tuple[np.ndarray, np.ndarray]:
    """Total R and trade count per day over the whole calendar [start, end), days without trades included.
    A trade is booked on its exit day; an exit after the window goes on the last day."""
    t0, t1 = pd.Timestamp(start, tz="UTC").value, pd.Timestamp(end, tz="UTC").value
    n = int((t1 - t0) // DAY_NS)
    if len(T) and T.exit_ns.min() < t0:
        raise ValueError("a trade exits before the window starts")
    day = np.minimum((T.exit_ns.to_numpy(np.int64) - t0) // DAY_NS, n - 1).astype(np.int64)
    R, count = np.zeros(n), np.zeros(n)
    np.add.at(R, day, T.R.to_numpy(np.float64))
    np.add.at(count, day, 1.0)
    return R, count


def paired_block_bootstrap(Ta: pd.DataFrame, Tb: pd.DataFrame, start: str, end: str, block: int = 7, n_boot: int = 10_000,
                           seed: int = 777) -> dict:
    """Arm a minus arm b on the same resampled calendar blocks: total R and mean R per trade, with 95% intervals."""
    Ra, na = calendar_daily(Ta, start, end)
    Rb, nb = calendar_daily(Tb, start, end)
    N = len(Ra)
    k = int(np.ceil(N / block))
    starts = np.random.default_rng(seed).integers(0, N - block + 1, size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :N]
    tot = Ra[idx].sum(axis=1) - Rb[idx].sum(axis=1)
    per = Ra[idx].sum(axis=1) / np.maximum(na[idx].sum(axis=1), 1) - Rb[idx].sum(axis=1) / np.maximum(nb[idx].sum(axis=1), 1)
    q = lambda x: [float(v) for v in np.percentile(x, (2.5, 97.5))]  # noqa: E731
    (tlo, thi), (plo, phi) = q(tot), q(per)
    return {"dR_total": float(Ra.sum() - Rb.sum()), "total_lo": tlo, "total_hi": thi, "P_a_gt": float((tot > 0).mean()),
            "dR_per_trade": float(Ra.sum() / max(na.sum(), 1) - Rb.sum() / max(nb.sum(), 1)),
            "per_trade_lo": plo, "per_trade_hi": phi}


def window_totals(T: pd.DataFrame, start: str, end: str, days: int) -> pd.DataFrame:
    """Total R and number of trades (by entry day) of every `days`-day window of the calendar [start, end), step 1 day,
    windows without any trade included."""
    t0, t1 = pd.Timestamp(start, tz="UTC").value, pd.Timestamp(end, tz="UTC").value
    n = int((t1 - t0) // DAY_NS)
    day = (T.entry_ns.to_numpy(np.int64) - t0) // DAY_NS
    inside = (day >= 0) & (day < n)
    R, count = np.zeros(n), np.zeros(n)
    np.add.at(R, day[inside], T.R.to_numpy(np.float64)[inside])
    np.add.at(count, day[inside], 1.0)
    roll = lambda x: np.lib.stride_tricks.sliding_window_view(x, days).sum(axis=1)  # noqa: E731
    return pd.DataFrame({"total_R": roll(R), "trades": roll(count).astype(int)})

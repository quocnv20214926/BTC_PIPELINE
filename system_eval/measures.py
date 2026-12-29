"""Pure measures: latency summaries and a reference of a paper order computed from individual market trades (ticks).

ticks: time-sorted list of (time_ms, price). The entry reference applies the executor's own order rules to ticks instead of
1m candles; the level reference says which of TP / SL really traded first, which a candle cannot tell."""
from __future__ import annotations

import math

import numpy as np

M1 = 60_000


def summarize(values) -> dict:
    v = np.asarray(list(values), np.float64)
    if not len(v):
        return {'n': 0}
    return {'n': len(v), 'min': float(v.min()), 'median': float(np.median(v)), 'mean': float(v.mean()),
            'p95': float(np.percentile(v, 95)), 'max': float(v.max())}


def _arrays(ticks):
    """(times, prices) from a (times, prices) pair of arrays or a list of (time, price)."""
    if isinstance(ticks, tuple):
        return ticks
    a = np.asarray(ticks, np.float64).reshape(-1, 2)
    return a[:, 0].astype(np.int64), a[:, 1]


def tick_entry(ticks, D: int, start_ms: int, side: int, b: float, ref: float, p):
    """(time_ms, price, maker) of the fill, or None. A minute that OPENS at or beyond the limit fills at its first price;
    otherwise the price has to trade fill_bp through the limit; after pullback_min the order goes to market."""
    t, price = _arrays(ticks)
    i0 = np.searchsorted(t, start_ms)
    t, price = t[i0:], price[i0:]
    if not len(t):
        return None
    limit = ref * math.exp(-side * p.pullback_mult * b)
    minute = t // M1
    opening = np.r_[True, minute[1:] != minute[:-1]]
    market = minute * M1 >= D + p.pullback_min * M1
    gapped = opening & (side * (price - limit) <= 0)
    crossed = side * (limit * (1 - side * p.fill_bp) - price) >= 0
    hit = market | gapped | crossed
    if not hit.any():
        return None
    i = int(hit.argmax())
    if market[i]:
        return int(t[i]), float(price[i]), False
    return int(t[i]), float(price[i] if gapped[i] else limit), True


def tick_first_level(ticks, after_ms: int, side: int, tp: float, sl: float):
    """('TP' | 'SL', time_ms) of the first tick at or after after_ms that reaches a level, or None."""
    t, price = _arrays(ticks)
    i0 = np.searchsorted(t, after_ms)
    t, price = t[i0:], price[i0:]
    stop = side * (price - sl) <= 0
    hit = stop | (side * (price - tp) >= 0)
    if not hit.any():
        return None
    i = int(hit.argmax())
    return ('SL' if stop[i] else 'TP'), int(t[i])

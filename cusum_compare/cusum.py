"""Symmetric CUSUM filter and CUSUM bars built from 5m candles.

Filter (López de Prado, Advances in Financial Machine Learning, snippet 2.4 "getTEvents"):
    s+ = max(0, s+ + r_i),  s- = min(0, s- + r_i),  r_i = log close_i - log close_(i-1)
    s- < -h_i -> event, s- = 0;   otherwise s+ > h_i -> event, s+ = 0.
    Differs from the original: uses log returns (invariant to price level) instead of price differences; the threshold h_i is dynamic.
Dynamic threshold (uses only the past): h_i = h_mult * sqrt(12) * sigma5_(i-1), sigma5 = sqrt(EWM(r^2)) of 5m candles with
    span = sigma_span_hours * 12 candles. sqrt(12) * sigma5 ~ the 1-hour standard deviation, so h_mult ~ 1 gives about 1 bar / hour.
    A 5m candle right after a data gap: drop the accumulation (s+ = s- = 0), and do not compute a return across the gap.
CUSUM bar: the 5m candles from after the previous event through the 5m candle containing the event are merged into 1 bar (OHLCV, taker, trades).
    The bar closes EXACTLY when the 5m candle with the event closes, so all information in the bar is known at close time.
    Bar timestamp = close time - 60 minutes. This convention preserves every "timestamp + 60 minutes = decision time" computation
    in strategy_h1 / modelv2 (funding, positioning table, trade simulation), so the production code can be reused unmodified.
    gap_flag = 1 if the bar contains a 5m data gap (including right before the first candle of the bar): modelv2 drops every sample whose
    feature / label window touches this bar (like a 1h candle missing 5m candles in the H1 arm).
Calibrating h_mult: choose it so that bars / day = target_bars_per_day (default 24 = H1 density) over the calibration window
    [calib_start, calib_end). calib_end defaults to 2021-07-01 = before the validation set of the first dev fold (2022Q1), so
    the calibration never looks at any validation / dev / test data. Calibration uses only prices, not labels.
K (the label length in bars) = round(horizon_hours * 60 / mean minutes per bar over the calibration window) -> about 8h like H1.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from modelv2 import njit

NS_MIN = 60 * 10**9
NS_HOUR = 60 * NS_MIN
NS_DAY = 24 * NS_HOUR
STEP_5M = 5 * NS_MIN


@dataclass
class CusumSpec:
    sigma_span_hours: float = 168.0          # EWM of the 5m sigma: 1 week (= the touch model's vol_span of 168 1h candles)
    target_bars_per_day: float = 24.0        # CUSUM bar density = H1 candle density
    horizon_hours: float = 8.0               # K-bar label; K is chosen so that K bars ~ 8h (= the H1 label)
    calib_start: str = "2020-01-01"
    calib_end: str = "2021-07-01"
    h_mult: float | None = None              # None = calibrate automatically; a number = use it fixed


@dataclass
class CusumBars:
    bars: pd.DataFrame          # timestamp (= close - 60'), open_time, close_time, OHLCV, taker, trades, n5, first5, last5, gap_flag
    event5: np.ndarray          # bool per 5m candle: the 5m candle has a CUSUM event
    t5: np.ndarray              # open time (ns) of the 5m candle
    h: np.ndarray               # threshold h per 5m candle (log)
    spec: CusumSpec
    h_mult: float
    K: int
    calib: dict


def _ns(s) -> int:
    t = pd.Timestamp(s)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return int(t.value)


def _t5_ns(d5: pd.DataFrame) -> np.ndarray:
    s = pd.Series(pd.to_datetime(d5["timestamp"], utc=True))
    try:
        s = s.dt.as_unit("ns")
    except AttributeError:
        pass
    return s.astype("int64").to_numpy()


def breaks_5m(t5: np.ndarray) -> np.ndarray:
    """brk[i] = True if 5m candle i does not directly follow candle i-1 (gap / unusual step). brk[0] = True."""
    brk = np.ones(len(t5), dtype=np.bool_)
    brk[1:] = np.diff(t5) != STEP_5M
    return brk


def sigma_5m(logc: np.ndarray, brk: np.ndarray, span_bars: int) -> np.ndarray:
    """sigma5_i = sqrt(EWM(r^2)) computed through the END of candle i (r across a gap = NaN, ignored). NaN until span_bars returns are available."""
    r = np.empty(len(logc))
    r[0] = np.nan
    r[1:] = np.diff(logc)
    r[brk] = np.nan
    v = pd.Series(r * r).ewm(span=span_bars, adjust=False, ignore_na=True, min_periods=span_bars).mean()
    return np.sqrt(v.to_numpy())


def thresholds(logc: np.ndarray, brk: np.ndarray, spec: CusumSpec, h_mult: float) -> np.ndarray:
    """h_i = h_mult * sqrt(12) * sigma5_(i-1): uses only information before candle i."""
    sig = sigma_5m(logc, brk, int(round(spec.sigma_span_hours * 12)))
    h = np.full(len(logc), np.nan)
    h[1:] = h_mult * math.sqrt(12.0) * sig[:-1]
    return h


@njit(cache=True)
def _cusum(logc, h, brk):
    n = len(logc)
    ev = np.zeros(n, dtype=np.bool_)
    sp, sn = 0.0, 0.0
    for i in range(1, n):
        if brk[i] or not math.isfinite(h[i]):
            sp, sn = 0.0, 0.0
            continue
        d = logc[i] - logc[i - 1]
        sp = max(0.0, sp + d)
        sn = min(0.0, sn + d)
        if sn < -h[i]:
            sn = 0.0
            ev[i] = True
        elif sp > h[i]:
            sp = 0.0
            ev[i] = True
    return ev


def cusum_events(logc: np.ndarray, h: np.ndarray, brk: np.ndarray) -> np.ndarray:
    return _cusum(np.ascontiguousarray(logc, np.float64), np.ascontiguousarray(h, np.float64),
                  np.ascontiguousarray(brk, np.bool_))


def _bars_per_day(ev: np.ndarray, t5: np.ndarray, h: np.ndarray, a: int, b: int) -> float:
    """Events / day with a valid threshold in [a, b)."""
    m = (t5 >= a) & (t5 < b)
    days = np.isfinite(h[m]).sum() / 288.0
    return float(ev[m].sum() / days) if days > 0 else float("nan")


def calibrate(logc: np.ndarray, brk: np.ndarray, t5: np.ndarray, spec: CusumSpec, tol: float = 1e-4) -> tuple:
    """h_mult such that bars / day over the calibration window = target (bisection on log h_mult; monotonically decreasing)."""
    a, b = _ns(spec.calib_start), _ns(spec.calib_end)
    m = (t5 >= a) & (t5 < b)
    if m.sum() < 288 * 30:
        raise ValueError("CUSUM calibration window too short (< 30 days of 5m candles)")
    base = thresholds(logc, brk, spec, 1.0)
    i0, i1 = int(np.argmax(m)), int(len(m) - np.argmax(m[::-1]))
    lc, br, hh, tt = logc[i0:i1], brk[i0:i1], base[i0:i1], t5[i0:i1]
    rate = lambda k: _bars_per_day(cusum_events(lc, k * hh, br), tt, hh, a, b)       # noqa: E731
    lo, hi = math.log(0.05), math.log(20.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if rate(math.exp(mid)) > spec.target_bars_per_day:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    k = math.exp(0.5 * (lo + hi))
    return k, rate(k)


def aggregate(d5: pd.DataFrame, t5: np.ndarray, ev: np.ndarray, brk: np.ndarray) -> pd.DataFrame:
    """Merge the 5m candles between events into CUSUM bars. The first bar (before the first event) and the final stretch without an event are dropped."""
    ends = np.flatnonzero(ev)
    if len(ends) < 2:
        raise ValueError("too few CUSUM events")
    starts = ends[:-1] + 1
    ends = ends[1:]
    stop = ends[-1] + 1

    def red(col, how):
        x = d5[col].to_numpy(np.float64)[:stop]
        return getattr(np, how).reduceat(x, starts)

    gcum = np.r_[0, np.cumsum(brk.astype(np.int64))]
    out = pd.DataFrame({
        "open": d5["open"].to_numpy(np.float64)[starts],
        "high": red("high", "maximum"),
        "low": red("low", "minimum"),
        "close": d5["close"].to_numpy(np.float64)[ends],
        "volume": red("volume", "add"),
    })
    for c in ("taker_buy_volume", "trades"):
        if c in d5.columns:
            out[c] = red(c, "add")
    close_ns = t5[ends] + STEP_5M
    out.insert(0, "timestamp", pd.to_datetime(close_ns - NS_HOUR, unit="ns", utc=True))
    out["open_time"] = pd.to_datetime(t5[starts], unit="ns", utc=True)
    out["close_time"] = pd.to_datetime(close_ns, unit="ns", utc=True)
    out["n5"] = ends - starts + 1
    out["first5"], out["last5"] = starts, ends
    out["gap_flag"] = ((gcum[ends + 1] - gcum[starts]) > 0).astype(np.int64)   # gap inside the bar or right before its first candle
    return out


def build(d5: pd.DataFrame, spec: CusumSpec | None = None, log=print) -> CusumBars:
    """d5: normalized 5m candles (modelv2.prepare_candles). Returns the CUSUM bars + calibration info."""
    spec = CusumSpec() if spec is None else spec
    t5 = _t5_ns(d5)
    logc = np.log(d5["close"].to_numpy(np.float64))
    brk = breaks_5m(t5)
    if spec.h_mult is None:
        k, r = calibrate(logc, brk, t5, spec)
    else:
        k = float(spec.h_mult)
        hh = thresholds(logc, brk, spec, k)
        r = _bars_per_day(cusum_events(logc, hh, brk), t5, hh, _ns(spec.calib_start), _ns(spec.calib_end))
    h = thresholds(logc, brk, spec, k)
    ev = cusum_events(logc, h, brk)
    bars = aggregate(d5, t5, ev, brk)
    a, b = _ns(spec.calib_start), _ns(spec.calib_end)
    cb = bars[(bars.close_time.astype("int64") >= a) & (bars.close_time.astype("int64") < b) & (bars.gap_flag == 0)]
    mean_min = float((cb.close_time - cb.open_time).dt.total_seconds().mean() / 60)
    K = max(1, int(round(spec.horizon_hours * 60 / mean_min)))
    calib = {"h_mult": k, "bars_per_day_calib": r, "mean_bar_minutes_calib": mean_min, "K": K,
             "K_hours_at_mean": K * mean_min / 60, "n_bars": int(len(bars)), "gap_bars": int(bars.gap_flag.sum()),
             "spec": asdict(spec)}
    log(f"CUSUM: h_mult {k:.4f} | {r:.2f} bars/day over [{spec.calib_start}, {spec.calib_end}) | "
        f"mean bar {mean_min:.1f} min | K = {K} bars (~{K * mean_min / 60:.1f}h) | {len(bars):,} bars")
    return CusumBars(bars=bars, event5=ev, t5=t5, h=h, spec=spec, h_mult=k, K=K, calib=calib)


def event_hours(cb: CusumBars) -> np.ndarray:
    """Open time (ns) of the hours with at least 1 CUSUM event (a 5m candle with an event falls within that hour)."""
    t = cb.t5[cb.event5]
    return np.unique(t - t % NS_HOUR)


def bar_report(cb: CusumBars) -> pd.DataFrame:
    """By year: bars / day, bar duration (minutes) mean / median / p5 / p95, duration of K bars (hours)."""
    B = cb.bars[cb.bars.gap_flag == 0].copy()
    dur = (B.close_time - B.open_time).dt.total_seconds() / 60
    ct = B.close_time.astype("int64").to_numpy()
    span_k = np.full(len(cb.bars), np.nan)
    c_all = cb.bars.close_time.astype("int64").to_numpy()
    span_k[:-cb.K] = (c_all[cb.K:] - c_all[:-cb.K]) / NS_HOUR
    B["span_k"] = span_k[B.index.to_numpy()]
    B["dur"] = dur.to_numpy()
    yr = pd.to_datetime(ct, unit="ns", utc=True).year
    g = B.groupby(yr)
    days = g.close_time.apply(lambda s: (s.max() - s.min()).total_seconds() / 86400)
    return pd.DataFrame({
        "bar": g.size(), "bars/day": g.size() / days,
        "min/bar mean": g.dur.mean(), "min/bar median": g.dur.median(),
        "min/bar p5": g.dur.quantile(0.05), "min/bar p95": g.dur.quantile(0.95),
        f"hours/{cb.K} bars mean": g.span_k.mean(), f"hours/{cb.K} bars median": g.span_k.median(),
        f"hours/{cb.K} bars p5": g.span_k.quantile(0.05), f"hours/{cb.K} bars p95": g.span_k.quantile(0.95),
    }).round(2).rename_axis("year")

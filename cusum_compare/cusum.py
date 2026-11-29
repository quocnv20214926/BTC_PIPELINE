"""Bộ lọc CUSUM đối xứng và CUSUM bar dựng từ nến 5m.

Bộ lọc (López de Prado, Advances in Financial Machine Learning, snippet 2.4 "getTEvents"):
    s+ = max(0, s+ + r_i),  s- = min(0, s- + r_i),  r_i = log close_i - log close_(i-1)
    s- < -h_i -> sự kiện, s- = 0;   ngược lại s+ > h_i -> sự kiện, s+ = 0.
    Khác bản gốc: dùng log return (bất biến theo mức giá) thay cho chênh lệch giá; ngưỡng h_i động.
Ngưỡng động (chỉ dùng quá khứ): h_i = h_mult * sqrt(12) * sigma5_(i-1), sigma5 = sqrt(EWM(r^2)) của nến 5m với
    span = sigma_span_hours * 12 nến. sqrt(12) * sigma5 ~ độ lệch chuẩn 1 giờ, nên h_mult ~ 1 cho khoảng 1 bar / giờ.
    Nến 5m nằm sau một chỗ hở dữ liệu: bỏ tích luỹ (s+ = s- = 0), không tính return qua chỗ hở.
CUSUM bar: các nến 5m từ sau sự kiện trước tới hết nến 5m có sự kiện gộp thành 1 bar (OHLCV, taker, trades).
    Bar đóng ĐÚNG lúc nến 5m có sự kiện đóng, nên mọi thông tin của bar đã biết tại thời điểm đóng.
    timestamp của bar = lúc đóng - 60 phút. Quy ước này giữ nguyên mọi phép tính "timestamp + 60 phút = lúc quyết định"
    của strategy_h1 / modelv2 (funding, bảng vị thế, mô phỏng lệnh), nên dùng lại được code production không sửa.
    gap_flag = 1 nếu bar chứa chỗ hở dữ liệu 5m (kể cả ngay trước nến đầu của bar): modelv2 bỏ mọi mẫu có cửa sổ
    feature / nhãn chạm bar này (giống nến 1h thiếu nến 5m ở nhánh H1).
Hiệu chỉnh h_mult: chọn sao cho số bar / ngày = target_bars_per_day (mặc định 24 = mật độ H1) trên cửa sổ hiệu chỉnh
    [calib_start, calib_end). calib_end mặc định 2021-07-01 = trước tập validation của fold dev đầu tiên (2022Q1), nên
    hiệu chỉnh không nhìn bất kỳ dữ liệu validation / dev / test nào. Hiệu chỉnh chỉ dùng giá, không dùng nhãn.
K (số bar của nhãn) = round(horizon_hours * 60 / số phút TB của 1 bar trên cửa sổ hiệu chỉnh) -> khoảng 8h như H1.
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
    sigma_span_hours: float = 168.0          # EWM của sigma 5m: 1 tuần (= vol_span 168 nến 1h của touch)
    target_bars_per_day: float = 24.0        # mật độ CUSUM bar = mật độ nến H1
    horizon_hours: float = 8.0               # nhãn K bar, K chọn để K bar ~ 8h (= nhãn H1)
    calib_start: str = "2020-01-01"
    calib_end: str = "2021-07-01"
    h_mult: float | None = None              # None = hiệu chỉnh tự động; số = dùng cố định


@dataclass
class CusumBars:
    bars: pd.DataFrame          # timestamp (= đóng - 60'), open_time, close_time, OHLCV, taker, trades, n5, first5, last5, gap_flag
    event5: np.ndarray          # bool theo nến 5m: nến 5m có sự kiện CUSUM
    t5: np.ndarray              # open time (ns) của nến 5m
    h: np.ndarray               # ngưỡng h theo nến 5m (log)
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
    """brk[i] = True nếu nến 5m i không nối tiếp liền nến i-1 (chỗ hở / bước lạ). brk[0] = True."""
    brk = np.ones(len(t5), dtype=np.bool_)
    brk[1:] = np.diff(t5) != STEP_5M
    return brk


def sigma_5m(logc: np.ndarray, brk: np.ndarray, span_bars: int) -> np.ndarray:
    """sigma5_i = sqrt(EWM(r^2)) tính tới HẾT nến i (r qua chỗ hở = NaN, bỏ qua). NaN khi chưa đủ span_bars return."""
    r = np.empty(len(logc))
    r[0] = np.nan
    r[1:] = np.diff(logc)
    r[brk] = np.nan
    v = pd.Series(r * r).ewm(span=span_bars, adjust=False, ignore_na=True, min_periods=span_bars).mean()
    return np.sqrt(v.to_numpy())


def thresholds(logc: np.ndarray, brk: np.ndarray, spec: CusumSpec, h_mult: float) -> np.ndarray:
    """h_i = h_mult * sqrt(12) * sigma5_(i-1): chỉ dùng thông tin trước nến i."""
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
    """Số sự kiện / ngày có ngưỡng hợp lệ trong [a, b)."""
    m = (t5 >= a) & (t5 < b)
    days = np.isfinite(h[m]).sum() / 288.0
    return float(ev[m].sum() / days) if days > 0 else float("nan")


def calibrate(logc: np.ndarray, brk: np.ndarray, t5: np.ndarray, spec: CusumSpec, tol: float = 1e-4) -> tuple:
    """h_mult sao cho số bar / ngày trên cửa sổ hiệu chỉnh = target (chia đôi trên log h_mult; đơn điệu giảm)."""
    a, b = _ns(spec.calib_start), _ns(spec.calib_end)
    m = (t5 >= a) & (t5 < b)
    if m.sum() < 288 * 30:
        raise ValueError("cửa sổ hiệu chỉnh CUSUM quá ngắn (< 30 ngày nến 5m)")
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
    """Gộp nến 5m giữa các sự kiện thành CUSUM bar. Bar đầu (trước sự kiện đầu) và đoạn cuối chưa có sự kiện bị bỏ."""
    ends = np.flatnonzero(ev)
    if len(ends) < 2:
        raise ValueError("quá ít sự kiện CUSUM")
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
    out["gap_flag"] = ((gcum[ends + 1] - gcum[starts]) > 0).astype(np.int64)   # chỗ hở trong bar hoặc ngay trước nến đầu
    return out


def build(d5: pd.DataFrame, spec: CusumSpec | None = None, log=print) -> CusumBars:
    """d5: nến 5m đã chuẩn hoá (modelv2.prepare_candles). Trả về CUSUM bar + thông tin hiệu chỉnh."""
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
    log(f"CUSUM: h_mult {k:.4f} | {r:.2f} bar/ngày trên [{spec.calib_start}, {spec.calib_end}) | "
        f"bar TB {mean_min:.1f} phút | K = {K} bar (~{K * mean_min / 60:.1f}h) | {len(bars):,} bar")
    return CusumBars(bars=bars, event5=ev, t5=t5, h=h, spec=spec, h_mult=k, K=K, calib=calib)


def event_hours(cb: CusumBars) -> np.ndarray:
    """Open time (ns) của các giờ có ít nhất 1 sự kiện CUSUM (nến 5m có sự kiện nằm trong giờ đó)."""
    t = cb.t5[cb.event5]
    return np.unique(t - t % NS_HOUR)


def bar_report(cb: CusumBars) -> pd.DataFrame:
    """Theo năm: số bar / ngày, thời lượng bar (phút) TB / trung vị / p5 / p95, thời lượng K bar (giờ)."""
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
        "bar": g.size(), "bar/ngày": g.size() / days,
        "phút/bar TB": g.dur.mean(), "phút/bar trung vị": g.dur.median(),
        "phút/bar p5": g.dur.quantile(0.05), "phút/bar p95": g.dur.quantile(0.95),
        f"giờ/{cb.K} bar TB": g.span_k.mean(), f"giờ/{cb.K} bar trung vị": g.span_k.median(),
        f"giờ/{cb.K} bar p5": g.span_k.quantile(0.05), f"giờ/{cb.K} bar p95": g.span_k.quantile(0.95),
    }).round(2).rename_axis("năm")

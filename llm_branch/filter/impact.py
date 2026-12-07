"""Bước B của bộ lọc tin: đo tác động thật của từng nhóm tin lên giá BTC, so với mốc cùng giờ trong tuần.

Với mỗi tin tại t (avail_utc), trên nến 5m (P(t) = giá đóng của nến 5m cuối cùng đã đóng tại t):
  post = |log P(t+H) - log P(t)| / sigma_H(t),  pre = |log P(t) - log P(t-H)| / sigma_H(t),  H = 4h
  sigma_H(t) = độ lệch chuẩn lợi suất 5m của 7 ngày trước t * sqrt(H / 5 phút).
Mốc: cùng thứ / giờ / phút ở +-1..+-4 tuần, bỏ điểm có tin cùng nhóm trong +-4h; cần >= 2 điểm hợp lệ.
impact = tổng post / tổng post mốc (TB mốc của từng tin); CI bootstrap theo ngày (4h) / tuần (24h).
H = 4h là luật đặt trước (thiết kế mục 4); H = 24h là thử nghiệm bổ sung cho mục tiêu xu hướng 7 ngày.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from categorize import ALWAYS_KEEP

STEP = pd.Timedelta(minutes=5)
SIGMA_DAYS, SIGMA_MIN_FRAC = 7, 0.9
MIN_BASE, MIN_N, WEEKS, EXCL_H = 2, 30, 4, 4
FED_SPEECH = {"fed_speech_chair", "fed_speech_other"}
FOMC, OVERLAP_H = {"fomc_decision", "fomc_minutes"}, 1


def load_prices(csv_5m: Path, start, end) -> pd.Series:
    """log close theo lưới 5 phút đầy đủ (index = open time UTC); nến thiếu = NaN."""
    df = pd.read_csv(csv_5m)
    tcol = "timestamp" if "timestamp" in df else ("open_time_utc" if "open_time_utc" in df else None)
    t = (pd.to_datetime(df[tcol], utc=True) if tcol else pd.to_datetime(df["open_time_ms"], unit="ms", utc=True))
    s = pd.Series(np.log(df["close"].to_numpy(float)), index=t).sort_index()
    s = s[~s.index.duplicated()]
    s = s[(s.index >= pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=40))
          & (s.index < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=40))]
    return s.reindex(pd.date_range(s.index[0], s.index[-1], freq=STEP))


class _Grid:
    """Mảng giá trên lưới đều + các tổng tích luỹ để tính sigma và kiểm tra nến thiếu nhanh."""

    def __init__(self, logc: pd.Series):
        g = logc.reindex(pd.date_range(logc.index[0], logc.index[-1], freq=STEP))
        self.t0 = g.index[0]
        self.v = g.to_numpy(float)
        r = np.diff(self.v, prepend=np.nan)
        ok = np.isfinite(r)
        z = np.where(ok, r, 0.0)
        self.c_n = np.r_[0, np.cumsum(ok)]
        self.c_s = np.r_[0, np.cumsum(z)]
        self.c_q = np.r_[0, np.cumsum(z * z)]
        self.c_nan = np.r_[0, np.cumsum(~np.isfinite(self.v))]
        self.W = SIGMA_DAYS * 288

    def pos(self, t: pd.Timestamp) -> int:
        """Chỉ số nến 5m cuối cùng đã đóng tại t."""
        return int((t.floor(STEP) - self.t0) // STEP) - 1

    def sigma5(self, i: int) -> float:
        a = i - self.W + 1
        if a < 1 or i >= len(self.v):
            return np.nan
        n = self.c_n[i + 1] - self.c_n[a]
        if n < SIGMA_MIN_FRAC * self.W:
            return np.nan
        s, q = self.c_s[i + 1] - self.c_s[a], self.c_q[i + 1] - self.c_q[a]
        var = (q - s * s / n) / max(n - 1, 1)
        return float(np.sqrt(var)) if var > 0 else np.nan

    def clean_span(self, a: int, b: int) -> bool:
        return 0 <= a and b < len(self.v) and self.c_nan[b + 1] - self.c_nan[a] == 0

    def stats(self, t: pd.Timestamp, h: int) -> tuple[float, float]:
        i, k = self.pos(t), h * 12
        sig = self.sigma5(i)
        if not np.isfinite(sig) or not self.clean_span(i - k, i + k):
            return np.nan, np.nan
        sh = sig * np.sqrt(k)
        return abs(self.v[i] - self.v[i - k]) / sh, abs(self.v[i + k] - self.v[i]) / sh


def event_stats(logc: pd.Series, times: pd.DatetimeIndex, horizon_h: int = 4, grid: _Grid | None = None) -> pd.DataFrame:
    g = grid or _Grid(logc)
    rows = [g.stats(t, horizon_h) for t in times]
    return pd.DataFrame(rows, columns=["pre", "post"], index=times)


def baseline_times(t: pd.Timestamp, weeks: int = WEEKS) -> list[pd.Timestamp]:
    return [t + pd.Timedelta(days=7 * k) for k in range(-weeks, weeks + 1) if k != 0]


def _ratio_boot(num: np.ndarray, den: np.ndarray, day: np.ndarray, n_boot: int, seed: int):
    days, inv = np.unique(day, return_inverse=True)
    dn, dd = np.bincount(inv, num), np.bincount(inv, den)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(days), size=(n_boot, len(days)))
    w = np.apply_along_axis(np.bincount, 1, pick, minlength=len(days))
    r = (w @ dn) / np.maximum(w @ dd, 1e-12)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975)), float((r <= 1).mean())


def _holm(p: pd.Series) -> pd.Series:
    q = p.dropna().sort_values()
    m, out, run = len(q), {}, 0.0
    for k, (i, v) in enumerate(q.items()):
        run = max(run, min(1.0, (m - k) * v))
        out[i] = run
    return pd.Series(out).reindex(p.index)


def group_impact(items: pd.DataFrame, logc: pd.Series, start: str, end: str, n_boot: int = 2000,
                 seed: int = 0, horizon_h: int = 4, excl_h: int = EXCL_H) -> pd.DataFrame:
    """Tác động theo nhóm ở khung horizon_h giờ. Chỉ dùng giá < end + horizon_h (không đọc giá sau giai đoạn
    hiệu chỉnh). Phát biểu Fed không có giờ thật: bỏ qua ở khung 4h, đo từ avail_utc ở khung >= 24h.
    fed_other ra trong +-1h quanh tin FOMC không được đo (tác động thuộc về FOMC). Bootstrap theo ngày (4h)
    hoặc theo tuần (>= 24h, vì cửa sổ 24h của các ngày liền nhau chồng lên nhau)."""
    a, b = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    logc = logc[logc.index < b + pd.Timedelta(hours=horizon_h)]
    g = _Grid(logc)
    I = items[(items.avail_utc >= a) & (items.avail_utc < b)]
    fomc = np.sort(pd.DatetimeIndex(items.loc[items.category.isin(FOMC), "avail_utc"]).as_unit("ns").asi8)
    ov = pd.Timedelta(hours=OVERLAP_H).value
    excl = pd.Timedelta(hours=excl_h).value
    unit = "D" if horizon_h < 24 else "W"
    rows = []
    for cat, G in I.groupby("category", sort=True):
        times = pd.DatetimeIndex(G.avail_utc).sort_values()
        if cat == "fed_other" and len(fomc):
            v = times.as_unit("ns").asi8
            j = np.searchsorted(fomc, v)
            lo, hi = fomc[np.maximum(j - 1, 0)], fomc[np.minimum(j, len(fomc) - 1)]
            near = np.minimum(np.abs(lo - v), np.abs(hi - v))
            times = times[near > ov]
        all_t = np.sort(pd.DatetimeIndex(items.loc[items.category == cat, "avail_utc"]).as_unit("ns").asi8)
        post, pre, bpost, bpre, day = [], [], [], [], []
        skip = cat in FED_SPEECH and horizon_h < 24
        for t in ([] if skip else times):
            e_pre, e_post = g.stats(t, horizon_h)
            bp, bq = [], []
            for u in baseline_times(t):
                j = np.searchsorted(all_t, u.value - excl)
                if j < len(all_t) and all_t[j] <= u.value + excl:
                    continue                           # có tin cùng nhóm quanh điểm mốc
                q_pre, q_post = g.stats(u, horizon_h)
                if np.isfinite(q_post):
                    bp.append(q_post)
                    bq.append(q_pre)
            if not np.isfinite(e_post) or len(bp) < MIN_BASE:
                continue
            post.append(e_post); pre.append(e_pre); bpost.append(np.mean(bp)); bpre.append(np.mean(bq))
            day.append(t.floor("D").value if unit == "D" else t.tz_localize(None).to_period("W").start_time.value)
        n, used = len(times), len(post)
        r = {"category": cat, "horizon_h": horizon_h, "n": n, "dropped": 0 if skip else n - used,
             "impact": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "pre_ratio": np.nan, "reactive": False,
             "p_one_sided": np.nan}
        if used:
            post, pre, bpost, bpre = map(np.asarray, (post, pre, bpost, bpre))
            r["pre_ratio"] = pre.sum() / bpre.sum()
            r["impact"] = post.sum() / bpost.sum()
            r["ci_lo"], r["ci_hi"], r["p_one_sided"] = _ratio_boot(post, bpost, np.asarray(day), n_boot, seed)
            r["reactive"] = bool(r["pre_ratio"] > r["impact"])
        rows.append(r)
    T = pd.DataFrame(rows)
    if T.empty:
        return T
    T["p_holm"] = _holm(T.p_one_sided.where(T.n - T.dropped >= MIN_N))
    keep, weight = [], []
    for r in T.itertuples():
        official = not r.category.startswith("cd_")
        if r.category in ALWAYS_KEEP:
            keep.append(True)
            weight.append(max(r.impact, 1.0) if np.isfinite(r.impact) else 1.0)
        elif (not official and r.n - r.dropped < MIN_N) or not np.isfinite(r.ci_lo) or r.ci_lo <= 1:
            keep.append(False)
            weight.append(0.0)
        else:
            keep.append(True)
            weight.append(r.impact * (0.5 if r.reactive else 1.0))
    T["keep"], T["weight"] = keep, weight
    return T


def save_weights(tbl: pd.DataFrame, path: Path) -> None:
    d = {r.category: {"weight": float(r.weight), "keep": bool(r.keep), "reactive": bool(r.reactive)}
         for r in tbl.itertuples()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")


def load_weights(path: Path) -> dict[str, dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))

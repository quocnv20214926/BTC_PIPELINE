"""Shared set-up and helpers of the experiments: paths, locked configuration, cached walk-forward predictions, trade execution
and the statistics that every comparison reports. Nothing here trains a model or writes to the fold cache."""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "model_training"), str(ROOT / "experiments" / "cusum")]

import backtest_recent as br  # noqa: E402
import strategy_h1 as st  # noqa: E402

V2 = ROOT / "artifacts" / "1h_strategy_v2"
H_NS, M5_NS = 3_600_000_000_000, 300_000_000_000
DEV_YEARS = (2022, 2023, 2024)
VOL_DAYS = 90


# --------------------------------------------------------------------------- set-up
class Report:
    """Prints like print() and keeps the lines for the report file."""

    def __init__(self, out: Path):
        self.out, self.lines = out, []

    def __call__(self, *x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        self.lines.append(s)

    def save(self, name: str = "report.txt"):
        (self.out / name).write_text("\n".join(self.lines), encoding="utf-8")


def start(out: Path, width: int = 250, max_columns: int = 40) -> Report:
    os.chdir(ROOT)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", width, "display.max_columns", max_columns)
    return Report(out)


def locked_config() -> st.StrategyConfig:
    cfg = st.load_locked(str(V2 / "config_locked.json"))
    return replace(cfg, locked_from="artifacts/1h_strategy_v2/config_locked.json")


def validation_end() -> pd.Timestamp:
    """End of the validation period (the first hour after walkforward_signals.csv). Result files call this period 'test'."""
    t = pd.read_csv(V2 / "walkforward_signals.csv", usecols=["timestamp"]).timestamp.iloc[-1]
    return pd.to_datetime(t, utc=True) + pd.Timedelta(hours=1)


# --------------------------------------------------------------------------- predictions and signals
def load_P(D, cfg, phase: str, log=print) -> pd.DataFrame:
    """Walk-forward predictions from the fold cache (touch: XGBoost; direction: the blend of cfg), per seed and seed mean."""
    ds, lab = D.ds, D.ds.labels
    folds = Path(cfg.output_dir) / "folds"
    blend = cfg.direction_blend or {"xgb": 1.0}
    frames = []
    for q in st.quarters(cfg, phase, D):
        sp = st.fold_split(D, q, cfg)
        win = sp["window"]
        parts = {k: [np.load(folds / f"{'' if k == 'xgb' else k + '_'}{phase}_{q}_s{s}.npz") for s in cfg.seeds]
                 for k in blend}
        n = len(parts["xgb"][0]["p_touch"])
        if n > len(win):
            raise SystemExit(f"{phase} {q}: cache is longer than the window ({n} > {len(win)}) - did the historical data change?")
        if n < len(win):
            log(f"  {phase} {q}: cache has the first {n}/{len(win)} hours of the window (data newer than at training time) -> using only {n} hours")
        w = win[:n]
        t = ds.timestamp_ns[w]
        F = pd.DataFrame({"fold": str(q), "sample": w, "t_ns": t, "close": ds.close[w], "b": ds.barrier_pct[w],
                          "y_touch": lab["y_touch"][w], "first": lab["first"][w],
                          "is_test": (t >= sp["test_start_ns"]) & (t < sp["test_end_ns"])})
        for i, s in enumerate(cfg.seeds):
            F[f"p_touch_s{s}"] = parts["xgb"][i]["p_touch"]
            F[f"p_up_s{s}"] = (0.5 + sum(wk * (parts[k][i]["p_up"].astype(np.float64) - 0.5) for k, wk in blend.items())
                               ).astype(np.float32)
        F["p_touch"] = np.mean([F[f"p_touch_s{s}"] for s in cfg.seeds], axis=0)
        F["p_up"] = np.mean([F[f"p_up_s{s}"].astype(np.float64) for s in cfg.seeds], axis=0).astype(np.float32)
        frames.append(F)
    return pd.concat(frames, ignore_index=True)


def signal_rows(P: pd.DataFrame, cfg, suffix: str = "") -> pd.DataFrame:
    sig = st.make_signals(P, cfg, suffix=suffix)
    R = sig["rows"]
    return R[sig[(float(cfg.touch_top), float(cfg.dir_top))]].copy()


def rows_until(P_dev: pd.DataFrame, P_val: pd.DataFrame, cfg, end: pd.Timestamp, suffix: str = "") -> pd.DataFrame:
    """Signals of the development and validation periods in one table."""
    dev_end = st._ns(cfg.dev_end)
    a, b = signal_rows(P_dev, cfg, suffix), signal_rows(P_val, cfg, suffix)
    b = b[(b.t_ns >= dev_end) & (b.t_ns < end.value)]
    return pd.concat([a[a.t_ns < dev_end], b], ignore_index=True).sort_values("t_ns").reset_index(drop=True)


def new_period(D, cfg, start: pd.Timestamp) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Signals of the live bundle after the validation period, thresholds as in live. Returns (signals, sample ids of the new
    hours, their p_up)."""
    b = st.load_bundle(str(V2 / "models_final.zip"))
    pos = pd.read_csv(cfg.positioning_csv, usecols=["open_time_ms", "m_ok"])
    pos_end = int(pos.open_time_ms[pos.m_ok == 1].max()) * 1_000_000
    t = D.ds.timestamp_ns.astype(np.int64)
    new = np.flatnonzero((t >= start.value) & (t + H_NS <= pos_end + M5_NS))
    pt, pu = st.predict_bundle(b, D.ds.x, D.xd, D.ds.timestamp_ns, new)
    P = pd.DataFrame({"t_ns": t[new], "p_touch": pt, "p_up": pu})
    H = b["history"][["t_ns", "p_touch", "p_up"]]
    S = br.signals_from(pd.concat([H[H.t_ns < start.value], P]), P.t_ns.to_numpy(np.int64), cfg)
    S = S[S.signal].copy()
    S["sample"] = new[np.searchsorted(t[new], S.t_ns.to_numpy())]
    S["b"] = D.ds.barrier_pct[S["sample"].to_numpy()]
    return S, new, pu


# --------------------------------------------------------------------------- execution
def feature_table(D) -> pd.DataFrame:
    """sigma_ratio, percentile threshold of the previous 90 days (past only), trend_5d_z for every sample (index = sample)."""
    names = list(D.ds.names)
    t = pd.to_datetime(D.ds.timestamp_ns, utc=True)
    sr = pd.Series(D.ds.x[:, names.index("sigma_ratio")].astype(np.float64), index=t)
    F = pd.DataFrame({"sigma_ratio": sr.to_numpy(), "trend_5d_z": D.ds.x[:, names.index("trend_5d_z")].astype(np.float64)})
    past = sr.shift(1).rolling(f"{VOL_DAYS}D", min_periods=30 * 24)
    for top in (0.2, 0.33, 0.5):
        F[f"sr_q{top}"] = past.quantile(1 - top).to_numpy()
    return F


def exec_plan(rows: pd.DataFrame, feat: pd.DataFrame, var: dict, cfg) -> list[tuple]:
    """Each trade -> (entry_mode, max_hold_hours, tp_mult)."""
    f = feat.iloc[rows["sample"].to_numpy()]
    side = rows.side.to_numpy()
    em = np.full(len(rows), cfg.entry_mode, dtype=object)
    hold = np.full(len(rows), cfg.max_hold_hours)
    tp = np.full(len(rows), cfg.tp_mult, dtype=float)
    if "A" in var:
        scope, top = var["A"]
        side_ok = (side < 0) if scope == "short" else np.ones(len(rows), bool)
        vol_ok = np.ones(len(rows), bool) if top >= 1.0 else (f.sigma_ratio.to_numpy() >= f[f"sr_q{top}"].to_numpy())
        em[side_ok & vol_ok] = "next_open"
    if "B" in var:
        thr, h, t = var["B"]
        m = side * f.trend_5d_z.to_numpy() >= thr
        hold[m], tp[m] = h, t
    return list(zip(em, hold, tp))


def run(D, rows: pd.DataFrame, feat: pd.DataFrame, var: dict, cfg, end_ns=None) -> pd.DataFrame:
    if rows.empty:
        return rows
    plan = exec_plan(rows, feat, var, cfg)
    parts = []
    for key in sorted(set(plan), key=str):
        m = np.array([p == key for p in plan])
        em, h, tp = key
        parts.append(st.simulate(D, rows[m], replace(cfg, entry_mode=em, max_hold_hours=int(h), tp_mult=float(tp)), end_ns))
    S = pd.concat(parts).sort_values("t_ns", kind="stable").reset_index(drop=True)
    keep = st.select_trades(S, cfg.max_positions, cfg.min_gap_bars)
    return st.trades_table(S[keep].reset_index(drop=True))


# --------------------------------------------------------------------------- statistics
def year_R(T: pd.DataFrame, years) -> dict:
    y = pd.to_datetime(T.t_ns, utc=True).dt.year if len(T) else pd.Series(dtype=int)
    out = {}
    for yy in years:
        m = (y == yy).to_numpy()
        out[f"n_{yy}"] = int(m.sum())
        out[f"R_{yy}"] = float(T.R.to_numpy()[m].mean()) if m.any() else np.nan
    return out


def score(row: dict, years, w: float, min_n: int) -> tuple[float, bool]:
    R = np.array([row[f"R_{y}"] for y in years], float)
    n = np.array([row[f"n_{y}"] for y in years])
    return float((1 - w) * np.nanmean(R) + w * np.nanmin(R)), bool((n >= min_n).all() and np.isfinite(R).all())


def max_dd(R) -> float:
    """Largest drawdown of the cumulative sum of R."""
    cum = np.r_[0, np.cumsum(R)]
    return float((np.maximum.accumulate(cum) - cum).max())


def seed_stats(R_by_seed) -> dict:
    v = [float(x) for x in R_by_seed]
    return {"seed_mean": float(np.mean(v)), "seed_min": float(np.min(v)), "seed_std": float(np.std(v, ddof=1))}


def mark_good(G: pd.DataFrame, base: str) -> pd.Series:
    """Selection rule on dev: enough trades every year, seed mean above the base, worst seed not below it. Row 0 is the base."""
    b = G.iloc[0]
    return G.valid & (G.seed_mean > b.seed_mean) & (G.seed_min >= b.seed_min) & (G.variant != base)

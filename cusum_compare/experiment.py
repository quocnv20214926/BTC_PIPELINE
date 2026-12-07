"""Compare the sampling / labeling approach: H1 candles (production) vs CUSUM, with the same model and the same procedure.

Three arms, run through the SAME functions of model_training/strategy_h1.py (walk-forward, training, calibration, rolling thresholds,
parameter selection grid, config locking, trade simulation). The code here only swaps the input data and adds a few hook points (see arm_patches):
  A_time_h1        Production: 1 sample per hour, 3-class label for touching ±b within 8 H1 candles, hold trades <= 9h. The reference.
  B_cusum_event_h1 H1 candles and features as in A, but only the hours with a CUSUM event (same filter as C) are kept for training, computing
                   thresholds and trading. The label at each sample is unchanged (8h). -> isolates the effect of FILTERING SAMPLES with CUSUM.
  C_cusum_bar      CUSUM bars (~24 bars/day like H1). Features (same code) computed on CUSUM bars, 3-class label for touching ±b within the next K
                   bars (K ~ 8h), hold trades until bar K+1 closes (like 8 -> 9 candles in A).
A -> B changes the sampling; B -> C changes the bar unit (features + label + holding counted in bars). Comparing C with A is the main question,
B shows where the difference comes from.

Kept IDENTICAL across arms: data and periods, walk-forward quarters, the train / early-stopping / calibration split, model and
hyperparameters (touch XGBoost, Direction ensemble of XGBoost + LSTM), seeds, time weighting, rolling threshold windows in DAYS
(touch 14, Direction 90), parameter grid, selection score on dev 2022-2024, minimum trades / year, fees, entry rule,
TP = SL = 1b, portfolio (max trades, minimum spacing in HOURS), 1% risk / trade.
No CUSUM parameter is chosen using trading results: the threshold is calibrated to the bar density on data before
2021-07 (see cusum.py), and K is derived from the bar duration.

Usage (from the BTC_PIPELINE root directory, see cusum_compare/run_compare.ipynb):
    import experiment as ex
    arms = ex.build_arms(mode="full")             # "fast" = Direction uses XGBoost only (quick trial run)
    for a in arms.values(): ex.run_arm(a)
    C = ex.compare("full", level=150)
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT / "model_training", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cusum as cs  # noqa: E402
import modelv2 as mv2  # noqa: E402
import nn_models  # noqa: E402
import strategy_h1 as st  # noqa: E402
from modelv2 import njit  # noqa: E402

ARMS = ("A_time_h1", "B_cusum_event_h1", "C_cusum_bar")
BASE = "A_time_h1"
OUT_ROOT = "artifacts/cusum_compare"
PROD_LOCKED = "artifacts/1h_strategy_v2/config_locked.json"
PROD_FOLDS = "artifacts/1h_strategy_v2/folds"
LEVELS = (150, 300)                      # minimum trades / year when selecting on dev: 150 = production, 300 = the general rule
ARM_DESC = {
    "A_time_h1": "H1, every hour, label of 8 H1 candles, hold <= 9h (production)",
    "B_cusum_event_h1": "H1, only hours with a CUSUM event, label of 8 H1 candles, hold <= 9h",
    "C_cusum_bar": "CUSUM bars, label of K bars, hold until the end of bar K+1",
}
# Column names written by model_training/strategy_h1.py (by_period) -> English names used in this module
_PROD_COLS = {"trades": "trades", "R/trade": "R/trade", "total R": "total R", "LONG share": "LONG share"}
_ORIG = {"fold_split": st.fold_split, "BPD": st.BPD, "simulate": st.simulate, "H_NS": nn_models.H_NS,
         "gap_flags": mv2.gap_flags}


# --------------------------------------------------------------------------- #
# Experiment arms
# --------------------------------------------------------------------------- #
@dataclass
class Arm:
    name: str
    mode: str                    # full | fast
    D: st.Data
    cfg: st.StrategyConfig       # not yet locked (trading parameters are chosen on dev in run_arm)
    mask: np.ndarray | None      # B: rows (samples) in use; None = all rows
    rows_per_day: float          # sample density: minimum size of the rolling threshold window = thr_min_frac * days * density
    hold: str                    # time (hold <= max_hold_hours) | bars (hold until the end of bar K+1)
    K: int
    seq_gap_hours: float = 1.0   # LSTM: a sequence of seq_len rows must fit within (seq_len - 1) * this value (hours)
    info: dict = field(default_factory=dict)

    @property
    def out(self) -> Path:
        return Path(self.cfg.output_dir) / self.mode


def base_config(name: str, mode: str) -> st.StrategyConfig:
    """Production config (every model field identical to the live bundle), unlocked, with a separate output directory for the arm."""
    d = json.loads(Path(PROD_LOCKED).read_text(encoding="utf-8"))["config"]
    cfg = st.config_from_dict(d)
    cfg = replace(cfg, output_dir=f"{OUT_ROOT}/{name}", locked_from="")
    if mode == "fast":
        cfg = replace(cfg, direction_blend={})
    elif mode != "full":
        raise ValueError("mode: full | fast")
    return cfg


def _copy_prod_folds(cfg: st.StrategyConfig, log=print) -> None:
    """Arm A reuses the production fold cache (the cache key checks data + config; on a mismatch it retrains automatically)."""
    src, dst = Path(PROD_FOLDS), Path(cfg.output_dir) / "folds"
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src.glob("*.npz"):
        if not (dst / f.name).exists():
            shutil.copy2(f, dst / f.name)
            n += 1
    if n:
        log(f"A: copied {n} production fold cache files -> {dst}")


def _rows_per_day(ts_ns: np.ndarray, spec: cs.CusumSpec) -> float:
    a, b = cs._ns(spec.calib_start), cs._ns(spec.calib_end)
    t = ts_ns[(ts_ns >= a) & (ts_ns < b)]
    return float(len(t) / ((t.max() - t.min()) / cs.NS_DAY)) if len(t) > 1 else 24.0


@contextmanager
def _gap_column():
    """modelv2.gap_flags reads the gap_flag column (CUSUM bars) instead of checking a fixed time step."""
    def gap_flags(df, bar_minutes):
        if "gap_flag" in df.columns:
            return df["gap_flag"].to_numpy(np.int64).copy()
        return _ORIG["gap_flags"](df, bar_minutes)
    mv2.gap_flags = gap_flags
    try:
        yield
    finally:
        mv2.gap_flags = _ORIG["gap_flags"]


def build_cusum_data(D_time: st.Data, cfg: st.StrategyConfig, cb: cs.CusumBars, log=print) -> st.Data:
    """Data of arm C: features (same production code) + labels on CUSUM bars."""
    t0 = time.time()
    bars = cb.bars.drop(columns=["open_time", "close_time", "n5", "first5", "last5"]).copy()
    bars = mv2.attach_funding(bars, pd.read_csv(cfg.funding_csv), st.BAR_MIN)
    with _gap_column():
        ds, X, names = st.build_features(bars, pd.read_csv(cfg.positioning_csv), cfg)
    log(f"C: {len(bars):,} CUSUM bars, {len(ds.decision_idx):,} samples, touch {ds.x.shape[1]} features, "
        f"direction {X.shape[1]} features, {time.time() - t0:.0f}s")
    D = st.Data(cfg=cfg, df=bars, d5=D_time.d5, ds=ds, xd=X, dir_names=names)
    D.bar_last5 = cb.bars["last5"].to_numpy(np.int64)      # index of the last 5m candle of each bar (to hold trades by bars)
    return D


def build_arms(mode: str = "full", spec: cs.CusumSpec | None = None, arms=ARMS, log=print) -> dict:
    """Build the data for the arms. Run with the working directory = the BTC_PIPELINE root (as in train_strategy_h1.ipynb)."""
    if not Path(PROD_LOCKED).exists():
        raise RuntimeError(f"{PROD_LOCKED} not found: os.chdir to the BTC_PIPELINE root directory")
    spec = cs.CusumSpec() if spec is None else spec
    cfgA = base_config("A_time_h1", mode)
    D_time = st.build(cfgA, log=log)
    if len(D_time.d5) and not np.array_equal(D_time.d5.index.to_numpy(), np.arange(len(D_time.d5))):
        raise RuntimeError("d5 must have index 0..n-1")
    cb = cs.build(D_time.d5, spec, log=log)
    out = {}
    if "A_time_h1" in arms:
        _copy_prod_folds(cfgA, log)
        out["A_time_h1"] = Arm("A_time_h1", mode, D_time, cfgA, None, float(st.BPD), "time", cfgA.horizon,
                               info={"cusum": cb.calib})
    if "B_cusum_event_h1" in arms:
        cfg = base_config("B_cusum_event_h1", mode)
        mask = np.isin(D_time.ds.timestamp_ns, cs.event_hours(cb))
        rpd = _rows_per_day(D_time.ds.timestamp_ns[mask], spec)
        DB = st.Data(cfg=cfg, df=D_time.df, d5=D_time.d5, ds=D_time.ds, xd=D_time.xd, dir_names=D_time.dir_names)
        out["B_cusum_event_h1"] = Arm("B_cusum_event_h1", mode, DB, cfg, mask, rpd, "time", cfg.horizon,
                                      info={"cusum": cb.calib, "share_rows": float(mask.mean())})
        log(f"B: kept {mask.sum():,} / {len(mask):,} hours ({mask.mean():.1%}), {rpd:.1f} samples / day")
    if "C_cusum_bar" in arms:
        cfg = replace(base_config("C_cusum_bar", mode), horizon_hours=cb.K, max_hold_hours=cb.K + 1)
        DC = build_cusum_data(D_time, cfg, cb, log)
        rpd = _rows_per_day(DC.ds.timestamp_ns, spec)
        out["C_cusum_bar"] = Arm("C_cusum_bar", mode, DC, cfg, None, rpd, "bars", cb.K, seq_gap_hours=4.0,
                                 info={"cusum": cb.calib})
        log(f"C: {rpd:.1f} samples / day, label K = {cb.K} bars, LSTM allows {cfg_seq(out['C_cusum_bar'])}")
    for a in out.values():
        a.info["cusum_bars"] = cb
    return out


def cfg_seq(a: Arm) -> str:
    L = nn_models.LSTMParams().seq_len
    return f"a sequence of {L} bars within <= {(L - 1) * a.seq_gap_hours:.0f}h"


# --------------------------------------------------------------------------- #
# Hook points into strategy_h1 (only while running one arm)
# --------------------------------------------------------------------------- #
def _masked_fold_split(mask: np.ndarray):
    orig = _ORIG["fold_split"]

    def fold_split(D, q, cfg, test_end_ns=None):
        sp = orig(D, q, cfg, test_end_ns)
        for k in ("train", "es", "cal", "test", "window"):
            sp[k] = sp[k][mask[sp[k]]]
        if min(len(sp["train"]), len(sp["es"]), len(sp["cal"]), len(sp["test"])) == 0:
            raise ValueError(f"{q}: too few samples after the CUSUM filter")
        return sp
    return fold_split


@njit(cache=True)
def _simulate_var(o, h, l, c, start, side, b, tp_mult, sl_mult, maxb, mode, pb_mult, pb_bars, fill_bp, end_idx):
    """Copy of strategy_h1._simulate, differing only in: the maximum holding time maxb[j] (5m candles) is per trade."""
    m = len(start)
    ent = np.full(m, -1, np.int64)
    epx = np.full(m, np.nan)
    maker = np.zeros(m, np.bool_)
    ex = np.full(m, -1, np.int64)
    xpx = np.full(m, np.nan)
    kind = np.zeros(m, np.int64)
    R = np.full(m, np.nan)
    for j in range(m):
        s, i0 = side[j], start[j]
        sl, tp = sl_mult * b[j], tp_mult * b[j]
        intrabar = False
        if i0 > end_idx:
            continue
        if mode == 1:
            lim = o[i0] * math.exp(-s * pb_mult * b[j])
            filled, e = -1, 0.0
            for k in range(i0, min(i0 + pb_bars, end_idx + 1)):
                if (s > 0 and o[k] <= lim) or (s < 0 and o[k] >= lim):
                    filled, e = k, o[k]
                    break
                if (s > 0 and l[k] <= lim * (1 - fill_bp)) or (s < 0 and h[k] >= lim * (1 + fill_bp)):
                    filled, e, intrabar = k, lim, True
                    break
            if filled >= 0:
                ie = filled
                maker[j] = True
            else:
                ie = i0 + pb_bars
                if ie > end_idx:
                    continue
                e = o[ie]
        else:
            ie, e = i0, o[i0]
        ent[j], epx[j] = ie, e
        tpp, slp = e * math.exp(s * tp), e * math.exp(-s * sl)
        k_end = min(end_idx + 1, ie + maxb[j])
        done = False
        for k in range(ie, k_end):
            if (s > 0 and l[k] <= slp) or (s < 0 and h[k] >= slp):
                px = slp
                if (s > 0 and o[k] < slp) or (s < 0 and o[k] > slp):
                    px = o[k]
                ex[j], xpx[j], kind[j] = k, px, -1
                done = True
                break
            if intrabar and k == ie:
                continue
            if (s > 0 and h[k] >= tpp) or (s < 0 and l[k] <= tpp):
                ex[j], xpx[j], kind[j] = k, tpp, 1
                done = True
                break
        if not done:
            ex[j], xpx[j] = k_end - 1, c[k_end - 1]
            kind[j] = 4 if (ie + maxb[j] > end_idx + 1) else 3
        R[j] = s * math.log(xpx[j] / e) / sl
    return ent, epx, maker, ex, xpx, kind, R


def hold_bars_time(D, S, start, cfg) -> np.ndarray:
    return np.full(len(S), cfg.max_hold_hours * 12, np.int64)


def hold_bars_cusum(D, S, start, cfg, K: int) -> np.ndarray:
    """Hold until bar K+1 after the signal bar closes (known as soon as that bar closes, no look-ahead)."""
    t = D.ds.decision_idx[S["sample"].to_numpy(np.int64)]
    j = t + K + 1
    last = D.bar_last5
    n5 = len(D.d5)
    end5 = np.where(j < len(last), last[np.minimum(j, len(last) - 1)], n5 - 1)
    return np.maximum(end5 - start + 1, 1).astype(np.int64)


def simulate_var(D, rows: pd.DataFrame, cfg, end_ns: int | None = None, hold_fn=hold_bars_time) -> pd.DataFrame:
    """Like strategy_h1.simulate (line for line identical), with the holding time taken from hold_fn."""
    E = st._exec_arrays(D)
    t5 = E["t"]
    dec = rows.t_ns.to_numpy(np.int64) + st.BAR_MIN * st.NS_MIN
    start = np.searchsorted(t5, dec)
    end_idx = len(t5) - 1 if end_ns is None else int(np.searchsorted(t5, end_ns) - 1)
    ok = (start <= end_idx) & (start < len(t5))
    ok[ok] &= (t5[start[ok]] - dec[ok]) <= cfg.max_entry_delay_min * st.NS_MIN
    S = rows[ok].copy()
    maxb = hold_fn(D, S, start[ok].astype(np.int64), cfg)
    ent, epx, maker, ex, xpx, kind, R = _simulate_var(
        E["o"], E["h"], E["l"], E["c"], start[ok].astype(np.int64), S.side.to_numpy(np.float64), S.b.to_numpy(np.float64),
        cfg.tp_mult, cfg.sl_mult, maxb, 1 if cfg.entry_mode == "limit_pullback" else 0,
        cfg.pullback_mult, max(1, cfg.pullback_minutes // 5), cfg.fill_bp, end_idx)
    S["entry_idx"], S["entry"], S["maker"], S["exit_idx"], S["exit"], S["kind"], S["R_gross"] = ent, epx, maker, ex, xpx, kind, R
    S = S[S.entry_idx >= 0].copy()
    S["sl_pct"] = cfg.sl_mult * S.b.to_numpy()
    fe = np.where(S.maker.to_numpy(), cfg.fee_maker, cfg.fee_taker)
    S["R"] = S.R_gross - (fe + cfg.fee_taker) / S.sl_pct
    S["entry_ns"], S["exit_ns"] = t5[S.entry_idx.to_numpy()], t5[S.exit_idx.to_numpy()]
    return S.sort_values("t_ns").reset_index(drop=True)


@contextmanager
def arm_patches(arm: Arm):
    """The only hook points that differ from production, effective only inside the with block:
    - B: every fold keeps only the rows with a CUSUM event (train, early stopping, calibration, forecast / threshold window, test);
    - the minimum size of the rolling threshold window follows the arm's sample density (A: 24 / day as in production);
    - C: trades are held by bars; the LSTM receives bar sequences that span longer than 1h / bar."""
    try:
        if arm.mask is not None:
            st.fold_split = _masked_fold_split(arm.mask)
        st.BPD = arm.rows_per_day
        if arm.hold == "bars":
            K = arm.K
            st.simulate = lambda D, rows, cfg, end_ns=None: simulate_var(
                D, rows, cfg, end_ns, lambda D_, S, s, c: hold_bars_cusum(D_, S, s, c, K))
        nn_models.H_NS = int(arm.seq_gap_hours * cs.NS_HOUR)
        yield
    finally:
        st.fold_split, st.BPD, st.simulate = _ORIG["fold_split"], _ORIG["BPD"], _ORIG["simulate"]
        nn_models.H_NS = _ORIG["H_NS"]


# --------------------------------------------------------------------------- #
# Run one arm: dev -> select -> lock -> test (the exact sequence of train_strategy_h1.ipynb)
# --------------------------------------------------------------------------- #
TRADE_COLS = ["t_ns", "entry_ns", "exit_ns", "side", "b", "sl_pct", "p_touch", "p_up", "maker", "kind", "R_gross", "R",
              "fold", "sample"]


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _seed_trades(D, P, cfg, phase) -> dict:
    """{seed | 'ens': trades} with the same locked parameters."""
    seeds = [c[len("p_touch_s"):] for c in P.columns if c.startswith("p_touch_s")]
    out = {}
    for s in seeds + ["ens"]:
        T = st.evaluate(D, P, cfg, phase, suffix="" if s == "ens" else f"_s{s}")["trades"]
        out[s] = T[[c for c in TRADE_COLS if c in T]].reset_index(drop=True)
    return out


def test_grid(D, P, cfg, grid=None) -> pd.DataFrame:
    """FOR REFERENCE (not used for selection): every grid cell on test -> the R/trade curve by trades / year."""
    grid = dict(st.GRID if grid is None else grid)
    years = tuple(sorted(set(st._dti(P.t_ns[P.is_test]).year)))
    sig = st.make_signals(P, cfg, grid["touch_top"], grid["dir_top"])
    span_y = (P.t_ns[P.is_test].max() - P.t_ns[P.is_test].min()) / (365.25 * st.NS_DAY)
    out = []
    for tt in grid["touch_top"]:
        for dt in grid["dir_top"]:
            for em in grid["entry_mode"]:
                S = st.simulate(D, sig["rows"][sig[(float(tt), float(dt))]], replace(cfg, entry_mode=em), None)
                for mp in grid["max_positions"]:
                    for gp in grid["min_gap_bars"]:
                        T = S[st.select_trades(S, mp, gp)]
                        out.append({"touch_top": tt, "dir_top": dt, "entry_mode": em, "max_positions": mp,
                                    "min_gap_bars": gp, "trades": len(T), "trades/year": len(T) / span_y,
                                    "R/trade": float(T.R.mean()) if len(T) else np.nan, **st._year_stats(T, years)})
    return pd.DataFrame(out)


def run_arm(arm: Arm, levels=LEVELS, frozen: bool = False, log=print) -> dict:
    """Walk-forward dev, select + lock the trading parameters on dev for each trades / year level, walk-forward test, evaluate.
    As in production: parameters are selected on the dev forecasts of the Direction XGBoost and evaluated with the ensemble Direction (mode full).
    Results are written to artifacts/cusum_compare/<arm>/<mode>/."""
    D, cfg, out = arm.D, arm.cfg, arm.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {"arm": arm.name, "mode": arm.mode, "levels": {}}
    with arm_patches(arm):
        P_dev, R_dev = st.walk_forward_blend(D, cfg, "dev", log=log)
        P_sel = st.walk_forward(D, cfg, "dev", log=lambda *a: None)[0] if cfg.direction_blend else P_dev
        R_dev.to_csv(out / "auc_dev.csv", index=False)
        P_dev.to_pickle(out / "P_dev.pkl")
        locked = {}
        for lvl in levels:
            c = replace(cfg, min_trades_per_year=lvl)
            G = st.grid_search(D, P_sel, c, log=log)
            G.to_csv(out / f"grid_dev_{lvl}.csv", index=False)
            try:
                best = st.select_best(G)
            except ValueError:
                log(f"{arm.name}: no cell reaches >= {lvl} trades / year on dev")
                res["levels"][lvl] = {"locked": None}
                continue
            locked[lvl] = st.lock_config(c, best, G, path=str(out / f"config_locked_{lvl}.json"))
            st.nested_selection(G, c).to_csv(out / f"nested_{lvl}.csv", index=False)
            ev = st.evaluate(D, P_dev, locked[lvl], "dev")
            st.seed_table(D, P_dev, locked[lvl], "dev").to_csv(out / f"seeds_dev_{lvl}.csv")
            res["levels"][lvl] = {"locked": {a: (best[a].item() if hasattr(best[a], "item") else best[a]) for a in st.GRID},
                                  "dev": ev["summary"]}
        if not locked:
            _save_json(out / "run.json", res)
            return res
        any_cfg = next(iter(locked.values()))           # every level has the same model fields -> the same test forecasts
        P_test, R_test = st.walk_forward_blend(D, any_cfg, "test", log=log)
        R_test.to_csv(out / "auc_test.csv", index=False)
        P_test.to_pickle(out / "P_test.pkl")
        for lvl, c in locked.items():
            ev = st.evaluate(D, P_test, c, "test")
            st.save_result(ev, replace(c, output_dir=str(out)), f"test_{lvl}")
            st.seed_table(D, P_test, c, "test").to_csv(out / f"seeds_test_{lvl}.csv")
            pd.to_pickle(_seed_trades(D, P_test, c, "test"), out / f"trades_test_{lvl}.pkl")
            res["levels"][lvl]["test"] = ev["summary"]
            if frozen:
                P_fr, _ = st.walk_forward_blend(D, c, "frozen", log=log)
                res["levels"][lvl]["frozen"] = st.evaluate(D, P_fr, c, "frozen")["summary"]
        test_grid(D, P_test, any_cfg).to_csv(out / "grid_test_reference.csv", index=False)
    res["seconds"] = round(time.time() - t0)
    res["data"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in data_summary(arm).items()}
    _save_json(out / "run.json", res)
    log(f"{arm.name} ({arm.mode}): done in {res['seconds']}s -> {out}")
    return res


def eval_with_cell(arm: Arm, cell: dict, level: int) -> pd.DataFrame:
    """Evaluate the arm's test forecasts with given trading parameters (e.g. A's locked cell): compare on the same cell."""
    out = arm.out
    P = pd.read_pickle(out / "P_test.pkl")
    c = st.load_locked(str(out / f"config_locked_{level}.json"))
    c = replace(c, **cell)
    with arm_patches(arm):
        # the row labels come from model_training/strategy_h1.seed_table -> display names
        return st.seed_table(arm.D, P, c, "test").rename(
            index={"std seed": "seed std"})


# --------------------------------------------------------------------------- #
# Data / label report
# --------------------------------------------------------------------------- #
def data_report(arm: Arm) -> pd.DataFrame:
    """By year, on exactly the samples the arm uses: sample count, samples / day, b, touch rate, direction balance, label duration."""
    ds = arm.D.ds
    m = np.ones(len(ds.timestamp_ns), bool) if arm.mask is None else arm.mask
    lab = ds.labels
    dur = (ds.label_end_ns - ds.timestamp_ns) / cs.NS_HOUR
    T = pd.DataFrame({"year": pd.to_datetime(ds.timestamp_ns, utc=True).year, "b": ds.barrier_pct * 100,
                      "touch": lab["y_touch"], "up": lab["first"] == 1,
                      "tie": (lab["y_touch"] == 1) & (lab["first"] == 0), "dur": dur, "t": ds.timestamp_ns})[m]
    g = T.groupby("year")
    days = g.t.apply(lambda s: (s.max() - s.min()) / cs.NS_DAY)
    return pd.DataFrame({
        "samples": g.size(), "samples/day": g.size() / days, "b mean %": g.b.mean(), "touch rate": g.touch.mean(),
        "up first / touched": g.apply(lambda x: x.up.sum() / max(x.touch.sum() - x.tie.sum(), 1)),
        "both levels in same bar": g.tie.mean(), "label length mean (h)": g.dur.mean(), "label length median (h)": g.dur.median(),
        "label length p5 (h)": g.dur.quantile(0.05), "label length p95 (h)": g.dur.quantile(0.95),
    }).round(4)


def data_summary(arm: Arm) -> dict:
    R = data_report(arm)
    return {"desc": ARM_DESC[arm.name], "rows_per_day_calib": arm.rows_per_day, "K": arm.K, "hold": arm.hold,
            "samples": int(R["samples"].sum()), "b_mean_pct": float((R["b mean %"] * R["samples"]).sum() / R["samples"].sum()),
            "label_hours_mean": float((R["label length mean (h)"] * R["samples"]).sum() / R["samples"].sum()),
            "cusum": {k: v for k, v in arm.info.get("cusum", {}).items() if k != "spec"}}


# --------------------------------------------------------------------------- #
# Compare the arms (reads the saved results -> can be rerun without retraining)
# --------------------------------------------------------------------------- #
def _arm_dir(name: str, mode: str) -> Path:
    return Path(OUT_ROOT) / name / mode


def load_trades(name: str, mode: str, level: int) -> dict | None:
    f = _arm_dir(name, mode) / f"trades_test_{level}.pkl"
    return pd.read_pickle(f) if f.exists() else None


def _r_per_trade(T: dict) -> dict:
    return {s: float(t.R.mean()) if len(t) else np.nan for s, t in T.items()}


def seed_stats(T: dict) -> dict:
    r = _r_per_trade(T)
    single = np.array([v for k, v in r.items() if k != "ens"])
    return {"R/trade ens": r["ens"], "seed mean": float(np.nanmean(single)), "seed std": float(np.nanstd(single, ddof=1)),
            "worst seed": float(np.nanmin(single)), "best seed": float(np.nanmax(single))}


def _daily(T: pd.DataFrame, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(total R, trade count) by signal day (UTC) on the day grid `days`."""
    d = (T.t_ns.to_numpy(np.int64) // cs.NS_DAY)
    k = np.searchsorted(days, d)
    sR, n = np.zeros(len(days)), np.zeros(len(days))
    np.add.at(sR, k, T.R.to_numpy())
    np.add.at(n, k, 1)
    return sR, n


def _block_weights(n_days: int, block: int, n_boot: int, rng) -> np.ndarray:
    """Moving block bootstrap: the number of times each day is drawn (n_boot x n_days)."""
    nb = math.ceil(n_days / block)
    W = np.zeros((n_boot, n_days))
    starts = rng.integers(0, n_days - block + 1, size=(n_boot, nb))
    for j in range(nb):
        for o in range(block):
            idx = starts[:, j] + o
            np.add.at(W, (np.arange(n_boot), idx), 1)
    return W


def paired_bootstrap(TA: dict, TB: dict, block_days: int = 20, n_boot: int = 5000, seed: int = 0) -> dict:
    """Difference in R/trade (B - A), bootstrapped over shared CALENDAR-DAY blocks (both arms draw the same days) -> preserves the correlation
    through market regimes. Statistics: ensemble R/trade and the mean R/trade of the seeds."""
    allT = [t for T in (TA, TB) for t in T.values() if len(t)]
    d0 = min(int(t.t_ns.min()) for t in allT) // cs.NS_DAY
    d1 = max(int(t.t_ns.max()) for t in allT) // cs.NS_DAY
    days = np.arange(d0, d1 + 1)
    W = _block_weights(len(days), block_days, n_boot, np.random.default_rng(seed))

    def stat(T):
        ens = _daily(T["ens"], days)
        e = (W @ ens[0]) / np.maximum(W @ ens[1], 1)
        seeds = [k for k in T if k != "ens"]
        ms = np.mean([(W @ _daily(T[s], days)[0]) / np.maximum(W @ _daily(T[s], days)[1], 1) for s in seeds], axis=0)
        return e, ms

    eA, mA = stat(TA)
    eB, mB = stat(TB)
    out = {}
    for nm, a, b in (("R/trade ens", eA, eB), ("seed mean", mA, mB)):
        d = b - a
        out[nm] = {"diff (B-A)": float(np.mean(d)), "CI 2.5%": float(np.quantile(d, 0.025)),
                   "CI 97.5%": float(np.quantile(d, 0.975)), "P(diff > 0)": float((d > 0).mean())}
    return out


def verdict(sA: dict, sB: dict) -> dict:
    """Pre-set criterion (README): better = seed mean rises AND the worst seed rises. A lower seed std is a secondary condition."""
    better = sB["seed mean"] > sA["seed mean"] and sB["worst seed"] > sA["worst seed"]
    worse = sB["seed mean"] < sA["seed mean"] and sB["worst seed"] < sA["worst seed"]
    return {"better than reference": bool(better), "worse than reference": bool(worse),
            "narrower seed std": bool(sB["seed std"] < sA["seed std"])}


def compare(mode: str = "full", level: int = 150, arms=ARMS, base: str = BASE, block_days: int = 20,
            n_boot: int = 5000) -> dict:
    """Comparison table on TEST with the config locked on dev (level = trades / year)."""
    rows, boot, years, quarters = [], {}, {}, {}
    T = {a: load_trades(a, mode, level) for a in arms}
    for a in arms:
        d = _arm_dir(a, mode)
        if T[a] is None:
            rows.append({"arm": a, "description": ARM_DESC[a], "note": "no results yet / no valid cell"})
            continue
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        lv = run["levels"][str(level)]
        sm = lv["test"]
        n_years = (T[a]["ens"].t_ns.max() - T[a]["ens"].t_ns.min()) / (365.25 * cs.NS_DAY)
        rows.append({"arm": a, "description": ARM_DESC[a], "locked cell (dev)": lv["locked"],
                     "samples": run["data"]["samples"], "b mean %": run["data"]["b_mean_pct"],
                     "label mean (h)": run["data"]["label_hours_mean"],
                     "trades": sm["trades"], "trades/year": sm["trades"] / max(n_years, 1e-9), **seed_stats(T[a]),
                     "win rate": sm["win_rate"], "DD R": sm["max_dd_R"], "DD %": sm.get("max_dd_pct"),
                     "return % of equity": (sm.get("equity_multiple", np.nan) - 1) * 100, "negative quarters": sm["negative_quarters"],
                     "LONG share": sm["long_share"], "timeouts": sm["timeout_share"],
                     "R/trade dev (ens)": lv["dev"]["R_per_trade"]})
        years[a] = pd.read_csv(d / f"test_{level}" / "by_year.csv", index_col=0).rename(columns=_PROD_COLS)
        quarters[a] = pd.read_csv(d / f"test_{level}" / "by_quarter.csv", index_col=0).rename(columns=_PROD_COLS)
    S = pd.DataFrame(rows).set_index("arm")
    V = {}
    if T.get(base) is not None:
        sA = seed_stats(T[base])
        for a in arms:
            if a != base and T[a] is not None:
                V[a] = verdict(sA, seed_stats(T[a]))
                boot[a] = paired_bootstrap(T[base], T[a], block_days, n_boot)
    by_year = pd.concat({a: y[["trades", "R/trade", "total R", "LONG share"]] for a, y in years.items()}, axis=1)
    by_q = pd.concat({a: q[["trades", "R/trade"]] for a, q in quarters.items()}, axis=1)
    return {"summary": S, "verdict": pd.DataFrame(V).T, "bootstrap": boot, "by_year": by_year, "by_quarter": by_q,
            "daily_corr": daily_corr(T)}


def daily_corr(T: dict) -> pd.DataFrame:
    """Correlation of daily total R between arms (ensemble trades): high = the arms capture the same opportunities."""
    S = {}
    for a, t in T.items():
        if t is not None and len(t["ens"]):
            x = t["ens"]
            S[a] = x.groupby(x.t_ns // cs.NS_DAY).R.sum()
    return pd.DataFrame(S).fillna(0.0).corr().round(3) if S else pd.DataFrame()


def bootstrap_table(boot: dict) -> pd.DataFrame:
    return pd.DataFrame({(a, k): v for a, b in boot.items() for k, v in b.items()}).T.round(4)


def auc_table(mode: str = "full", arms=ARMS) -> pd.DataFrame:
    """Mean AUC over the test quarters by arm and model. Note: each arm is measured on its own samples (A every hour, B event hours,
    C CUSUM bars), so AUC is for diagnostics only; the comparison criterion is the trading result."""
    rows = []
    for a in arms:
        f = _arm_dir(a, mode) / "auc_test.csv"
        if not f.exists():
            continue
        R = pd.read_csv(f)
        if "model" not in R:
            R["model"] = "xgb"
        for m, g in R.groupby("model"):
            rows.append({"arm": a, "model": m, "quarters": len(g), "AUC touch": g["AUC touch"].mean(),
                         "AUC direction (touched)": g["AUC direction (touched)"].mean(),      # column name as written by model_training/strategy_h1.py
                         "AUC touch of Direction": g["AUC touch of Direction"].mean()})   # column name as written by model_training/strategy_h1.py
    return pd.DataFrame(rows).round(4)


def check_reproduction(mode: str = "full", level: int = 150) -> pd.DataFrame:
    """Arm A reruns the entire production procedure from scratch: the locked cell and the test results must match production
    (artifacts/1h_strategy_v2). A match = the comparison framework does not distort the reference. Only meaningful in mode full, level 150."""
    prod_cfg = json.loads(Path(PROD_LOCKED).read_text(encoding="utf-8"))
    prod_sum = json.loads((Path(PROD_LOCKED).parent / "test_walkforward" / "summary.json").read_text(encoding="utf-8"))["summary"]
    d = _arm_dir(BASE, mode)
    run = json.loads((d / "run.json").read_text(encoding="utf-8"))["levels"][str(level)]
    rows = [{"item": f"locked cell: {a}", "production": prod_cfg["config"][a], "A rerun": run["locked"][a]} for a in st.GRID]
    for k in ("trades", "R_per_trade", "total_R", "win_rate", "max_dd_R"):
        rows.append({"item": f"test: {k}", "production": prod_sum.get(k), "A rerun": run["test"].get(k)})
    R = pd.DataFrame(rows)
    R["match"] = [(_close(a, b)) for a, b in zip(R["production"], R["A rerun"])]
    return R


def _close(a, b) -> bool:
    try:
        return bool(abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a))))
    except (TypeError, ValueError):
        return a == b

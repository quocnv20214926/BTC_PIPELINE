"""Does freezing the trading parameters on dev (2022-2024) explain the weaker recent test period?

Question: instead of locking the grid cell (touch_top, dir_top, entry_mode, max_positions, min_gap_bars) once on dev,
what if it were RE-SELECTED at the start of every test quarter using only data that is already complete at that time?

Everything is read from the cached walk-forward folds (no training). Models, signals and the simulator are the same as in
the locked strategy; only the choice of the grid cell changes.

Selection rule (same as lock_config / strategy_h1.select_best): per 12-month block of the history, R/trade of every cell;
score = 0.5 * mean over blocks + 0.5 * worst block, valid if >= min_trades_per_year trades in EVERY block, then the
neighbourhood ("region") score of strategy_h1._region; the best valid cell wins.
History used at the start of quarter Q (qs = first day of Q):
  - only trades whose exit is before qs (nothing from Q itself or later),
  - ROLL36 : the last three 12-month blocks before qs,
  - EXPAND : all complete 12-month blocks before qs (aligned backwards from qs, starting 2022-01-01).
If no cell is valid the previous selection is kept.

Compared on the walk-forward test (2025Q1 -> 2026-10-08, the same window as the locked backtest):
  LOCKED   the locked cell, fixed
  ROLL36   re-selected every quarter, rolling 3-year history
  EXPAND   re-selected every quarter, expanding history
Context (not strategies): mean / median of all cells, percentile of the locked cell, hindsight-best cell on test.

Pre-registered reading:
  "Freezing hurt"      : a re-selected variant has higher total R than LOCKED and the 95% week-bootstrap interval of the mean
                         weekly difference is above 0.
  "Freezing helped"    : the same with the sign reversed.
  otherwise            : no evidence that freezing the parameters explains the weaker test period.

Usage (repo root):
    python model_training/exp_reselect.py            # full run (about a few minutes, no training)
    python model_training/exp_reselect.py --quick    # smoke test (2x2 grid), numbers are NOT results
Outputs: artifacts/1h_strategy_v2/exp_reselect/{report.txt, selections.csv, summary.csv, by_year.csv, cells_test.csv, weekly.csv}
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))
import strategy_h1 as st  # noqa: E402
import exp_exec_variants as ex  # noqa: E402

OUT = ex.V2 / "exp_reselect"
MIN_BLOCKS = 3
N_BOOT = 5000
SEED = 20261201


def cell_key(tt, dt, em, mp, gp) -> tuple:
    return (float(tt), float(dt), str(em), int(mp), int(gp))


def simulate_cells(D, P, cfg, grid, end_ns, t_max=None) -> dict:
    """Trades of every grid cell (portfolio rule applied per cell) for one phase."""
    sig = st.make_signals(P, cfg, grid["touch_top"], grid["dir_top"])
    rows = sig["rows"]
    out = {}
    for tt in grid["touch_top"]:
        for dt in grid["dir_top"]:
            m = sig[(float(tt), float(dt))]
            if t_max is not None:
                m = m & (rows.t_ns.to_numpy() < t_max)
            for em in grid["entry_mode"]:
                S = st.simulate(D, rows[m], replace(cfg, entry_mode=em), end_ns)
                for mp in grid["max_positions"]:
                    for gp in grid["min_gap_bars"]:
                        out[cell_key(tt, dt, em, mp, gp)] = S[st.select_trades(S, mp, gp)].reset_index(drop=True)
    return out


def blocks_for(qs: pd.Timestamp, first: pd.Timestamp, kind: str) -> list[tuple[int, int]]:
    """12-month blocks (start_ns, end_ns), newest first, aligned backwards from qs."""
    res, j = [], 0
    while True:
        a, b = qs - pd.DateOffset(months=12 * (j + 1)), qs - pd.DateOffset(months=12 * j)
        if a < first:
            break
        res.append((a.value, b.value))
        j += 1
    return res[:3] if kind == "ROLL36" else res


def select_cell(trades: dict, grid: dict, cfg, qs: pd.Timestamp, first: pd.Timestamp, kind: str):
    blocks = blocks_for(qs, first, kind)
    if len(blocks) < MIN_BLOCKS:
        return None, {}
    rows = []
    for key, T in trades.items():
        T = T[T.exit_ns < qs.value]
        r = dict(zip(("touch_top", "dir_top", "entry_mode", "max_positions", "min_gap_bars"), key))
        for j, (a, b) in enumerate(blocks):
            x = T.R[(T.t_ns >= a) & (T.t_ns < b)]
            r[f"n_{j}"], r[f"R_{j}"] = int(len(x)), (float(x.mean()) if len(x) else np.nan)
        rows.append(r)
    G = pd.DataFrame(rows)
    nb = len(blocks)
    R = G[[f"R_{j}" for j in range(nb)]].to_numpy()
    n = G[[f"n_{j}" for j in range(nb)]].to_numpy()
    w = cfg.select_weight_worst
    score = pd.Series((1 - w) * np.nanmean(R, axis=1) + w * np.nanmin(R, axis=1), index=G.index)      # same as strategy_h1._score_cols
    valid = pd.Series((n >= cfg.min_trades_per_year).all(axis=1) & np.isfinite(R).all(axis=1), index=G.index)
    reg = st._region(G, score, valid, grid)
    ok = valid & reg.notna()
    if not ok.any():
        return None, {}
    G["score"], G["region"] = score, reg
    best = G[ok].sort_values(["region", "score"], ascending=False).iloc[0]
    return cell_key(best.touch_top, best.dir_top, best.entry_mode, best.max_positions, best.min_gap_bars), {
        "n_blocks": len(blocks), "score": float(best.score), "region": float(best.region)}


def weekly(T: pd.DataFrame, weeks: pd.PeriodIndex) -> np.ndarray:
    if not len(T):
        return np.zeros(len(weeks))
    p = pd.to_datetime(T.t_ns, utc=True).dt.tz_localize(None).dt.to_period("W")
    return pd.Series(T.R.to_numpy(), index=p).groupby(level=0).sum().reindex(weeks, fill_value=0.0).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        lines.append(s)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    grid = dict(st.GRID)
    if a.quick:
        grid["touch_top"], grid["dir_top"] = grid["touch_top"][:2], grid["dir_top"][:2]
        say("QUICK MODE: 2x2 grid, numbers are NOT results")
    locked_key = cell_key(cfg.touch_top, cfg.dir_top, cfg.entry_mode, cfg.max_positions, cfg.min_gap_bars)
    if locked_key not in {cell_key(t, d, e, m, g) for t in grid["touch_top"] for d in grid["dir_top"]
                          for e in grid["entry_mode"] for m in grid["max_positions"] for g in grid["min_gap_bars"]}:
        raise SystemExit(f"locked cell {locked_key} is not in the grid")

    D = st.build(cfg, log=say)
    dev_end = st._ns(cfg.dev_end)
    P_dev, P_test = ex.load_P(D, cfg, "dev", say), ex.load_P(D, cfg, "test", say)
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    t_end = (pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)).value     # same window as the locked backtest
    say(f"test window: 2025Q1 -> {pd.to_datetime(t_end, utc=True):%Y-%m-%d %H:%M} UTC")

    dev = simulate_cells(D, P_dev, cfg, grid, dev_end)
    test = simulate_cells(D, P_test, cfg, grid, None, t_max=t_end)
    full = {k: pd.concat([dev[k], test[k]], ignore_index=True) for k in dev}
    say(f"cells: {len(full)}")

    # ------------------------------------------------------------------ reproduction checks
    ref_t = pd.read_csv(ex.V2 / "backtest_trades.csv")
    Tl = test[locked_key]
    say(f"check test : locked cell {len(Tl)} trades, total R {Tl.R.sum():.2f} | backtest_trades.csv {len(ref_t)} trades, "
        f"total R {ref_t.R.sum():.2f}")
    first = pd.Timestamp("2022-01-01")
    k0, _ = select_cell(full, grid, cfg, pd.Timestamp("2025-01-01"), first, "ROLL36")
    # at 2025-01-01 the history is dev only: use dev trades (cut at dev_end) to mirror lock_config
    k_dev, _ = select_cell(dev, grid, cfg, pd.Timestamp("2025-01-01"), first, "ROLL36")
    say(f"check select: selection on dev at 2025-01-01 = {k_dev} | locked = {locked_key} | match: {k_dev == locked_key}"
        + ("" if not a.quick else "  (quick grid: not expected to match)"))

    # ------------------------------------------------------------------ quarterly re-selection
    qs_list = list(pd.period_range("2025Q1", pd.to_datetime(t_end - 1, utc=True).tz_localize(None).to_period("Q"), freq="Q"))
    sel_rows, parts = [], {"LOCKED": [], "ROLL36": [], "EXPAND": []}
    prev = {"ROLL36": locked_key, "EXPAND": locked_key}
    for q in qs_list:
        qs, qe = q.start_time, (q + 1).start_time
        for kind in ("ROLL36", "EXPAND"):
            key, info = select_cell(full, grid, cfg, qs, first, kind)
            kept = key is None
            key = prev[kind] if kept else key
            prev[kind] = key
            sel_rows.append({"quarter": str(q), "variant": kind, "cell": key, "kept_previous": kept,
                             "is_locked_cell": key == locked_key, **info})
            T = test[key]
            parts[kind].append(T[(T.t_ns >= qs.value) & (T.t_ns < qe.value)])
        T = test[locked_key]
        parts["LOCKED"].append(T[(T.t_ns >= qs.value) & (T.t_ns < qe.value)])
    S = pd.DataFrame(sel_rows)
    S.to_csv(OUT / "selections.csv", index=False)
    say("\nSelections per quarter:")
    say(S.drop(columns=["score", "region"], errors="ignore").to_string(index=False))
    strat = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}

    # ------------------------------------------------------------------ comparison
    weeks = pd.period_range(pd.to_datetime(t_end, utc=True).tz_localize(None).to_period("W") - 200,
                            pd.to_datetime(t_end - 1, utc=True).tz_localize(None).to_period("W"), freq="W")
    weeks = weeks[weeks.start_time >= pd.Timestamp("2025-01-01")]
    wk = {k: weekly(T, weeks) for k, T in strat.items()}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(weeks), size=(N_BOOT, len(weeks)))
    rows = []
    for k, T in strat.items():
        r = {"strategy": k, "trades": len(T), "R/trade": float(T.R.mean()), "total R": float(T.R.sum()),
             "win %": float((T.R > 0).mean() * 100)}
        if k != "LOCKED":
            d = wk[k] - wk["LOCKED"]
            bs = d[idx].mean(axis=1)
            r.update({"d total R vs LOCKED": float(d.sum()), "weekly diff mean": float(d.mean()),
                      "CI95 low": float(np.percentile(bs, 2.5)), "CI95 high": float(np.percentile(bs, 97.5))})
        rows.append(r)
    cells = pd.DataFrame([{"cell": k, "trades": len(T), "R/trade": float(T.R.mean()) if len(T) else np.nan,
                           "total R": float(T.R.sum())} for k, T in test.items()])
    cells.to_csv(OUT / "cells_test.csv", index=False)
    valid = cells[cells.trades >= 100]
    lk = cells[cells.cell == locked_key].iloc[0]
    ctx = [{"strategy": "all cells: mean", "trades": float(valid.trades.mean()), "R/trade": float(valid["R/trade"].mean()),
            "total R": float(valid["total R"].mean())},
           {"strategy": "all cells: median", "trades": float(valid.trades.median()), "R/trade": float(valid["R/trade"].median()),
            "total R": float(valid["total R"].median())},
           {"strategy": "hindsight best cell (not a strategy)", "trades": float(valid.loc[valid["total R"].idxmax(), "trades"]),
            "R/trade": float(valid.loc[valid["total R"].idxmax(), "R/trade"]), "total R": float(valid["total R"].max())}]
    summ = pd.DataFrame(rows + ctx)
    summ.to_csv(OUT / "summary.csv", index=False)
    pct = float((valid["total R"] < lk["total R"]).mean() * 100)
    say("\nTest comparison (walk-forward test window):")
    say(summ.round(4).to_string(index=False))
    say(f"locked cell total R {lk['total R']:.1f} is above {pct:.0f}% of the {len(valid)} cells with >= 100 test trades")

    by = []
    for k, T in strat.items():
        y = pd.to_datetime(T.t_ns, utc=True).dt.year
        for yy, g in T.groupby(y):
            by.append({"strategy": k, "year": int(yy), "trades": len(g), "R/trade": float(g.R.mean()), "total R": float(g.R.sum())})
    by = pd.DataFrame(by)
    by.to_csv(OUT / "by_year.csv", index=False)
    say("\nBy year:")
    say(by.round(3).to_string(index=False))
    pd.DataFrame(wk, index=weeks.astype(str)).to_csv(OUT / "weekly.csv")

    # ------------------------------------------------------------------ verdict
    verdict = []
    for r in rows[1:]:
        if r["CI95 low"] > 0 and r["total R"] > rows[0]["total R"]:
            verdict.append(f"{r['strategy']}: freezing HURT")
        elif r["CI95 high"] < 0 and r["total R"] < rows[0]["total R"]:
            verdict.append(f"{r['strategy']}: freezing HELPED")
        else:
            verdict.append(f"{r['strategy']}: no evidence either way")
    say("\nPre-registered verdict: " + "; ".join(verdict))
    say("Limits: ~%d test weeks; weeks are resampled as independent; trades open across a quarter boundary belong to the cell "
        "of their own signal quarter; no seed-level variation (5-seed ensemble)." % len(weeks))
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Clean, faithful CSCV/PBO audit separating:
  1. Existing weekly-Sharpe CSCV ("instability under raw weekly-Sharpe selection", exp_overfit untouched).
  2. Faithful Grid CSCV: runs CSCV on the 96-cell grid using the EXACT production selection rule
     (0.5 * mean + 0.5 * worst period R/trade, minimum trade-count constraint, and neighbourhood region score),
     with EVERY quantity (valid mask, score, region score) computed strictly from the IS blocks of each split.
     Evaluated on BOTH:
       - Grid A: XGBoost-only (the exact dev forecasts that actually locked config_locked.json)
       - Grid B: XGB 0.5 + LSTM 0.5 (the deployed direction blend)
  3. Clean Pre-Lock Cross-Architecture CSCV: only model/label/blend/gate/sampling design choices that exist
     in cached folds (no post-lock rejected exec/regime/side variants).
  4. Untouched Forward / After-Test evaluation (2026-10-08 -> latest available positioning data), because
     PBO tests selection-overfitting risk across trials and does NOT replace true out-of-sample / paper evaluation.

Run from BTC_PIPELINE root (no retraining, uses cached folds only):
    python model_training/exp_pbo_clean.py
Outputs: artifacts/1h_strategy_v2/exp_pbo_clean/{report.txt, grid_cscv.csv, arch_trials.csv, arch_cscv.csv, forward_summary.csv}
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from dataclasses import replace
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))
sys.path.insert(0, str(ROOT / "cusum_compare"))

import backtest_recent as br  # noqa: E402
import exp_clean_config as cc  # noqa: E402
import exp_exec_variants as ex  # noqa: E402
import exp_ml_metrics as mlm  # noqa: E402
import exp_overfit as ov  # noqa: E402
import sensitivity as sv  # noqa: E402
import strategy_h1 as st  # noqa: E402

OUT = ex.V2 / "exp_pbo_clean"
DEV_WEEKS = ("2022-01-03", "2024-12-29")


# --------------------------------------------------------------------------- #
# Helpers: grid metadata, fast neighbour table, weekly sum & count matrices
# --------------------------------------------------------------------------- #
def grid_cells(grid: dict) -> list[dict]:
    rows = []
    for tt in grid["touch_top"]:
        for dt in grid["dir_top"]:
            for em in grid["entry_mode"]:
                for mp in grid["max_positions"]:
                    for gp in grid["min_gap_bars"]:
                        rows.append({
                            "name": f"grid|tt{tt}_dt{dt}_{em}_mp{mp}_gap{gp}",
                            "touch_top": tt, "dir_top": dt, "entry_mode": em,
                            "max_positions": mp, "min_gap_bars": gp,
                        })
    return rows


def neighbour_list(meta: pd.DataFrame, grid: dict) -> list[list[int]]:
    """Exact adjacency list matching strategy_h1._region (self + cells shifted by +-1 along one numeric axis)."""
    axes = list(grid)
    pos = {a: {v: i for i, v in enumerate(grid[a])} for a in axes}
    keys = [tuple(pos[a][r[a]] for a in axes) for _, r in meta[axes].iterrows()]
    lut = {k: i for i, k in enumerate(keys)}
    adj = []
    for i, k in enumerate(keys):
        nbrs = [i]
        for ai, a in enumerate(axes):
            if a not in st.NUMERIC_AXES:
                continue
            for d in (-1, 1):
                kk = list(k)
                kk[ai] += d
                j = lut.get(tuple(kk))
                if j is not None:
                    nbrs.append(j)
        adj.append(nbrs)
    return adj


def simulate_grid_matrices(D, P_dev: pd.DataFrame, cfg: st.StrategyConfig, dev_end: int,
                           grid: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """Simulate all 96 grid cells on dev and return:
    meta (96 rows), W_sum (156 x 96 weekly sum R), W_cnt (156 x 96 weekly trade counts), trades dict."""
    weeks = pd.period_range(*DEV_WEEKS, freq="W")
    meta = pd.DataFrame(grid_cells(grid))
    sig = st.make_signals(P_dev, cfg, grid["touch_top"], grid["dir_top"])
    W_sum = np.zeros((len(weeks), len(meta)), dtype=np.float64)
    W_cnt = np.zeros((len(weeks), len(meta)), dtype=np.int64)
    trades = {}

    sim_cache = {}
    for tt in grid["touch_top"]:
        for dt in grid["dir_top"]:
            rows = sig["rows"][sig[(float(tt), float(dt))]]
            for em in grid["entry_mode"]:
                sim_cache[(tt, dt, em)] = st.simulate(D, rows, replace(cfg, entry_mode=em), dev_end)

    for j, r in meta.iterrows():
        S = sim_cache[(r.touch_top, r.dir_top, r.entry_mode)]
        T = S[st.select_trades(S, int(r.max_positions), int(r.min_gap_bars))].reset_index(drop=True)
        trades[r["name"]] = T
        if len(T):
            p = pd.to_datetime(T.t_ns, utc=True).dt.tz_localize(None).dt.to_period("W")
            s = pd.Series(T.R.to_numpy(np.float64), index=p).groupby(level=0).agg(["sum", "count"])
            s = s.reindex(weeks, fill_value=0.0)
            W_sum[:, j] = s["sum"].to_numpy(np.float64)
            W_cnt[:, j] = s["count"].to_numpy(np.int64)
    return meta, W_sum, W_cnt, trades


def verify_region_equivalence(meta: pd.DataFrame, trades: dict, adj: list[list[int]], cfg: st.StrategyConfig,
                              grid: dict) -> None:
    """Confirm our fast adjacency-based region score matches strategy_h1._region to 1e-12 on full dev."""
    years = (2022, 2023, 2024)
    rows = []
    for _, r in meta.iterrows():
        T = trades[r["name"]]
        rows.append({**{a: r[a] for a in grid}, **st._year_stats(T, years)})
    G = pd.DataFrame(rows)
    sc = st._score_cols(G, years, cfg)
    reg_ref = st._region(G, sc["score"], sc["valid"], grid).to_numpy()

    s_np, v_np = sc["score"].to_numpy(), sc["valid"].to_numpy()
    reg_fast = np.full(len(meta), np.nan)
    for i, nbrs in enumerate(adj):
        if not v_np[i]:
            continue
        vals = [s_np[j] for j in nbrs if v_np[j]]
        reg_fast[i] = float(np.mean(vals))
    diff = np.nanmax(np.abs(np.nan_to_num(reg_ref, nan=-999.0) - np.nan_to_num(reg_fast, nan=-999.0)))
    assert diff < 1e-12, f"region mismatch: {diff}"


# --------------------------------------------------------------------------- #
# Tier 1: Faithful Grid CSCV (strictly IS-only selection)
# --------------------------------------------------------------------------- #
def period_score_and_valid(sum_p: np.ndarray, cnt_p: np.ndarray, min_tr: int, w_worst: float) -> tuple[np.ndarray, np.ndarray]:
    """sum_p, cnt_p: (P_periods, N_cells). Returns (score[N], valid[N])."""
    with np.errstate(divide="ignore", invalid="ignore"):
        R_p = np.where(cnt_p > 0, sum_p / cnt_p, np.nan)
    mean_r = np.nanmean(R_p, axis=0)
    worst_r = np.nanmin(R_p, axis=0)
    score = (1.0 - w_worst) * mean_r + w_worst * worst_r
    valid = (cnt_p >= min_tr).all(axis=0) & np.isfinite(R_p).all(axis=0)
    return score, valid


def region_from_arrays(score: np.ndarray, valid: np.ndarray, adj: list[list[int]]) -> np.ndarray:
    out = np.full(len(score), np.nan, dtype=np.float64)
    for i, nbrs in enumerate(adj):
        if not valid[i]:
            continue
        vals = [score[j] for j in nbrs if valid[j]]
        out[i] = float(np.mean(vals))
    return out


def faithful_grid_cscv(
    meta: pd.DataFrame,
    W_sum: np.ndarray,
    W_cnt: np.ndarray,
    adj: list[list[int]],
    S: int,
    grouping: str,
    min_tr_period: int,
    w_worst: float,
    locked_name: str,
) -> dict:
    """CSCV on 96-cell grid where EVERY part of selection (valid, score, region) is computed strictly from IS.
    grouping:
      - 'raw_sr'  : baseline raw weekly-SR argmax (no region, no valid mask)
      - 'pairs'   : S=12 -> pair the 6 IS blocks (sorted chronologically) into 3 x 26-week periods (exact 3-period mirror of 3 dev years)
      - 'blocks'  : use each block in IS as its own period (S=12 -> 6 x 13w blocks; S=6 -> 3 x 26w blocks)
    """
    W, N = W_sum.shape
    blocks = np.array_split(np.arange(W), S)
    B_sum = np.vstack([W_sum[b].sum(axis=0) for b in blocks])  # (S, N)
    B_cnt = np.vstack([W_cnt[b].sum(axis=0) for b in blocks])  # (S, N)
    names = list(meta["name"])
    lock_idx = names.index(locked_name)

    logits_obj_all, logits_obj_val = [], []
    logits_rpt_all, logits_rpt_val = [], []
    logits_sr_all, logits_sr_val = [], []
    is_best_val, oos_of_is_obj, oos_of_is_rpt, oos_of_is_sr = [], [], [], []
    oos_med_obj, oos_med_rpt, oos_med_sr = [], [], []
    oos_loss, picked_locked, skipped = [], 0, 0
    winners = {}
    valid_counts = []

    for comb in itertools.combinations(range(S), S // 2):
        is_b = list(comb)
        oo_b = [i for i in range(S) if i not in comb]
        iis = np.concatenate([blocks[i] for i in is_b])
        ioo = np.concatenate([blocks[i] for i in oo_b])
        sr_is = ov.sharpe(W_sum[iis])
        sr_oo = ov.sharpe(W_sum[ioo])

        # Aggregate periods inside IS and OOS
        if grouping == "pairs":
            # Group 6 blocks chronologically into 3 pairs of 2 blocks (26 weeks each)
            sum_is = np.vstack([B_sum[is_b[2 * k]] + B_sum[is_b[2 * k + 1]] for k in range(len(is_b) // 2)])
            cnt_is = np.vstack([B_cnt[is_b[2 * k]] + B_cnt[is_b[2 * k + 1]] for k in range(len(is_b) // 2)])
            sum_oo = np.vstack([B_sum[oo_b[2 * k]] + B_sum[oo_b[2 * k + 1]] for k in range(len(oo_b) // 2)])
            cnt_oo = np.vstack([B_cnt[oo_b[2 * k]] + B_cnt[oo_b[2 * k + 1]] for k in range(len(oo_b) // 2)])
        else:
            sum_is, cnt_is = B_sum[is_b], B_cnt[is_b]
            sum_oo, cnt_oo = B_sum[oo_b], B_cnt[oo_b]

        sc_is, val_is = period_score_and_valid(sum_is, cnt_is, min_tr_period, w_worst)
        sc_oo, _ = period_score_and_valid(sum_oo, cnt_oo, 1, w_worst)
        with np.errstate(divide="ignore", invalid="ignore"):
            rpt_oo = np.where(cnt_oo.sum(axis=0) > 0, sum_oo.sum(axis=0) / cnt_oo.sum(axis=0), np.nan)

        if grouping == "raw_sr":
            n = int(np.argmax(sr_is))
            pool = np.ones(N, dtype=bool)
            is_best_val.append(float(sr_is[n]))
        else:
            reg_is = region_from_arrays(sc_is, val_is, adj)
            ok = val_is & np.isfinite(reg_is)
            valid_counts.append(int(ok.sum()))
            if not ok.any():
                skipped += 1
                continue
            cand = np.flatnonzero(ok)
            # Exact tie-break as strategy_h1.select_best: sort by (region_score, score) descending
            best_pos = max(cand, key=lambda idx: (reg_is[idx], sc_is[idx]))
            n = int(best_pos)
            pool = ok
            is_best_val.append(float(sc_is[n]))

        winners[names[n]] = winners.get(names[n], 0) + 1
        if n == lock_idx:
            picked_locked += 1

        # Helper to compute rank logit against a mask (all 96 vs IS-valid pool)
        def _logit(arr: np.ndarray, idx: int, mask: np.ndarray) -> float:
            sub = arr[mask]
            sub = sub[np.isfinite(sub)]
            v = arr[idx]
            if not np.isfinite(v) or len(sub) < 2:
                return np.nan
            rk = int((sub <= v).sum())
            w = np.clip(rk / (len(sub) + 1), 1e-6, 1.0 - 1e-6)
            return float(np.log(w / (1.0 - w)))

        all_mask = np.ones(N, dtype=bool)
        logits_obj_all.append(_logit(sc_oo, n, all_mask))
        logits_obj_val.append(_logit(sc_oo, n, pool))
        logits_rpt_all.append(_logit(rpt_oo, n, all_mask))
        logits_rpt_val.append(_logit(rpt_oo, n, pool))
        logits_sr_all.append(_logit(sr_oo, n, all_mask))
        logits_sr_val.append(_logit(sr_oo, n, pool))

        oos_of_is_obj.append(float(sc_oo[n]))
        oos_of_is_rpt.append(float(rpt_oo[n]))
        oos_of_is_sr.append(float(sr_oo[n]))
        oos_med_obj.append(float(np.nanmedian(sc_oo[pool])))
        oos_med_rpt.append(float(np.nanmedian(rpt_oo[pool])))
        oos_med_sr.append(float(np.nanmedian(sr_oo[pool])))
        oos_loss.append(float(W_sum[ioo, n].sum() < 0))

    def _pbo(L):
        a = np.asarray(L, dtype=np.float64)
        a = a[np.isfinite(a)]
        return float((a <= 0).mean()) if len(a) else np.nan

    top_w = sorted(winners.items(), key=lambda kv: -kv[1])[:4]
    total_splits = len(oos_loss)
    return {
        "S": S, "splits_used": total_splits, "splits_skipped": skipped,
        "mean_valid_IS": float(np.mean(valid_counts)) if valid_counts else float(N),
        "PBO_native_vs_valid": _pbo(logits_obj_val),
        "PBO_native_vs_all96": _pbo(logits_obj_all),
        "PBO_Rtrade_vs_valid": _pbo(logits_rpt_val),
        "PBO_Rtrade_vs_all96": _pbo(logits_rpt_all),
        "PBO_wkSR_vs_valid": _pbo(logits_sr_val),
        "PBO_wkSR_vs_all96": _pbo(logits_sr_all),
        "OOS_score_mean": float(np.nanmean(oos_of_is_obj)),
        "OOS_score_med_pool": float(np.nanmean(oos_med_obj)),
        "OOS_Rtrade_mean": float(np.nanmean(oos_of_is_rpt)),
        "OOS_Rtrade_med_pool": float(np.nanmean(oos_med_rpt)),
        "OOS_wkSR_mean": float(np.nanmean(oos_of_is_sr)),
        "OOS_wkSR_med_pool": float(np.nanmean(oos_med_sr)),
        "P_OOS_loss": float(np.mean(oos_loss)) if oos_loss else np.nan,
        "locked_picked_pct": float(picked_locked / max(total_splits, 1) * 100),
        "top_IS_winners": "; ".join(f"{k.replace('grid|','')} ({v})" for k, v in top_w),
    }


# --------------------------------------------------------------------------- #
# Tier 2: Clean Pre-Lock Cross-Architecture Universe (cached folds only)
# --------------------------------------------------------------------------- #
def build_arch_trials(D, feat: pd.DataFrame, cfg: st.StrategyConfig, dev_end: int, say) -> dict[str, pd.DataFrame]:
    """Model families, 12 direction blends, direction labels, gate orders, touch-gate ablations, and CUSUM sampling.
    Strictly excludes all post-lock rejected variants (exec/regime/side/dirunion/gateunion/dirtop)."""
    quiet = lambda *a: None  # noqa: E731
    trials = {}

    # 1. Single model families (own touch + own direction, locked trading params)
    parts_fam = {k: mlm.load_family(D, cfg, "dev", k, quiet) for k in ("xgb", "lstm", "tabm")}
    for k, Pf in parts_fam.items():
        trials[f"family|{k}"] = ex.run(D, ex.signal_rows(Pf, cfg), feat, {}, cfg, dev_end)
    say(f"  single families (XGB/LSTM/TabM): {len(trials)}")

    # 2. All 12 blends of exp_direction_blend (XGB touch + blended direction)
    P_mod = cc.load_models(D, cfg, "dev", quiet)
    for name, (w, mode) in cc.variants().items():
        Pb = cc.blend(P_mod, w, mode, [""])
        trials[f"blend12|{name}"] = ex.run(D, ex.signal_rows(Pb, cfg), feat, {}, cfg, dev_end)
    say(f"  + 12 direction blends -> {len(trials)}")

    # 3. Direction label & gate-order variants (cached dir_ret8 / dir_tb_sign + 3class, x touch_first / dir_first)
    P_xgb = P_mod["xgb"]
    folds = Path(cfg.output_dir) / "folds"
    for lab in ("3class", "ret8", "tb_sign"):
        if lab == "3class":
            Pl = P_xgb
        else:
            frames = []
            for q, F in P_xgb.groupby("fold", sort=False):
                pu_s = [np.load(folds / f"dir_{lab}_dev_{q}_s{s}.npz")["p_up"].astype(np.float64) for s in cfg.seeds]
                n = min([len(F)] + [len(a) for a in pu_s])
                G = F.iloc[:n].copy()
                G["p_up"] = np.mean([a[:n] for a in pu_s], axis=0).astype(np.float32)
                frames.append(G)
            Pl = pd.concat(frames, ignore_index=True)
        for go in ("touch_first", "dir_first"):
            c2 = replace(cfg, direction_label=lab, gate_order=go)
            trials[f"label|{lab}_{go}"] = ex.run(D, ex.signal_rows(Pl, c2), feat, {}, c2, dev_end)
    say(f"  + 6 direction label x gate_order -> {len(trials)}")

    # 4. Touch-gate ablation (no touch filter & direction self-gate p_dtouch)
    c_no_tch = replace(cfg, touch_top=1.0)
    trials["touch_gate|no_touch_xgb"] = ex.run(D, ex.signal_rows(P_xgb, c_no_tch), feat, {}, c_no_tch, dev_end)
    P_self = parts_fam["xgb"].copy()
    P_self["p_touch"] = P_self["p_dtouch"]
    trials["touch_gate|dir_selfgate_xgb"] = ex.run(D, ex.signal_rows(P_self, cfg), feat, {}, cfg, dev_end)
    P_blend_prod = cc.blend(P_mod, {"xgb": 0.5, "lstm": 0.5}, "raw", [""])
    trials["touch_gate|no_touch_blend"] = ex.run(D, ex.signal_rows(P_blend_prod, c_no_tch), feat, {}, c_no_tch, dev_end)
    say(f"  + 3 touch-gate ablations -> {len(trials)}")

    # 5. CUSUM sampling arms (A_time_h1, B_cusum_event_h1, C_cusum_bar) from saved P_dev.pkl + locked_150
    try:
        import cusum as cs_mod
        import experiment as ce
        cb = cs_mod.build(D.d5, cs_mod.CusumSpec(), log=quiet)
        for arm_name in ("A_time_h1", "B_cusum_event_h1", "C_cusum_bar"):
            adir = ROOT / "artifacts" / "cusum_compare" / arm_name / "full"
            p_pkl = adir / "P_dev.pkl"
            c_json = adir / "config_locked_150.json"
            if not (p_pkl.exists() and c_json.exists()):
                continue
            Pa = pd.read_pickle(p_pkl)
            ca = st.load_locked(str(c_json))
            if arm_name == "A_time_h1":
                Ta = st.evaluate(D, Pa, ca, "dev")["trades"]
            elif arm_name == "B_cusum_event_h1":
                mask = np.isin(D.ds.timestamp_ns, cs_mod.event_hours(cb))
                rpd = ce._rows_per_day(D.ds.timestamp_ns[mask], cs_mod.CusumSpec())
                arm = ce.Arm(arm_name, "full", D, ca, mask, rpd, "time", ca.horizon)
                with ce.arm_patches(arm):
                    Ta = st.evaluate(D, Pa, ca, "dev")["trades"]
            else:
                DC = ce.build_cusum_data(D, ca, cb, log=quiet)
                rpd = ce._rows_per_day(DC.ds.timestamp_ns, cs_mod.CusumSpec())
                arm = ce.Arm(arm_name, "full", DC, ca, None, rpd, "bars", cb.K, seq_gap_hours=4.0)
                with ce.arm_patches(arm):
                    Ta = st.evaluate(DC, Pa, ca, "dev")["trades"]
            trials[f"sampling|{arm_name}"] = Ta
        say(f"  + 3 CUSUM sampling arms -> {len(trials)}")
    except Exception as exc:
        say(f"  (CUSUM sampling arms skipped: {exc})")

    return trials


# --------------------------------------------------------------------------- #
# Tier 3: Untouched Forward / After-Test Evaluation (2026-10-08 -> latest)
# --------------------------------------------------------------------------- #
def evaluate_forward(D, cfg: st.StrategyConfig, feat: pd.DataFrame, say) -> pd.DataFrame:
    """Evaluate locked deployed blend (raw XGB 0.5 + LSTM 0.5) on the FULL untouched post-test window
    (2026-10-08 11:00 -> latest positioning), plus dev-clean blend (z XGB+LSTM+TabM) over its available window."""
    ds = D.ds
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    recent0 = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    pos = pd.read_csv(cfg.positioning_csv, usecols=["open_time_ms", "m_ok"])
    pos_end = int(pos.open_time_ms[pos.m_ok == 1].max()) * 1_000_000
    t_all = ds.timestamp_ns.astype(np.int64)
    funding = pd.read_csv(cfg.funding_csv)

    # Deployed bundle (portable zip)
    b = st.load_bundle(str(ex.V2 / "models_final.zip"))
    new = np.flatnonzero((t_all >= recent0.value) & (t_all + ex.H_NS <= pos_end + 300_000_000_000))
    pt, pu = br.predict(b, D, new)
    Pn = pd.DataFrame({"t_ns": t_all[new], "p_touch": pt, "p_up": pu})
    Hb = b["history"][["t_ns", "p_touch", "p_up"]]
    Sn = br.signals_from(pd.concat([Hb[Hb.t_ns < recent0.value], Pn]), Pn.t_ns.to_numpy(np.int64), cfg)
    Sn = Sn[Sn.signal].copy()
    at = new[np.searchsorted(t_all[new], Sn.t_ns.to_numpy())]
    Sn["sample"], Sn["b"] = at, ds.barrier_pct[at]

    old = W[W.signal.astype(bool) & (W.t_ns < recent0.value)][["t_ns", "b", "side", "sample"]]
    rows = pd.concat([old, Sn[["t_ns", "b", "side", "sample"]]], ignore_index=True).sort_values("t_ns")
    T_all = ex.run(D, rows, feat, {}, cfg)
    T_fwd = T_all[T_all.t_ns >= recent0.value].reset_index(drop=True)
    obs_end = pd.Timestamp(int(t_all[new[-1]]) + ex.H_NS, tz="UTC")
    days = int(round((obs_end - recent0).total_seconds() / 86400))

    out_rows = []
    if len(T_fwd):
        s = st.summarize(T_fwd, st.equity_curve(T_fwd, cfg.risk_per_trade))
        fc = sv.funding_cost_R(T_fwd, funding)
        T_af = T_fwd.assign(R=T_fwd.R - fc)
        out_rows.append({
            "config": "deployed (raw XGB 0.5 + LSTM 0.5)",
            "window": f"{recent0:%Y-%m-%d} -> {obs_end:%Y-%m-%d} ({days}d)",
            "trades": s["trades"], "win_rate": s["win_rate"],
            "R_per_trade": s["R_per_trade"], "total_R": s["total_R"],
            "max_dd_R": s["max_dd_R"], "long_share": s["long_share"],
            "R_after_funding": float(T_af.R.mean()), "total_R_after_funding": float(T_af.R.sum()),
            "equity_x": s.get("equity_multiple", np.nan),
        })

    # Also report the 51-day clean-vs-deployed comparison already saved in exp_clean_after_test
    cat_f = ex.V2 / "exp_clean_after_test" / "after_test.csv"
    if cat_f.exists():
        C = pd.read_csv(cat_f).set_index("config")
        for lbl in C.index:
            r = C.loc[lbl]
            out_rows.append({
                "config": f"{lbl} (51d clean comparison)",
                "window": "2026-10-08 -> 2026-11-28 (51d)",
                "trades": int(r["trades"]), "win_rate": float(r["win"]),
                "R_per_trade": float(r["R_per_trade"]), "total_R": float(r["total_R"]),
                "max_dd_R": float(r["max_dd_R"]), "long_share": float(r["long"]),
                "R_after_funding": float(r["R_per_trade_after_funding"]),
                "total_R_after_funding": float(r["R_per_trade_after_funding"] * r["trades"]),
                "equity_x": np.nan,
            })
    return pd.DataFrame(out_rows)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    pd.set_option("display.width", 260, "display.max_columns", 40)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say)
    feat = ex.feature_table(D)
    dev_end = st._ns(cfg.dev_end)
    quiet = lambda *a: None  # noqa: E731

    locked_name = f"grid|tt{cfg.touch_top}_dt{cfg.dir_top}_{cfg.entry_mode}_mp{cfg.max_positions}_gap{cfg.min_gap_bars}"
    say(f"Locked cell: {locked_name} (min_trades_per_year={cfg.min_trades_per_year}, w_worst={cfg.select_weight_worst})")

    # ------------------------------------------------------------ Tier 1: Faithful Grid CSCV
    say("\n=== TIER 1: FAITHFUL GRID CSCV (ALL SELECTION COMPUTED STRICTLY FROM IS) ===")
    P_xgb = ex.load_P(D, replace(cfg, direction_blend={"xgb": 1.0}), "dev", quiet)
    P_blend = ex.load_P(D, cfg, "dev", quiet)

    grid_rows = []
    for grid_label, P_use, ref_trades in (
        ("Grid A: XGB-only (actual lock grid)", P_xgb, 606),
        ("Grid B: XGB 0.5 + LSTM 0.5 (deployed blend)", P_blend, 575),
    ):
        say(f"\nSimulating 96-cell grid for {grid_label} ...")
        meta, W_sum, W_cnt, tr_map = simulate_grid_matrices(D, P_use, cfg, dev_end, st.GRID)
        adj = neighbour_list(meta, st.GRID)
        verify_region_equivalence(meta, tr_map, adj, cfg, st.GRID)
        got_n = len(tr_map[locked_name])
        assert got_n == ref_trades, f"{grid_label}: expected {ref_trades} trades for locked cell, got {got_n}"
        say(f"  Verified locked cell = {got_n} trades, total R = {tr_map[locked_name].R.sum():.2f}; _region equivalence = OK")

        protocols = [
            ("1. Raw weekly-SR argmax (S=12, baseline)", 12, "raw_sr", 1),
            ("2. Faithful Region-Score (S=12, 3x26w IS pairs, >=75 tr/pair)", 12, "pairs", 75),
            ("3. Faithful Region-Score (S=12, 6x13w IS blocks, >=37 tr/blk)", 12, "blocks", 37),
            ("4. Faithful Region-Score (S=6, 3x26w IS blocks, >=75 tr/blk)", 6, "blocks", 75),
        ]
        for plabel, S, grp, mtr in protocols:
            res = faithful_grid_cscv(meta, W_sum, W_cnt, adj, S, grp, mtr, cfg.select_weight_worst, locked_name)
            grid_rows.append({"grid": grid_label, "protocol": plabel, **res})
            say(f"  [{plabel}]")
            say(f"    PBO(native vs valid)={res['PBO_native_vs_valid']:.3f} | PBO(native vs all96)={res['PBO_native_vs_all96']:.3f} | "
                f"PBO(R/tr vs valid)={res['PBO_Rtrade_vs_valid']:.3f} | PBO(wkSR vs all96)={res['PBO_wkSR_vs_all96']:.3f}")
            say(f"    OOS R/trade={res['OOS_Rtrade_mean']:.3f} (pool med {res['OOS_Rtrade_med_pool']:.3f}) | "
                f"OOS wkSR={res['OOS_wkSR_mean']:.3f} (med {res['OOS_wkSR_med_pool']:.3f}) | "
                f"P(OOS<0)={res['P_OOS_loss']:.3f} | locked picked={res['locked_picked_pct']:.1f}% | valid_IS={res['mean_valid_IS']:.1f}")
            say(f"    Top IS winners: {res['top_IS_winners']}")

    G_df = pd.DataFrame(grid_rows)
    G_df.to_csv(OUT / "grid_cscv.csv", index=False)

    # ------------------------------------------------------------ Tier 2: Clean Pre-Lock Cross-Architecture CSCV
    say("\n=== TIER 2: CLEAN PRE-LOCK CROSS-ARCHITECTURE UNIVERSE (NO POST-LOCK REJECTED VARIANTS) ===")
    arch_trials = build_arch_trials(D, feat, cfg, dev_end, say)
    Ma, infoa = ov.weekly_matrix(arch_trials, *DEV_WEEKS)
    sd = Ma.std(ddof=1)
    Ma, infoa = Ma.loc[:, sd > 0], infoa.loc[sd[sd > 0].index]
    dup = Ma.T.duplicated(keep="first").to_numpy()
    Mau, infou = Ma.loc[:, ~dup], infoa.loc[Ma.columns[~dup]].copy()
    infou["valid"] = infou.min_trades_year >= cfg.min_trades_per_year
    infou["weekly_SR"] = ov.sharpe(Mau.to_numpy())
    infou.to_csv(OUT / "arch_trials.csv")

    corr = Mau.corr().to_numpy()
    cvals = corr[np.triu_indices_from(corr, k=1)]
    n_eff = ov.effective_n(Mau.to_numpy())
    var_sr = float(np.var(infou.weekly_SR[np.isfinite(infou.weekly_SR)], ddof=1))
    say(f"\nClean architecture universe: {len(arch_trials)} simulated -> {Mau.shape[1]} unique weekly series, "
        f"N_eff={n_eff:.2f}, mean pairwise corr={cvals.mean():.3f}, Var[SR]={var_sr:.5f}")
    say(infou.groupby("family").agg(trials=("trades", "size"), valid=("valid", "sum"),
                                    min_SR=("weekly_SR", "min"), max_SR=("weekly_SR", "max"),
                                    best_R=("R_per_trade", "max")).round(3).to_string())

    arch_cscv_rows = []
    for sub, cols in (
        ("all pre-lock arch trials", list(Mau.columns)),
        ("valid pre-lock (>=150 tr/yr)", list(Mau.columns[infou.valid.to_numpy()])),
        ("non-blend arch only (families+labels+gate+cusum)", [c for c in Mau.columns if not c.startswith("blend12|")]),
    ):
        r = ov.cscv(Mau[cols].to_numpy(), 12)
        arch_cscv_rows.append({"subset": sub, **{k: r[k] for k in (
            "trials", "PBO", "IS_best_SR_mean", "OOS_of_IS_best_SR_mean", "OOS_median_trial_SR", "P_OOS_loss")}})
    A_df = pd.DataFrame(arch_cscv_rows)
    A_df.to_csv(OUT / "arch_cscv.csv", index=False)
    say("\n== Clean Pre-Lock Architecture CSCV (S=12, raw weekly-SR selection)")
    say(A_df.round(3).to_string(index=False))

    # DSR of clean vs deployed in the clean architecture universe
    say("\n== DSR on dev within Clean Architecture Universe")
    for lbl, col in (("dev-leading clean blend", "blend12|z | XGB + LSTM + TabM (1/3)"),
                     ("deployed blend", "blend12|raw | XGB 0.50 + LSTM 0.50")):
        if col in Ma.columns:
            r = Ma[col].to_numpy()
            dt = ov.dsr_table(r, var_sr, {"N_eff": n_eff, f"N_unique ({Mau.shape[1]})": Mau.shape[1], "250": 250, "500": 500, "1000": 1000})
            say(f"-- {lbl} (dev weekly SR={dt.SR_hat.iloc[0]:.3f}, ann SR={dt.SR_hat.iloc[0]*sqrt(52):.2f}):")
            say(dt.round(4).to_string(index=False))

    # ------------------------------------------------------------ Tier 3: Untouched Forward Evaluation
    say("\n=== TIER 3: UNTOUCHED FORWARD / AFTER-TEST EVALUATION (BEYOND PBO) ===")
    F_df = evaluate_forward(D, cfg, feat, say)
    F_df.to_csv(OUT / "forward_summary.csv", index=False)
    say(F_df.round(3).to_string(index=False))

    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    say(f"\n-> Saved clean PBO audit to {OUT}")


if __name__ == "__main__":
    main()

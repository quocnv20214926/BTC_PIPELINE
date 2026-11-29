"""Thử nghiệm cách thực thi lệnh (không đổi tín hiệu, không train lại) cho touch_direction_h1_v2.

Ý tưởng A - short khớp market khi biến động cao: lệnh (short, hoặc cả hai chiều để đối chứng) có sigma_ratio thuộc top
  X% của 90 ngày trước đó -> vào market ở open nến kế tiếp (phí taker) thay vì limit pullback. X in {20, 33, 50, 100}%.
Ý tưởng B - giữ lâu hơn khi xu hướng mạnh: lệnh có side * trend_5d_z >= ngưỡng -> giữ tối đa 18h / 24h (thay 9h),
  TP 1b / 1.5b / 2b, SL giữ 1b. Ngưỡng in {1.0, 1.5}.
A+B: ghép biến thể chọn được của A và của B.

Quy trình (thiết kế duyệt 2026-11-29):
  1. Chọn trên dev 2022-2024: điểm = 0.5 * TB R/lệnh theo năm + 0.5 * năm kém (như lock_config), >= 150 lệnh / năm.
     Chỉ nhận biến thể "cải tiến tốt": R/lệnh TB 5 seed cao hơn gốc VÀ seed tệ nhất không thấp hơn seed tệ nhất của gốc.
  2. Walk-forward lồng theo năm: chọn trên 2022 -> xem 2023; chọn trên 2022-2023 -> xem 2024.
  3. Khoá biến thể, chạy MỘT lần trên test 2025 -> 2026-10-08 (walk-forward) và 2026-10-08 -> hết dữ liệu (bundle live).
Dự báo walk-forward đọc thẳng từ cache artifacts/1h_strategy_v2/folds (dev_*, test_* = XGBoost; lstm_* = LSTM; gộp hướng
0.5 / 0.5 như walk_forward_blend). Script KHÔNG train và KHÔNG ghi cache. Tự kiểm: gốc phải tái lập dev/trades.csv và
backtest_trades.csv.

Chạy từ gốc BTC_PIPELINE:
    python model_training/exp_exec_variants.py --check-only    # chỉ kiểm tái lập (vài giây)
    python model_training/exp_exec_variants.py
Kết quả: artifacts/1h_strategy_v2/exp_exec_variants/{report.txt, dev_grid.csv, nested.csv, test.csv}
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

V2 = ROOT / "artifacts" / "1h_strategy_v2"
OUT = V2 / "exp_exec_variants"
H_NS = 3_600_000_000_000
VOL_DAYS = 90
DEV_YEARS = (2022, 2023, 2024)


# --------------------------------------------------------------------------- dự báo từ cache
def load_P(D, cfg, phase: str, log=print) -> pd.DataFrame:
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
            raise SystemExit(f"{phase} {q}: cache dài hơn cửa sổ ({n} > {len(win)}) - dữ liệu lịch sử đã đổi?")
        if n < len(win):
            log(f"  {phase} {q}: cache có {n}/{len(win)} giờ đầu của cửa sổ (dữ liệu mới hơn lúc train) -> chỉ dùng {n} giờ")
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


# --------------------------------------------------------------------------- biến thể
def feature_table(D) -> pd.DataFrame:
    """sigma_ratio, ngưỡng phân vị 90 ngày trước (chỉ quá khứ), trend_5d_z cho mọi mẫu (index = sample)."""
    names = list(D.ds.names)
    t = pd.to_datetime(D.ds.timestamp_ns, utc=True)
    sr = pd.Series(D.ds.x[:, names.index("sigma_ratio")].astype(np.float64), index=t)
    F = pd.DataFrame({"sigma_ratio": sr.to_numpy(), "trend_5d_z": D.ds.x[:, names.index("trend_5d_z")].astype(np.float64)})
    past = sr.shift(1).rolling(f"{VOL_DAYS}D", min_periods=30 * 24)
    for top in (0.2, 0.33, 0.5):
        F[f"sr_q{top}"] = past.quantile(1 - top).to_numpy()
    return F


def variants() -> dict[str, dict]:
    V = {"gốc": {}}
    for scope in ("short", "both"):
        for top in (0.2, 0.33, 0.5, 1.0):
            V[f"A_{scope}_top{int(top * 100)}"] = {"A": (scope, top)}
    for thr in (1.0, 1.5):
        for hold in (18, 24):
            for tp in (1.0, 1.5, 2.0):
                V[f"B_z{thr}_h{hold}_tp{tp}"] = {"B": (thr, hold, tp)}
    return V


def exec_plan(rows: pd.DataFrame, feat: pd.DataFrame, var: dict, cfg) -> list[tuple]:
    """Mỗi lệnh -> (entry_mode, max_hold_hours, tp_mult)."""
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


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        lines.append(s)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    cfg = st.load_locked(str(V2 / "config_locked.json"))
    D = st.build(cfg, log=say)
    feat = feature_table(D)
    dev_end = st._ns(cfg.dev_end)
    P_dev = load_P(D, cfg, "dev", say)
    P_test = load_P(D, cfg, "test", say)
    seeds = [f"_s{s}" for s in cfg.seeds]

    # ---------------- kiểm tra tái lập
    T0 = run(D, signal_rows(P_dev, cfg), feat, {}, cfg, dev_end)
    ref_dev = pd.read_csv(V2 / "dev" / "trades.csv")
    say(f"Kiểm tra dev: gốc {len(T0)} lệnh, tổng R {T0.R.sum():.2f} | dev/trades.csv {len(ref_dev)} lệnh, "
        f"tổng R {ref_dev.R.sum():.2f}")
    W = pd.read_csv(V2 / "walkforward_signals.csv")
    start_recent = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    rows_t = signal_rows(P_test, cfg)
    rows_t = rows_t[rows_t.t_ns < start_recent.value]
    Wi = W.set_index("t_ns")
    Pt = P_test[P_test.is_test & (P_test.t_ns < start_recent.value)]
    say(f"Kiểm tra test: max |Δp_touch| {np.nanmax(np.abs(Pt.p_touch.to_numpy() - Wi.reindex(Pt.t_ns).p_touch.to_numpy())):.1e}, "
        f"max |Δp_up| {np.nanmax(np.abs(Pt.p_up.to_numpy() - Wi.reindex(Pt.t_ns).p_up.to_numpy())):.1e} so với "
        f"walkforward_signals; tín hiệu {len(rows_t)} (walk-forward {int(W.signal.sum())})")
    Tt0 = run(D, rows_t, feat, {}, cfg)
    ref_t = pd.read_csv(V2 / "backtest_trades.csv")
    say(f"Kiểm tra test: gốc {len(Tt0)} lệnh, tổng R {Tt0.R.sum():.2f} | backtest_trades.csv {len(ref_t)} lệnh, "
        f"tổng R {ref_t.R.sum():.2f}")
    if a.check_only:
        (OUT / "report_check.txt").write_text("\n".join(lines), encoding="utf-8")
        return

    # ---------------- dev: lưới biến thể, ensemble + 5 seed
    rows_dev = {"ens": signal_rows(P_dev, cfg), **{s: signal_rows(P_dev, cfg, s) for s in seeds}}
    V = variants()
    grid = []
    for name, var in V.items():
        T = run(D, rows_dev["ens"], feat, var, cfg, dev_end)
        r = {"variant": name, "trades": len(T), "R_per_trade": float(T.R.mean()), "total_R": float(T.R.sum()),
             "win": float((T.R > 0).mean()), "maker": float(T.maker.mean()), "long": float((T.side > 0).mean()),
             **year_R(T, DEV_YEARS)}
        r["score"], r["valid"] = score(r, DEV_YEARS, cfg.select_weight_worst, cfg.min_trades_per_year)
        sr = [float(run(D, rows_dev[s], feat, var, cfg, dev_end).R.mean()) for s in seeds]
        r["seed_mean"], r["seed_min"], r["seed_std"] = float(np.mean(sr)), float(np.min(sr)), float(np.std(sr, ddof=1))
        grid.append(r)
        print(f"  {name}: điểm {r['score']:+.4f}, R/lệnh {r['R_per_trade']:+.4f}, seed TB {r['seed_mean']:+.4f} "
              f"/ tệ nhất {r['seed_min']:+.4f}")
    G = pd.DataFrame(grid)
    base = G.iloc[0]
    G["good"] = G.valid & (G.seed_mean > base.seed_mean) & (G.seed_min >= base.seed_min) & (G.variant != "gốc")
    picks = {}
    for idea in ("A", "B"):
        C = G[G.variant.str.startswith(idea + "_") & G.good]
        picks[idea] = C.sort_values("score", ascending=False).variant.iloc[0] if len(C) else None
    if picks["A"] and picks["B"]:
        var = {**V[picks["A"]], **V[picks["B"]]}
        V["A+B"] = var
        T = run(D, rows_dev["ens"], feat, var, cfg, dev_end)
        r = {"variant": "A+B", "trades": len(T), "R_per_trade": float(T.R.mean()), "total_R": float(T.R.sum()),
             "win": float((T.R > 0).mean()), "maker": float(T.maker.mean()), "long": float((T.side > 0).mean()),
             **year_R(T, DEV_YEARS)}
        r["score"], r["valid"] = score(r, DEV_YEARS, cfg.select_weight_worst, cfg.min_trades_per_year)
        sr = [float(run(D, rows_dev[s], feat, var, cfg, dev_end).R.mean()) for s in seeds]
        r["seed_mean"], r["seed_min"], r["seed_std"] = float(np.mean(sr)), float(np.min(sr)), float(np.std(sr, ddof=1))
        r["good"] = bool(r["valid"] and r["seed_mean"] > base.seed_mean and r["seed_min"] >= base.seed_min)
        G = pd.concat([G, pd.DataFrame([r])], ignore_index=True)
        picks["A+B"] = "A+B" if r["good"] else None
    G.to_csv(OUT / "dev_grid.csv", index=False)
    say(f"\n== Dev 2022-2024 ({len(G)} biến thể; 'good' = hợp lệ, seed TB > gốc, seed tệ nhất >= gốc)")
    say(G.round(4).to_string(index=False))
    say(f"\nChọn: A = {picks['A']}, B = {picks['B']}, A+B = {picks.get('A+B')}")

    # ---------------- walk-forward lồng theo năm
    nest = []
    for idea in ("A", "B"):
        C = G[G.variant.str.startswith(idea + "_")]
        for sel_years, ev in (((2022,), 2023), ((2022, 2023), 2024)):
            sc = [score(r, sel_years, cfg.select_weight_worst, cfg.min_trades_per_year) for r in C.to_dict("records")]
            ok = [i for i, (s, v) in enumerate(sc) if v]
            if not ok:
                continue
            i = max(ok, key=lambda k: sc[k][0])
            pick = C.iloc[i]
            nest.append({"idea": idea, "chọn trên": "-".join(map(str, sel_years)), "biến thể": pick.variant,
                         "năm kiểm": ev, "R/lệnh biến thể": pick[f"R_{ev}"], "R/lệnh gốc": base[f"R_{ev}"],
                         "chênh": pick[f"R_{ev}"] - base[f"R_{ev}"]})
    N = pd.DataFrame(nest)
    N.to_csv(OUT / "nested.csv", index=False)
    say("\n== Walk-forward lồng theo năm (chọn trên năm trước, xem năm sau)")
    say(N.round(4).to_string(index=False) if len(N) else "(không có)")

    # ---------------- test: chạy MỘT lần cho gốc và các biến thể đã khoá
    final = ["gốc"] + [v for v in (picks["A"], picks["B"], picks.get("A+B")) if v]
    sys.path.insert(0, str(ROOT / "model_training"))
    import backtest_recent as br
    b = st.load_bundle(str(V2 / "models_final.joblib"))
    pos = pd.read_csv(cfg.positioning_csv, usecols=["open_time_ms", "m_ok"])
    pos_end = int(pos.open_time_ms[pos.m_ok == 1].max()) * 1_000_000
    t_all = D.ds.timestamp_ns.astype(np.int64)
    new = np.flatnonzero((t_all >= start_recent.value) & (t_all + H_NS <= pos_end + 300_000_000_000))
    pt, pu = br.predict(b, D, new)
    Pn = pd.DataFrame({"t_ns": t_all[new], "p_touch": pt, "p_up": pu})
    Hb = b["history"][["t_ns", "p_touch", "p_up"]]
    Sn = br.signals_from(pd.concat([Hb[Hb.t_ns < start_recent.value], Pn]), Pn.t_ns.to_numpy(np.int64), cfg)
    Sn = Sn[Sn.signal].copy()
    Sn["sample"], Sn["b"] = new[np.searchsorted(t_all[new], Sn.t_ns.to_numpy())], D.ds.barrier_pct[
        new[np.searchsorted(t_all[new], Sn.t_ns.to_numpy())]]
    rows_all = pd.concat([rows_t[["t_ns", "b", "side", "sample"]], Sn[["t_ns", "b", "side", "sample"]]], ignore_index=True)
    res = []
    for name in final:
        T = run(D, rows_all, feat, V[name], cfg)
        for per, m in (("2025 -> 2026-10-08", T.t_ns < start_recent.value), ("2026-10-08 -> hết", T.t_ns >= start_recent.value),
                       ("cả hai", np.ones(len(T), bool))):
            X = T[m].reset_index(drop=True)
            s = st.summarize(X, st.equity_curve(X, cfg.risk_per_trade)) if len(X) else {"trades": 0}
            res.append({"variant": name, "giai đoạn": per, "lệnh": s.get("trades"), "thắng": s.get("win_rate"),
                        "R/lệnh": s.get("R_per_trade"), "tổng R": s.get("total_R"), "sụt giảm R": s.get("max_dd_R"),
                        "vốn x": s.get("equity_multiple"), "long": s.get("long_share")})
    TS = pd.DataFrame(res)
    TS.to_csv(OUT / "test.csv", index=False)
    say("\n== Test (chạy một lần với biến thể đã khoá)")
    say(TS.round(3).to_string(index=False))
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

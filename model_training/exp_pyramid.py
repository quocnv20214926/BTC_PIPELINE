"""Thử luật "chỉ vào thêm lệnh khi các lệnh đang mở có tổng lãi > 0" cho touch_direction_h1_v2 (yêu cầu 2026-11-29).

Luật:
  - Không có lệnh mở -> vào bình thường.
  - Có lệnh mở -> chỉ vào thêm nếu tổng lãi / lỗ chưa chốt (R, theo close nến 5m cuối cùng trước giờ quyết định) của
    các lệnh ĐÃ KHỚP > 0. Lệnh limit đang chờ khớp không có lãi / lỗ; nếu chỉ có lệnh chờ thì không vào thêm.
  - Giữ nguyên: tối đa 5 lệnh mở, cách nhau >= 1 giờ, cách vào / thoát lệnh (TP = SL = b, tối đa 9h, limit pullback).
Mốc so sánh: gốc (select_trades) và "tối đa 1 lệnh" (tham khảo, không chọn).
Tín hiệu: cache walk-forward (dev, test) như exp_exec_variants.py; từ 2026-10-08 dùng bundle live như backtest_recent.py.

Chạy từ gốc BTC_PIPELINE:
    python model_training/exp_pyramid.py --check-only
    python model_training/exp_pyramid.py
Kết quả: artifacts/1h_strategy_v2/exp_pyramid/{report.txt, results.csv}
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import exp_exec_variants as ev  # noqa: E402
import strategy_h1 as st  # noqa: E402

V2 = ROOT / "artifacts" / "1h_strategy_v2"
OUT = V2 / "exp_pyramid"
H_NS = 3_600_000_000_000
DEV_YEARS = (2022, 2023, 2024)


def select_rule(S: pd.DataFrame, cfg, c5_t: np.ndarray, c5_close: np.ndarray, rule: str) -> np.ndarray:
    """rule: 'base' (= st.select_trades), 'profit' (chỉ thêm khi tổng lãi > 0), 'max1'."""
    t = S.t_ns.to_numpy(np.int64)
    dec = t + H_NS
    ent, ex = S.entry_ns.to_numpy(np.int64), S.exit_ns.to_numpy(np.int64)
    side, epx, slp = S.side.to_numpy(float), S.entry.to_numpy(float), S.sl_pct.to_numpy(float)
    cap = 1 if rule == "max1" else cfg.max_positions
    gap = cfg.min_gap_bars * H_NS
    keep = np.zeros(len(S), bool)
    opens, last = [], -(2**62)
    for k in range(len(S)):
        opens = [j for j in opens if ex[j] >= t[k]]
        if len(opens) >= cap or t[k] - last < gap:
            continue
        if rule == "profit" and opens:
            i = np.searchsorted(c5_t, dec[k]) - 1                    # nến 5m cuối cùng mở trước giờ quyết định
            mark_t = c5_t[i] + 300_000_000_000                        # close của nến đó có lúc mark_t
            filled = [j for j in opens if ent[j] < mark_t]
            if not filled:
                continue
            mark = c5_close[i]
            ur = sum(side[j] * np.log(mark / epx[j]) / slp[j] for j in filled)
            if not ur > 0:
                continue
        keep[k] = True
        opens.append(k)
        last = t[k]
    return keep


def summary(cfg, T: pd.DataFrame) -> dict:
    if T.empty:
        return {"trades": 0}
    s = st.summarize(T, st.equity_curve(T, cfg.risk_per_trade))
    return {k: s.get(k) for k in ("trades", "win_rate", "R_per_trade", "total_R", "max_dd_R", "equity_multiple",
                                  "max_dd_pct", "negative_quarters", "long_share")}


def run(D, rows, cfg, rule, c5, end_ns=None) -> pd.DataFrame:
    S = st.simulate(D, rows, cfg, end_ns)
    return st.trades_table(S[select_rule(S, cfg, *c5, rule)].reset_index(drop=True))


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
    c5 = (pd.to_datetime(D.d5["timestamp"], utc=True).dt.tz_convert(None).astype("datetime64[ns]").astype("int64")
          .to_numpy(), D.d5["close"].to_numpy(float))
    dev_end = st._ns(cfg.dev_end)
    P_dev = ev.load_P(D, cfg, "dev", say)
    P_test = ev.load_P(D, cfg, "test", say)
    W = pd.read_csv(V2 / "walkforward_signals.csv")
    start_recent = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)

    # ---------------- kiểm tra: rule 'base' phải khớp select_trades / file gốc
    rows_dev = ev.signal_rows(P_dev, cfg)
    T0 = run(D, rows_dev, cfg, "base", c5, dev_end)
    say(f"Kiểm tra dev: gốc {len(T0)} lệnh, tổng R {T0.R.sum():.2f} (dev/trades.csv: 571 lệnh, 119.69R)")
    rows_t = ev.signal_rows(P_test, cfg)
    rows_t = rows_t[rows_t.t_ns < start_recent.value]
    Tt = run(D, rows_t, cfg, "base", c5)
    say(f"Kiểm tra test: gốc {len(Tt)} lệnh, tổng R {Tt.R.sum():.2f} (backtest_trades.csv: 376 lệnh, 80.45R)")
    S = st.simulate(D, rows_t, cfg)
    same = bool((select_rule(S, cfg, *c5, "base") == st.select_trades(S, cfg.max_positions, cfg.min_gap_bars)).all())
    say(f"Kiểm tra luật 'base' = st.select_trades: {same}")
    if a.check_only:
        return

    # ---------------- tín hiệu giai đoạn mới từ bundle (như backtest_recent)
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
    Sn["b"] = D.ds.barrier_pct[new[np.searchsorted(t_all[new], Sn.t_ns.to_numpy())]]
    rows_all = pd.concat([rows_t[["t_ns", "b", "side"]], Sn[["t_ns", "b", "side"]]], ignore_index=True)

    res = []
    seeds = [f"_s{s}" for s in cfg.seeds]
    for rule, label in (("base", "gốc (tối đa 5)"), ("profit", "chỉ thêm khi đang lãi"), ("max1", "tối đa 1 lệnh (tham khảo)")):
        T = run(D, rows_dev, cfg, rule, c5, dev_end)
        yr = pd.to_datetime(T.t_ns, utc=True).dt.year
        r = {"luật": label, "giai đoạn": "dev 2022-2024", **summary(cfg, T)}
        for y in DEV_YEARS:
            r[f"R/lệnh {y}"] = float(T.R[yr == y].mean())
            r[f"lệnh {y}"] = int((yr == y).sum())
        sr = [float(run(D, ev.signal_rows(P_dev, cfg, s), cfg, rule, c5, dev_end).R.mean()) for s in seeds]
        r["seed TB"], r["seed tệ nhất"] = float(np.mean(sr)), float(np.min(sr))
        res.append(r)
        Ta = run(D, rows_all, cfg, rule, c5)
        for per, m in (("test 2025 -> 2026-10-08", Ta.t_ns < start_recent.value),
                       ("mới 2026-10-08 -> hết", Ta.t_ns >= start_recent.value), ("test + mới", np.ones(len(Ta), bool))):
            res.append({"luật": label, "giai đoạn": per, **summary(cfg, Ta[m].reset_index(drop=True))})
    R = pd.DataFrame(res)
    R.to_csv(OUT / "results.csv", index=False)
    cols = ["luật", "giai đoạn", "trades", "win_rate", "R_per_trade", "total_R", "max_dd_R", "equity_multiple", "max_dd_pct",
            "negative_quarters", "seed TB", "seed tệ nhất", "R/lệnh 2022", "R/lệnh 2023", "R/lệnh 2024", "lệnh 2022",
            "lệnh 2023", "lệnh 2024"]
    for per in R["giai đoạn"].unique():
        X = R[R["giai đoạn"] == per]
        say(f"\n== {per}")
        say(X[[c for c in cols if c in X and X[c].notna().any()]].round(3).to_string(index=False))
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

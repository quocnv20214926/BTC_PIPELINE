"""Backtest mô hình đang chạy live (bundle) trên dữ liệu mới sau walk-forward, không train lại, không sửa bundle.

Cách làm giống hệt live (pipeline/strategy_live.py, predict_live):
  1. Dựng feature từ dữ liệu lịch sử mới nhất (st.build).
  2. Dự báo p_touch, p_up cho các giờ từ --start bằng CHÍNH các model trong bundle; chỉ lấy giờ đã có đủ dữ liệu vị thế.
  3. Ngưỡng trượt (touch 14 ngày, hướng 90 ngày) tính trên lịch sử dự báo trong bundle nối với dự báo mới.
  4. Mô phỏng mọi tín hiệu bằng st.simulate trên nến 5m (TP / SL / tối đa 9h / limit pullback như cấu hình khoá),
     chọn lệnh bằng st.select_trades (tối đa 5 lệnh mở); tín hiệu walk-forward trước --start được nối vào để biên
     giữa hai giai đoạn được xử lý đúng.
Kiểm tra tự động: (a) dự báo của bundle trên tối đa 30 ngày trước --start (chỉ trong quý của bundle) so với walkforward_signals.csv; (b) tín hiệu tính
lại theo cách này trên 7 ngày đó so với cột signal của walk-forward; (c) dự báo mới so với lịch sử dự báo đã lưu trong bundle.

Chạy từ gốc BTC_PIPELINE (sau collect_historical.py và collect_positioning.py):
    python model_training/backtest_recent.py
    python model_training/backtest_recent.py --start 2026-10-08T11:00
Kết quả: artifacts/1h_strategy_v2/recent/{signals.csv, trades.csv, report.txt}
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

import modelv2 as mv2  # noqa: E402
import nn_models  # noqa: E402
import strategy_h1 as st  # noqa: E402

V2 = ROOT / "artifacts" / "1h_strategy_v2"
H_NS = 3_600_000_000_000
CHECK_DAYS = 30


def predict(b: dict, D, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Giống refresh_bundle.extend: trung bình các seed; hướng = 0.5 * XGB + 0.5 * LSTM (theo direction_blend)."""
    ds = D.ds
    blend = b.get("direction_blend") or {"xgb": 1.0}
    pt = np.mean([mv2.predict_touch(m["touch"], ds.x[idx]) for m in b["models"]], axis=0)
    pus = []
    for m in b["models"]:
        d = blend.get("xgb", 0.0) * (st.direction_score(*m["direction"], D.xd[idx]) - 0.5)
        for k, w in blend.items():
            if k != "xgb":
                d = d + w * (nn_models.scores(nn_models.predict_model(m["nn"][k], D.xd, ds.timestamp_ns, idx))[0] - 0.5)
        pus.append(0.5 + d)
    return pt, np.mean(pus, axis=0)


def signals_from(H: pd.DataFrame, out_t: np.ndarray, cfg) -> pd.DataFrame:
    """H: t_ns, p_touch, p_up (sắp theo thời gian, gồm cả lịch sử). Tín hiệu cho các giờ out_t, chỉ nhìn quá khứ."""
    H = H.drop_duplicates("t_ns", keep="last").sort_values("t_ns").reset_index(drop=True)
    pos = np.searchsorted(H.t_ns.to_numpy(np.int64), out_t)
    TT, TL, TS = st.rolling_thresholds(H.t_ns.to_numpy(), H.p_touch.to_numpy(), H.p_up.to_numpy(), pos, cfg,
                                       [cfg.touch_top], [cfg.dir_top])
    R = H.iloc[pos][["t_ns", "p_touch", "p_up"]].reset_index(drop=True)
    d = R.p_up.to_numpy() - 0.5
    R["thr_touch"], R["thr_long"], R["thr_short"] = TT[:, 0, 0], TL[:, 0, 0], TS[:, 0, 0]
    with np.errstate(invalid="ignore"):
        R["signal"] = (R.p_touch.to_numpy() >= R.thr_touch.to_numpy()) & st._side_mask(d, R.thr_long.to_numpy(),
                                                                                         R.thr_short.to_numpy())
    R["side"] = np.where(d > 0, 1, -1)
    return R


def window_stats(T: pd.DataFrame, days: int) -> pd.DataFrame:
    """Tổng R / số lệnh / tỉ lệ thắng của mọi cửa sổ `days` ngày (bước 1 ngày) trong backtest để làm mốc so sánh."""
    t = pd.to_datetime(T.signal_time, utc=True)
    out = []
    for a in pd.date_range(t.min().floor("D"), t.max().floor("D") - pd.Timedelta(days=days), freq="1D"):
        w = (t >= a) & (t < a + pd.Timedelta(days=days))
        if w.any():
            out.append((T.R[w].sum(), int(w.sum()), (T.R[w] > 0).mean()))
    return pd.DataFrame(out, columns=["total_R", "trades", "win_rate"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(V2 / "models_final.joblib"))
    ap.add_argument("--start", default=None, help="giờ UTC đầu tiên (mặc định: ngay sau walkforward_signals.csv)")
    a = ap.parse_args()
    os.chdir(ROOT)
    out = V2 / "recent"
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s)
        lines.append(s)

    b = st.load_bundle(a.bundle)
    cfg = b["config"]
    W = pd.read_csv(V2 / "walkforward_signals.csv")
    start = pd.Timestamp(a.start, tz="UTC") if a.start else pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    D = st.build(cfg, log=say)
    ds = D.ds
    if list(ds.names) != b["touch_names"] or list(D.dir_names) != b["dir_names"]:
        raise SystemExit("feature khác bundle")
    pos = pd.read_csv(cfg.positioning_csv, usecols=["open_time_ms", "m_ok"])
    pos_end = int(pos.open_time_ms[pos.m_ok == 1].max()) * 1_000_000
    t_all = ds.timestamp_ns.astype(np.int64)
    ok_pos = t_all + H_NS <= pos_end + 300_000_000_000
    new = np.flatnonzero((t_all >= start.value) & ok_pos)
    q0 = pd.Period(b["trained_quarter"], "Q").start_time.tz_localize("UTC").value     # walk-forward dùng model khác ở quý trước
    c0 = max(start.value - CHECK_DAYS * 24 * H_NS, q0)
    chk = np.flatnonzero((t_all >= c0) & (t_all < start.value) & ok_pos)
    say(f"Bundle {Path(a.bundle).name}: train cho {b['trained_quarter']}, lịch sử dự báo tới "
        f"{pd.to_datetime(b['data_end_ns'], utc=True):%Y-%m-%d %H:%M}")
    say(f"Giai đoạn mới: {pd.to_datetime(t_all[new[0]], utc=True):%Y-%m-%d %H:%M} -> "
        f"{pd.to_datetime(t_all[new[-1]], utc=True):%Y-%m-%d %H:%M} ({len(new)} giờ); vị thế có tới "
        f"{pd.to_datetime(pos_end, utc=True):%Y-%m-%d %H:%M}")

    pt, pu = predict(b, D, np.r_[chk, new])
    P = pd.DataFrame({"t_ns": t_all[np.r_[chk, new]], "p_touch": pt, "p_up": pu,
                      "b": ds.barrier_pct[np.r_[chk, new]], "close": ds.close[np.r_[chk, new]]})

    # (a) dự báo trên 7 ngày trước start so với walk-forward
    Wi = W.set_index("t_ns")
    c = P[P.t_ns < start.value]
    if len(c):
        dpt = np.nanmax(np.abs(c.p_touch.to_numpy() - Wi.reindex(c.t_ns).p_touch.to_numpy()))
        dpu = np.nanmax(np.abs(c.p_up.to_numpy() - Wi.reindex(c.t_ns).p_up.to_numpy()))
        say(f"Kiểm tra (a) {len(c)} giờ trước start: max |Δp_touch| = {dpt:.2e}, max |Δp_up| = {dpu:.2e} so với walk-forward")

    # (c) dự báo mới so với lịch sử dự báo đã lưu trong bundle (refresh_bundle, cùng model)
    Hbi = b["history"].set_index("t_ns")
    nb = P[(P.t_ns >= start.value) & P.t_ns.isin(Hbi.index)]
    if len(nb):
        say(f"Kiểm tra (c) {len(nb)} giờ có trong lịch sử bundle: max |Δp_touch| = "
            f"{np.nanmax(np.abs(nb.p_touch.to_numpy() - Hbi.loc[nb.t_ns, 'p_touch'].to_numpy())):.2e}, max |Δp_up| = "
            f"{np.nanmax(np.abs(nb.p_up.to_numpy() - Hbi.loc[nb.t_ns, 'p_up'].to_numpy())):.2e}")

    # lịch sử cho ngưỡng: lịch sử của bundle (như live) trước start + dự báo mới
    Hb = b["history"][["t_ns", "p_touch", "p_up"]]
    H = pd.concat([Hb[Hb.t_ns < start.value], P[P.t_ns >= start.value][["t_ns", "p_touch", "p_up"]]], ignore_index=True)
    S_new = signals_from(H, P.t_ns[P.t_ns >= start.value].to_numpy(np.int64), cfg)
    S_new = S_new.merge(P[["t_ns", "b", "close"]], on="t_ns", how="left")

    # (b) cùng cách tính tín hiệu trên 7 ngày trước start so với walk-forward
    Hc = Hb[Hb.t_ns < c0]
    Hc = pd.concat([Hc, P[P.t_ns < start.value][["t_ns", "p_touch", "p_up"]]], ignore_index=True)
    if len(c):
        Sc = signals_from(Hc, c.t_ns.to_numpy(np.int64), cfg)
        wsig = Wi.reindex(Sc.t_ns).signal.astype(bool).to_numpy()
        say(f"Kiểm tra (b) tín hiệu {len(c)} giờ trước start (cùng quý): trùng {np.mean(Sc.signal.to_numpy() == wsig):.1%} số giờ; "
            f"tín hiệu walk-forward {int(wsig.sum())}, tính lại {int(Sc.signal.sum())}")
    S_new["timestamp"] = pd.to_datetime(S_new.t_ns, utc=True)
    S_new.to_csv(out / "signals.csv", index=False)

    # mô phỏng: tín hiệu walk-forward cũ + tín hiệu mới, rồi chọn lệnh một lượt
    old = W[W.signal.astype(bool) & (W.t_ns < start.value)][["t_ns", "b", "side"]]
    rows = pd.concat([old, S_new[S_new.signal][["t_ns", "b", "side"]]], ignore_index=True).sort_values("t_ns")
    S = st.simulate(D, rows, cfg)
    keep = st.select_trades(S, cfg.max_positions, cfg.min_gap_bars)
    T_all = st.trades_table(S[keep])
    T = T_all[T_all.t_ns >= start.value].reset_index(drop=True)
    T.to_csv(out / "trades.csv", index=False)
    say(f"\nTín hiệu mới: {int(S_new.signal.sum())} / {len(S_new)} giờ "
        f"({S_new.signal.mean():.1%}; walk-forward 2025-2026: {W.signal.mean():.1%}); lệnh vào: {len(T)}")
    if T.empty:
        (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
        return
    s = st.summarize(T, st.equity_curve(T, cfg.risk_per_trade))
    say(f"Lệnh: {s['trades']}, thắng {s['win_rate']:.1%}, R/lệnh {s['R_per_trade']:+.3f}, tổng R {s['total_R']:+.2f}, "
        f"sụt giảm tối đa {s['max_dd_R']:.2f}R, vốn x{s.get('equity_multiple', float('nan')):.3f} "
        f"(rủi ro {cfg.risk_per_trade:.0%}/lệnh), long {s['long_share']:.0%}, hết giờ {s['timeout_share']:.0%}")
    T["month"] = T.signal_time.dt.strftime("%Y-%m")
    T["week"] = T.signal_time.dt.tz_convert(None).dt.to_period("W").astype(str)
    say("\nTheo tháng:\n" + T.groupby("month").agg(lệnh=("R", "size"), thắng=("R", lambda r: (r > 0).mean()),
                                                     tổng_R=("R", "sum")).round(3).to_string())
    say("\nTheo tuần:\n" + T.groupby("week").agg(lệnh=("R", "size"), thắng=("R", lambda r: (r > 0).mean()),
                                                    tổng_R=("R", "sum")).round(3).to_string())
    say("\nKết quả lệnh:\n" + T.result.value_counts().to_string())
    say("\nTheo chiều:\n" + T.groupby("side_name").agg(lệnh=("R", "size"), thắng=("R", lambda r: (r > 0).mean()),
                                                      R_lệnh=("R", "mean"), tổng_R=("R", "sum")).round(3).to_string())
    c5 = D.d5.set_index("timestamp").close
    seg = c5[(c5.index >= start) & (c5.index <= T.exit_time.max())]
    say(f"\nBối cảnh BTC trong giai đoạn: {seg.iloc[0]:,.0f} -> {seg.iloc[-1]:,.0f} ({seg.iloc[-1] / seg.iloc[0] - 1:+.1%}), "
        f"cao nhất {seg.max():,.0f}, thấp nhất {seg.min():,.0f}; b trung bình {T.b.mean() * 100:.2f}% "
        f"(backtest {pd.read_csv(V2 / 'backtest_trades.csv').b.mean() * 100:.2f}%)")

    # so với backtest 2025-2026: phân vị của giai đoạn mới trong mọi cửa sổ cùng độ dài
    ref = pd.read_csv(V2 / "backtest_trades.csv")
    days = max(1, int(np.ceil((T.signal_time.max() - start).total_seconds() / 86400)))
    Ws = window_stats(ref, days)
    pct = lambda col, v: float((Ws[col] <= v).mean() * 100)  # noqa: E731
    say(f"\nSo với backtest 2025-2026 ({len(ref)} lệnh, R/lệnh {ref.R.mean():+.3f}, thắng {(ref.R > 0).mean():.1%}), "
        f"mọi cửa sổ {days} ngày:")
    say(f"  tổng R: trung vị {Ws.total_R.median():+.2f}, 5–95% [{Ws.total_R.quantile(.05):+.2f}, "
        f"{Ws.total_R.quantile(.95):+.2f}] -> giai đoạn mới {s['total_R']:+.2f} (phân vị {pct('total_R', s['total_R']):.0f})")
    say(f"  số lệnh: trung vị {Ws.trades.median():.0f}, 5–95% [{Ws.trades.quantile(.05):.0f}, {Ws.trades.quantile(.95):.0f}]"
        f" -> {s['trades']} (phân vị {pct('trades', s['trades']):.0f})")
    say(f"  tỉ lệ thắng: trung vị {Ws.win_rate.median():.1%}, 5–95% [{Ws.win_rate.quantile(.05):.1%}, "
        f"{Ws.win_rate.quantile(.95):.1%}] -> {s['win_rate']:.1%} (phân vị {pct('win_rate', s['win_rate']):.0f})")
    (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()

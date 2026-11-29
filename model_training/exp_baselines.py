"""Baseline so sánh cho Chương 4: cùng executor (rolling_thresholds + simulate + select_trades), chỉ thay điểm số.
Nhóm 0 Random (đúng giờ tín hiệu thật, phía tung đồng xu, 100 seed) | 1 Momentum | 2 Mean-reversion | 3 Positioning/Flow
| 4 Logistic Regression walk-forward (thay p_up, giữ touch ML) | 5 Buy & Hold BTC.
Mode A: touch ML + hướng theo luật (bảng chính). Mode B: touch theo luật (sigma_ratio / rvol) + hướng theo luật.
Danh sách luật cố định trước, chạy hết trên dev 2022-2024 và test 2025 -> 2026-10-08, báo cáo tất cả;
luật 'đại diện' mỗi nhóm chọn theo R/lệnh trên DEV. Bootstrap theo khối ngày (7 ngày, 10.000 lần), cặp (ML - baseline).
    python model_training/exp_baselines.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))
import strategy_h1 as st
import exp_exec_variants as ex

OUT = ex.V2 / "exp_baselines"
N_RANDOM, BLOCK, N_BOOT = 100, 7, 10_000

# (nhóm, tên, feature direction, dấu)
RULES = [
    ("1.Momentum", "ret_12", "d_ret_12", +1), ("1.Momentum", "ret_24", "d_ret_24", +1), ("1.Momentum", "ret_6", "d_ret_6", +1),
    ("2.MeanRev", "-ret_6", "d_ret_6", -1), ("2.MeanRev", "-ret_24", "d_ret_24", -1), ("2.MeanRev", "-close_loc", "d_close_loc", -1),
    ("3.Flow", "top_minus_crowd", "p_top_minus_crowd", +1), ("3.Flow", "-acct_ls_z7d", "p_acct_ls_z7d", -1),
    ("3.Flow", "taker_6", "d_taker_6", +1), ("3.Flow", "-funding_z", "d_funding_z", -1),
]
TOUCH_RULES = [("sigma_ratio", "sigma_ratio"), ("rvol", "rvol")]


def squash(x: np.ndarray, scale: float) -> np.ndarray:
    """Điểm luật -> (0.01, 0.99) đơn điệu, NaN -> 0.5 (trung tính, không qua cổng)."""
    x = np.nan_to_num(np.asarray(x, np.float64), nan=0.0)
    return 0.5 + 0.49 * np.tanh(x / (3.0 * scale))


def with_scores(P: pd.DataFrame, p_up=None, p_touch=None) -> pd.DataFrame:
    Q = P.copy()
    if p_up is not None:
        Q["p_up"] = p_up
    if p_touch is not None:
        Q["p_touch"] = p_touch
    return Q


def sig_rows(P, cfg, cut):
    return cut(ex.signal_rows(P, cfg))


def lr_scores(D, cfg, P, phase, say) -> np.ndarray:
    """Logistic Regression walk-forward: cùng fold/purging như XGB, 37 feature direction, chỉ nến có chạm (1 vs 2)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    y = st.direction_labels(D.ds, "3class")
    out = np.full(len(P), np.nan)
    for q in st.quarters(cfg, phase, D):
        sp = st.fold_split(D, q, cfg)
        tr = sp["train"][np.isin(y[sp["train"]], (1, 2))]
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, penalty="l2", max_iter=2000))
        m.fit(D.xd[tr], (y[tr] == 1).astype(int))
        sel = (P.fold == str(q)).to_numpy()
        out[sel] = m.predict_proba(D.xd[P["sample"].to_numpy()[sel]])[:, 1]
        say(f"  LR {phase} {q}: train touched {len(tr)}")
    return out


def daily_R(T: pd.DataFrame, days: pd.DatetimeIndex) -> np.ndarray:
    if not len(T):
        return np.zeros(len(days))
    d = pd.to_datetime(T.exit_ns, utc=True).dt.floor("D").dt.tz_localize(None)
    s = pd.Series(T.R.to_numpy(), index=d).groupby(level=0).sum().reindex(days, fill_value=0.0)
    return s.to_numpy()


def boot(Tm, Tb, rng) -> dict:
    lo = min(pd.to_datetime(T.exit_ns, utc=True).min() for T in (Tm, Tb) if len(T)).floor("D").tz_localize(None)
    hi = max(pd.to_datetime(T.exit_ns, utc=True).max() for T in (Tm, Tb) if len(T)).floor("D").tz_localize(None)
    days = pd.date_range(lo, hi, freq="D")
    d = daily_R(Tm, days) - daily_R(Tb, days)
    N = len(d); k = int(np.ceil(N / BLOCK))
    starts = rng.integers(0, N - BLOCK + 1, size=(N_BOOT, k))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(N_BOOT, -1)[:, :N]
    tot = d[idx].sum(axis=1)
    return {"dR_total": float(d.sum()), "ci_lo": float(np.percentile(tot, 2.5)), "ci_hi": float(np.percentile(tot, 97.5)),
            "P_ml_gt": float((tot > 0).mean())}


def metrics(T, risk) -> dict:
    if not len(T):
        return {"trades": 0}
    s = st.summarize(T, st.equity_curve(T, risk))
    return {"trades": s["trades"], "R/lệnh": s["R_per_trade"], "tổng R": s["total_R"], "DD_R": s["max_dd_R"],
            "R/DD": s["total_R"] / s["max_dd_R"] if s["max_dd_R"] > 0 else np.nan, "vốn x": s["equity_multiple"],
            "DD%": s["max_dd_pct"], "quý âm": f"{s['negative_quarters']}/{s['quarters']}", **ex.year_R(T, (2022, 2023, 2024, 2025, 2026))}


def buy_hold(t0, t1) -> dict:
    df = pd.read_csv(ROOT / "historical_data" / "BTCUSDT_5m_all.csv", usecols=["open_time_ms", "close"])
    t = pd.to_datetime(df.open_time_ms, unit="ms", utc=True)
    c = df.close.to_numpy(float)[(t >= t0) & (t < t1)]
    mult = c[-1] / c[0]
    dd = float(((np.maximum.accumulate(c) - c) / np.maximum.accumulate(c)).max())
    return {"vốn x": mult, "DD%": dd * 100, "lãi/DD": (mult - 1) / dd}


def main():
    os.chdir(ROOT); OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); lines.append(s)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say); feat = ex.feature_table(D)
    dev_end = st._ns(cfg.dev_end)
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    sr = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    cutT = lambda R: R[R.t_ns < sr.value]
    ident = lambda R: R
    phases = {"dev": (ex.load_P(D, cfg, "dev", say), ident, dev_end), "test": (ex.load_P(D, cfg, "test", say), cutT, None)}
    risk = cfg.risk_per_trade
    dn, tn = list(D.dir_names), list(D.ds.names)
    run = lambda P_rows, ph: ex.run(D, P_rows, feat, {}, cfg, phases[ph][2])

    # điểm luật trên toàn bộ mẫu (thang đo chỉ đổi giá trị, không đổi thứ hạng)
    dscore = {}
    for g, nm, f, sg in RULES:
        x = sg * D.xd[:, dn.index(f)].astype(np.float64)
        dscore[(g, nm)] = (x, float(np.nanstd(x)) or 1.0)
    tscore = {}
    for nm, f in TOUCH_RULES:
        x = D.ds.x[:, tn.index(f)].astype(np.float64)
        tscore[nm] = (x, float(np.nanstd(x)) or 1.0)

    rows_ml, res, Ts = {}, [], {}
    for ph, (P, cut, _) in phases.items():
        T = run(sig_rows(P, cfg, cut), ph); Ts[(ph, "ML")] = T
        m = metrics(T, risk); say(f"[{ph}] ML gốc: {m['trades']} lệnh, {m['tổng R']:.2f}R, R/lệnh {m['R/lệnh']:.3f}")
        res.append({"phase": ph, "mode": "ML", "group": "ML", "rule": "ML gốc", **m})
        # nhóm 0: random trên đúng giờ tín hiệu thật
        base = sig_rows(P, cfg, cut); rng = np.random.default_rng(12345)
        rr = []
        for i in range(N_RANDOM):
            R = base.copy(); R["side"] = rng.choice([-1, 1], size=len(R))
            rr.append(metrics(run(R, ph), risk))
        RD = pd.DataFrame(rr)
        pct = float((RD["R/lệnh"] < m["R/lệnh"]).mean() * 100)
        say(f"[{ph}] Random (100 seed, {len(base)} tín hiệu): R/lệnh TB {RD['R/lệnh'].mean():.3f}, 5-95% "
            f"[{RD['R/lệnh'].quantile(.05):.3f}, {RD['R/lệnh'].quantile(.95):.3f}]; tổng R TB {RD['tổng R'].mean():.1f} "
            f"[{RD['tổng R'].quantile(.05):.1f}, {RD['tổng R'].quantile(.95):.1f}]; ML cao hơn {pct:.0f}% số seed; "
            f"DD_R TB {RD['DD_R'].mean():.1f}")
        RD.to_csv(OUT / f"random_{ph}.csv", index=False)
        res.append({"phase": ph, "mode": "A", "group": "0.Random", "rule": "mean 100 seed",
                    **{k: RD[k].mean() for k in ("trades", "R/lệnh", "tổng R", "DD_R", "R/DD", "vốn x", "DD%")}})
        # nhóm 4: LR
        lr = lr_scores(D, cfg, P, ph, say)
        T = run(sig_rows(with_scores(P, p_up=lr), cfg, cut), ph); Ts[(ph, "A", "4.LogReg", "LR")] = T
        res.append({"phase": ph, "mode": "A", "group": "4.LogReg", "rule": "LR C=1", **metrics(T, risk)})
        # nhóm 1-3, mode A và B
        for g, nm, _, _ in RULES:
            x, s = dscore[(g, nm)]
            pu = squash(x[P["sample"].to_numpy()], s)
            T = run(sig_rows(with_scores(P, p_up=pu), cfg, cut), ph); Ts[(ph, "A", g, nm)] = T
            res.append({"phase": ph, "mode": "A", "group": g, "rule": nm, **metrics(T, risk)})
            for tn_, (tx, ts) in tscore.items():
                pt = squash(tx[P["sample"].to_numpy()], ts)
                T = run(sig_rows(with_scores(P, p_up=pu, p_touch=pt), cfg, cut), ph); Ts[(ph, "B", g, f"{nm}|{tn_}")] = T
                res.append({"phase": ph, "mode": "B", "group": g, "rule": f"{nm}|touch={tn_}", **metrics(T, risk)})
    R = pd.DataFrame(res); R.to_csv(OUT / "all_results.csv", index=False)

    # đại diện mỗi nhóm: chọn theo R/lệnh trên DEV (mode A)
    dev = R[(R.phase == "dev") & (R["mode"] == "A") & R.group.str[0].isin(list("1234"))]
    pick = dev.loc[dev.groupby("group")["R/lệnh"].idxmax()][["group", "rule"]]
    say("\nĐại diện mỗi nhóm (chọn theo R/lệnh trên dev, mode A):\n" + pick.to_string(index=False))
    cols = ["group", "rule", "trades", "R/lệnh", "tổng R", "DD_R", "R/DD", "vốn x", "DD%", "quý âm"]
    for ph in ("dev", "test"):
        say(f"\n== {ph.upper()} — MODE A (touch ML + hướng theo luật), tất cả luật")
        say(R[(R.phase == ph) & (R["mode"].isin(["ML", "A"]))][cols].round(3).to_string(index=False))
        say(f"\n== {ph.upper()} — MODE B (touch luật + hướng luật)")
        say(R[(R.phase == ph) & (R["mode"] == "B")][cols].round(3).to_string(index=False))
        say(f"\n== {ph.upper()} — R theo năm (mode A)")
        yc = ["group", "rule"] + [f"R_{y}" for y in (2022, 2023, 2024, 2025, 2026)]
        say(R[(R.phase == ph) & (R["mode"].isin(["ML", "A"]))][yc].round(3).to_string(index=False))

    # bootstrap cặp theo khối ngày
    rng = np.random.default_rng(777); bt = []
    for ph in ("dev", "test"):
        Tm = Ts[(ph, "ML")]
        for key, T in Ts.items():
            if key[0] != ph or len(key) == 2:
                continue
            bt.append({"phase": ph, "mode": key[1], "group": key[2], "rule": key[3], **boot(Tm, T, rng)})
    B = pd.DataFrame(bt); B.to_csv(OUT / "bootstrap.csv", index=False)
    sel = B.merge(pick, on=["group", "rule"]).query("mode == 'A'")
    for ph in ("dev", "test"):
        say(f"\n== {ph.upper()} bootstrap (ML - baseline, tổng R, khối {BLOCK} ngày, {N_BOOT} lần) — đại diện mỗi nhóm")
        say(sel[sel.phase == ph][["group", "rule", "dR_total", "ci_lo", "ci_hi", "P_ml_gt"]].round(3).to_string(index=False))
        say(f"\n== {ph.upper()} bootstrap — tất cả mode A")
        say(B[(B.phase == ph) & (B["mode"] == "A")][["group", "rule", "dR_total", "ci_lo", "ci_hi", "P_ml_gt"]].round(3).to_string(index=False))
        say(f"\n== {ph.upper()} bootstrap — tất cả mode B")
        say(B[(B.phase == ph) & (B["mode"] == "B")][["group", "rule", "dR_total", "ci_lo", "ci_hi", "P_ml_gt"]].round(3).to_string(index=False))

    # nhóm 5: Buy & Hold
    t_dev0, t_test0 = pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")
    say("\n== Buy & Hold BTC (100% vốn, không đòn bẩy) vs chiến lược (rủi ro 1%/lệnh)")
    for ph, a, b in (("dev", t_dev0, t_test0), ("test", t_test0, sr)):
        bh = buy_hold(a, b); m = metrics(Ts[(ph, "ML")], risk)
        say(f"[{ph}] B&H {a.date()} -> {b.date()}: vốn x{bh['vốn x']:.3f}, DD {bh['DD%']:.1f}%, (lãi)/DD {bh['lãi/DD']:.2f} | "
            f"ML: vốn x{m['vốn x']:.3f}, DD {m['DD%']:.1f}%, (lãi)/DD {(m['vốn x']-1)/(m['DD%']/100):.2f}")
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Giới hạn số lệnh XGBoost H1 theo nhận định 7 ngày của LLM, rồi backtest lại.

Luật (theo yêu cầu): mỗi tín hiệu XGBoost lúc t dùng nhận định LLM của ngày floor(t) (ra lúc 00:00 UTC hôm đó).
  - LLM cùng chiều (hoặc 'unclear' với --unclear normal): tối đa 5 lệnh mở như cũ.
  - LLM ngược chiều (up mà tín hiệu short, down mà tín hiệu long): lệnh này chỉ được vào khi đang có < 1 lệnh mở.
  - --unclear cap: 'unclear' cũng bị giới hạn như ngược chiều.
So với: không lọc (5 lệnh), lọc bằng nhãn thật (oracle, trần trên), và 1000 lần lọc giả (placebo: xáo nhận định LLM
giữa các tuần trong giai đoạn, giữ nguyên tỉ lệ up/down/unclear và độ dài chuỗi trong tuần).

Chạy từ gốc BTC_PIPELINE:
    python llm_branch/llm/gate.py --arm E1 --split test
    python llm_branch/llm/gate.py --arm E1 --split dev --unclear cap
Mọi tín hiệu được mô phỏng bằng đúng hàm strategy_h1.simulate của touch_direction_h1_v2 (cấu hình khoá trong
artifacts/1h_strategy_v2/config_locked.json); không lọc thì phải khớp backtest_trades.csv (script tự kiểm).
Kết quả: historical_data/llm/eval/<model>/gate_<arm>_<split>_<unclear>.{csv,txt}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import data  # noqa: E402
import evaluate  # noqa: E402

V2 = data.ROOT / "artifacts" / "1h_strategy_v2"
NS_H = 3600 * 10**9


def disagree(regime: np.ndarray, side: np.ndarray, unclear: str = "normal") -> np.ndarray:
    r = np.asarray(regime, object)
    d = ((r == "up") & (side < 0)) | ((r == "down") & (side > 0))
    return d | (r == "unclear") if unclear == "cap" else d


def select_gated(t_ns: np.ndarray, exit_ns: np.ndarray, caps: np.ndarray, min_gap_ns: int) -> np.ndarray:
    """Như strategy_h1.select_trades nhưng trần số lệnh mở riêng cho từng tín hiệu (caps[k])."""
    keep = np.zeros(len(t_ns), bool)
    opens, last = [], -(2**62)
    for k in range(len(t_ns)):
        opens = [x for x in opens if x >= t_ns[k]]
        if len(opens) >= caps[k] or t_ns[k] - last < min_gap_ns:
            continue
        keep[k] = True
        opens.append(int(exit_ns[k]))
        last = int(t_ns[k])
    return keep


def week_permute(reg: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Xáo các tuần (giữ nguyên chuỗi nhận định trong mỗi tuần) rồi trải lại lên các ngày."""
    wk = evaluate.week_blocks(reg.index)
    uw = list(dict.fromkeys(wk))
    blocks = [reg.to_numpy(object)[wk == w] for w in uw]
    order = rng.permutation(len(blocks))
    flat = np.concatenate([blocks[i] for i in order])
    return pd.Series(flat[:len(reg)], index=reg.index)


def _load_strategy():
    sys.path.insert(0, str(data.ROOT / "model_training"))
    import modelv2 as mv2
    import strategy_h1 as st
    return st, mv2


def simulate_all(st, mv2, cfg, start: str = "2024-10-01") -> pd.DataFrame:
    W = pd.read_csv(V2 / "walkforward_signals.csv")
    rows = W[W.signal.astype(bool)].copy()
    c5 = pd.read_csv(data.ROOT / cfg.csv_5m)
    d5 = mv2.prepare_candles(c5, 5)
    d5 = d5[d5["timestamp"] >= pd.Timestamp(start, tz="UTC")].reset_index(drop=True)
    return st.simulate(SimpleNamespace(d5=d5), rows, cfg)


def summary(st, cfg, S: pd.DataFrame, keep: np.ndarray) -> dict:
    T = st.trades_table(S[keep])
    if T.empty:
        return {"trades": 0}
    s = st.summarize(T, st.equity_curve(T, cfg.risk_per_trade))
    return {k: s.get(k) for k in ("trades", "win_rate", "R_per_trade", "total_R", "max_dd_R", "equity_multiple",
                                  "max_dd_pct", "negative_quarters", "long_share")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="E1")
    ap.add_argument("--split", default="test", choices=["dev", "test", "leak"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--unclear", default="normal", choices=["normal", "cap"])
    ap.add_argument("--cap", type=int, default=1, help="trần số lệnh khi LLM ngược chiều")
    ap.add_argument("--n-placebo", type=int, default=1000)
    a = ap.parse_args()
    m = a.model or config.model()
    st, mv2 = _load_strategy()
    cfg = st.load_locked(str(V2 / "config_locked.json"))
    S = simulate_all(st, mv2, cfg)
    gap = cfg.min_gap_bars * 60 * 60 * 10**9
    base_all = st.select_trades(S, cfg.max_positions, cfg.min_gap_bars)
    ref = pd.read_csv(V2 / "backtest_trades.csv")
    got = set(pd.to_datetime(S.t_ns[base_all], utc=True))
    want = set(pd.to_datetime(ref.signal_time, utc=True))
    print(f"Kiểm tra mô phỏng: {len(got & want)}/{len(want)} lệnh khớp backtest_trades.csv "
          f"(thừa {len(got - want)}, thiếu {len(want - got)})")

    runs = evaluate.load_runs(m)
    if a.arm not in runs:
        raise SystemExit(f"Chưa có {a.arm} cho {m}; chạy run_llm.py trước.")
    R = runs[a.arm]
    R = R[[config.split_of(d, m) == a.split for d in R.index]]
    dec_day = pd.to_datetime(S.t_ns + NS_H, utc=True).dt.floor("D")
    inwin = dec_day.isin(R.index).to_numpy()
    if not inwin.any():
        raise SystemExit("Không có tín hiệu XGBoost nào trong các ngày đã có nhận định LLM.")
    Sw = S[inwin].reset_index(drop=True)
    dd = dec_day[inwin].reset_index(drop=True)
    t, ex, side = Sw.t_ns.to_numpy(np.int64), Sw.exit_ns.to_numpy(np.int64), Sw.side.to_numpy()
    full = np.full(len(Sw), cfg.max_positions)

    def caps_for(reg_by_day: pd.Series) -> np.ndarray:
        reg = reg_by_day.reindex(dd).to_numpy(object)
        return np.where(disagree(reg, side, a.unclear), a.cap, cfg.max_positions)

    L = data.make_labels(data.daily_close(data.load_5m_close()))
    variants = {"không lọc (tối đa 5)": full,
                f"LLM {a.arm}": caps_for(R.pred),
                "oracle (nhãn thật)": caps_for(L.label.reindex(R.index).fillna("unclear"))}
    rows = []
    for name, caps in variants.items():
        keep = select_gated(t, ex, caps, gap)
        rows.append({"variant": name, "signals": len(Sw), "capped_signals": int((caps < cfg.max_positions).sum()),
                     **summary(st, cfg, Sw, keep)})
    rng = np.random.default_rng(0)
    P = []
    for _ in range(a.n_placebo):
        keep = select_gated(t, ex, caps_for(week_permute(R.pred, rng)), gap)
        T = Sw[keep].sort_values("exit_ns")
        cum = np.r_[0, np.cumsum(T.R.to_numpy())]
        P.append((T.R.sum(), (np.maximum.accumulate(cum) - cum).max(), len(T)))
    P = np.asarray(P)
    g = rows[1]
    lines = [f"Model {m}, nhánh {a.arm}, giai đoạn {a.split} ({R.index.min():%Y-%m-%d} -> {R.index.max():%Y-%m-%d}); "
             f"tín hiệu trong giai đoạn: {len(Sw)}; ngược chiều -> tối đa {a.cap} lệnh; unclear: {a.unclear}",
             pd.DataFrame(rows).round(3).to_string(index=False),
             f"\nPlacebo ({a.n_placebo} lần xáo nhận định theo tuần):",
             f"  tổng R: TB {P[:, 0].mean():.1f}, 95% [{np.quantile(P[:, 0], .025):.1f}, {np.quantile(P[:, 0], .975):.1f}]; "
             f"P(placebo >= LLM) = {(1 + (P[:, 0] >= g.get('total_R', np.nan)).sum()) / (1 + len(P)):.3f}",
             f"  sụt giảm tối đa (R): TB {P[:, 1].mean():.1f}; P(placebo <= LLM) = "
             f"{(1 + (P[:, 1] <= g.get('max_dd_R', np.nan)).sum()) / (1 + len(P)):.3f}",
             f"  số lệnh: TB {P[:, 2].mean():.0f}"]
    out = evaluate.EVAL / m
    out.mkdir(parents=True, exist_ok=True)
    stem = f"gate_{a.arm}_{a.split}_{a.unclear}"
    pd.DataFrame(rows).to_csv(out / f"{stem}.csv", index=False)
    rep = "\n".join(lines)
    (out / f"{stem}.txt").write_text(rep, encoding="utf-8")
    print(rep)
    print(f"-> {out / stem}.txt")


if __name__ == "__main__":
    main()

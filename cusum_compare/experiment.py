"""So sánh cách lấy mẫu / gán nhãn: nến H1 (production) với CUSUM, cùng model và cùng quy trình.

Ba nhánh, chạy qua CHÍNH các hàm của model_training/strategy_h1.py (walk-forward, train, hiệu chỉnh, ngưỡng trượt,
lưới chọn tham số, khoá config, mô phỏng lệnh). Code ở đây chỉ thay dữ liệu đầu vào và vài điểm nối (xem arm_patches):
  A_time_h1        Production: mỗi giờ 1 mẫu, nhãn 3 lớp chạm ±b trong 8 nến H1, giữ lệnh <= 9h. Mốc so sánh.
  B_cusum_event_h1 Nến H1 và feature như A, nhưng chỉ giữ các giờ có sự kiện CUSUM (cùng bộ lọc với C) để train, tính
                   ngưỡng và giao dịch. Nhãn tại mẫu giữ nguyên (8h). -> đo riêng tác dụng của việc LỌC MẪU bằng CUSUM.
  C_cusum_bar      CUSUM bar (~24 bar/ngày như H1). Feature (cùng code) tính trên CUSUM bar, nhãn 3 lớp chạm ±b trong K
                   bar tới (K ~ 8h), giữ lệnh tới khi đóng bar thứ K+1 (giống 8 -> 9 nến của A).
A -> B đổi cách lấy mẫu; B -> C đổi đơn vị bar (feature + nhãn + giữ lệnh theo bar). So C với A là câu hỏi chính,
B cho biết phần khác biệt đến từ đâu.

Giữ GIỐNG HỆT giữa các nhánh: dữ liệu và giai đoạn, quý walk-forward, cách chia train / dừng sớm / hiệu chỉnh, model và
siêu tham số (touch XGBoost, Direction gộp XGBoost + LSTM), seed, trọng số thời gian, cửa sổ ngưỡng trượt theo NGÀY
(touch 14, Direction 90), lưới tham số, điểm chọn trên dev 2022-2024, số lệnh / năm tối thiểu, phí, luật vào lệnh,
TP = SL = 1b, danh mục (tối đa lệnh, khoảng cách tối thiểu theo GIỜ), rủi ro 1% / lệnh.
Không có tham số nào của CUSUM được chọn bằng kết quả giao dịch: ngưỡng hiệu chỉnh bằng mật độ bar trên dữ liệu trước
2021-07 (xem cusum.py), K suy ra từ thời lượng bar.

Dùng (từ thư mục gốc BTC_PIPELINE, xem cusum_compare/run_compare.ipynb):
    import experiment as ex
    arms = ex.build_arms(mode="full")             # "fast" = Direction chỉ XGBoost (chạy nhanh để thử)
    for a in arms.values(): ex.run_arm(a)
    C = ex.compare("full", level=150)
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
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
LEVELS = (150, 300)                      # số lệnh / năm tối thiểu khi chọn trên dev: 150 = production, 300 = quy tắc chung
ARM_DESC = {
    "A_time_h1": "H1, mọi giờ, nhãn 8 nến H1, giữ <= 9h (production)",
    "B_cusum_event_h1": "H1, chỉ giờ có sự kiện CUSUM, nhãn 8 nến H1, giữ <= 9h",
    "C_cusum_bar": "CUSUM bar, nhãn K bar, giữ tới hết bar K+1",
}
_ORIG = {"fold_split": st.fold_split, "BPD": st.BPD, "simulate": st.simulate, "H_NS": nn_models.H_NS,
         "gap_flags": mv2.gap_flags}


# --------------------------------------------------------------------------- #
# Nhánh thí nghiệm
# --------------------------------------------------------------------------- #
@dataclass
class Arm:
    name: str
    mode: str                    # full | fast
    D: st.Data
    cfg: st.StrategyConfig       # chưa khoá (tham số giao dịch chọn trên dev trong run_arm)
    mask: np.ndarray | None      # B: hàng (mẫu) được dùng; None = mọi hàng
    rows_per_day: float          # mật độ mẫu: cỡ tối thiểu của cửa sổ ngưỡng trượt = thr_min_frac * ngày * mật độ
    hold: str                    # time (giữ <= max_hold_hours) | bars (giữ tới hết bar K+1)
    K: int
    seq_gap_hours: float = 1.0   # LSTM: chuỗi seq_len hàng phải nằm trong (seq_len - 1) * giá trị này (giờ)
    info: dict = field(default_factory=dict)

    @property
    def out(self) -> Path:
        return Path(self.cfg.output_dir) / self.mode


def base_config(name: str, mode: str) -> st.StrategyConfig:
    """Config production (mọi trường model giống hệt bundle live), bỏ khoá, thư mục ra riêng cho nhánh."""
    d = json.loads(Path(PROD_LOCKED).read_text(encoding="utf-8"))["config"]
    cfg = st.config_from_dict(d)
    cfg = replace(cfg, output_dir=f"{OUT_ROOT}/{name}", locked_from="")
    if mode == "fast":
        cfg = replace(cfg, direction_blend={})
    elif mode != "full":
        raise ValueError("mode: full | fast")
    return cfg


def _copy_prod_folds(cfg: st.StrategyConfig, log=print) -> None:
    """Nhánh A dùng lại cache fold của production (khoá cache kiểm tra dữ liệu + config, sai thì tự train lại)."""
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
        log(f"A: chép {n} file cache fold production -> {dst}")


def _rows_per_day(ts_ns: np.ndarray, spec: cs.CusumSpec) -> float:
    a, b = cs._ns(spec.calib_start), cs._ns(spec.calib_end)
    t = ts_ns[(ts_ns >= a) & (ts_ns < b)]
    return float(len(t) / ((t.max() - t.min()) / cs.NS_DAY)) if len(t) > 1 else 24.0


@contextmanager
def _gap_column():
    """modelv2.gap_flags đọc cột gap_flag (CUSUM bar) thay vì kiểm tra bước thời gian cố định."""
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
    """Data của nhánh C: feature (cùng code production) + nhãn trên CUSUM bar."""
    t0 = time.time()
    bars = cb.bars.drop(columns=["open_time", "close_time", "n5", "first5", "last5"]).copy()
    bars = mv2.attach_funding(bars, pd.read_csv(cfg.funding_csv), st.BAR_MIN)
    with _gap_column():
        ds, X, names = st.build_features(bars, pd.read_csv(cfg.positioning_csv), cfg)
    log(f"C: {len(bars):,} CUSUM bar, {len(ds.decision_idx):,} mẫu, touch {ds.x.shape[1]} feature, "
        f"direction {X.shape[1]} feature, {time.time() - t0:.0f}s")
    D = st.Data(cfg=cfg, df=bars, d5=D_time.d5, ds=ds, xd=X, dir_names=names)
    D.bar_last5 = cb.bars["last5"].to_numpy(np.int64)      # chỉ số nến 5m cuối của mỗi bar (để giữ lệnh theo bar)
    return D


def build_arms(mode: str = "full", spec: cs.CusumSpec | None = None, arms=ARMS, log=print) -> dict:
    """Dựng dữ liệu cho các nhánh. Chạy với thư mục làm việc = gốc BTC_PIPELINE (như train_strategy_h1.ipynb)."""
    if not Path(PROD_LOCKED).exists():
        raise RuntimeError(f"không thấy {PROD_LOCKED}: hãy os.chdir về thư mục gốc BTC_PIPELINE")
    spec = cs.CusumSpec() if spec is None else spec
    cfgA = base_config("A_time_h1", mode)
    D_time = st.build(cfgA, log=log)
    if len(D_time.d5) and not np.array_equal(D_time.d5.index.to_numpy(), np.arange(len(D_time.d5))):
        raise RuntimeError("d5 phải có chỉ số 0..n-1")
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
        log(f"B: giữ {mask.sum():,} / {len(mask):,} giờ ({mask.mean():.1%}), {rpd:.1f} mẫu / ngày")
    if "C_cusum_bar" in arms:
        cfg = replace(base_config("C_cusum_bar", mode), horizon_hours=cb.K, max_hold_hours=cb.K + 1)
        DC = build_cusum_data(D_time, cfg, cb, log)
        rpd = _rows_per_day(DC.ds.timestamp_ns, spec)
        out["C_cusum_bar"] = Arm("C_cusum_bar", mode, DC, cfg, None, rpd, "bars", cb.K, seq_gap_hours=4.0,
                                 info={"cusum": cb.calib})
        log(f"C: {rpd:.1f} mẫu / ngày, nhãn K = {cb.K} bar, LSTM cho phép {cfg_seq(out['C_cusum_bar'])}")
    for a in out.values():
        a.info["cusum_bars"] = cb
    return out


def cfg_seq(a: Arm) -> str:
    L = nn_models.LSTMParams().seq_len
    return f"chuỗi {L} bar trong <= {(L - 1) * a.seq_gap_hours:.0f}h"


# --------------------------------------------------------------------------- #
# Điểm nối vào strategy_h1 (chỉ trong lúc chạy 1 nhánh)
# --------------------------------------------------------------------------- #
def _masked_fold_split(mask: np.ndarray):
    orig = _ORIG["fold_split"]

    def fold_split(D, q, cfg, test_end_ns=None):
        sp = orig(D, q, cfg, test_end_ns)
        for k in ("train", "es", "cal", "test", "window"):
            sp[k] = sp[k][mask[sp[k]]]
        if min(len(sp["train"]), len(sp["es"]), len(sp["cal"]), len(sp["test"])) == 0:
            raise ValueError(f"{q}: thiếu mẫu sau khi lọc CUSUM")
        return sp
    return fold_split


@njit(cache=True)
def _simulate_var(o, h, l, c, start, side, b, tp_mult, sl_mult, maxb, mode, pb_mult, pb_bars, fill_bp, end_idx):
    """Bản sao strategy_h1._simulate, chỉ khác: thời gian giữ tối đa maxb[j] (nến 5m) riêng từng lệnh."""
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
    """Giữ tới khi đóng bar thứ K+1 sau bar tín hiệu (biết ngay lúc bar đó đóng, không nhìn tương lai)."""
    t = D.ds.decision_idx[S["sample"].to_numpy(np.int64)]
    j = t + K + 1
    last = D.bar_last5
    n5 = len(D.d5)
    end5 = np.where(j < len(last), last[np.minimum(j, len(last) - 1)], n5 - 1)
    return np.maximum(end5 - start + 1, 1).astype(np.int64)


def simulate_var(D, rows: pd.DataFrame, cfg, end_ns: int | None = None, hold_fn=hold_bars_time) -> pd.DataFrame:
    """Như strategy_h1.simulate (từng dòng giống hệt), thời gian giữ lấy từ hold_fn."""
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
    """Các điểm nối duy nhất khác production, chỉ có hiệu lực trong khối with:
    - B: mọi fold chỉ giữ hàng có sự kiện CUSUM (train, dừng sớm, hiệu chỉnh, cửa sổ dự báo / ngưỡng, test);
    - cỡ tối thiểu cửa sổ ngưỡng trượt theo mật độ mẫu của nhánh (A: 24 / ngày như production);
    - C: giữ lệnh theo bar; LSTM nhận chuỗi bar dài theo thời gian hơn 1h / bar."""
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
# Chạy 1 nhánh: dev -> chọn -> khoá -> test (đúng trình tự của train_strategy_h1.ipynb)
# --------------------------------------------------------------------------- #
TRADE_COLS = ["t_ns", "entry_ns", "exit_ns", "side", "b", "sl_pct", "p_touch", "p_up", "maker", "kind", "R_gross", "R",
              "fold", "sample"]


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _seed_trades(D, P, cfg, phase) -> dict:
    """{seed | 'ens': lệnh} cùng tham số đã khoá."""
    seeds = [c[len("p_touch_s"):] for c in P.columns if c.startswith("p_touch_s")]
    out = {}
    for s in seeds + ["ens"]:
        T = st.evaluate(D, P, cfg, phase, suffix="" if s == "ens" else f"_s{s}")["trades"]
        out[s] = T[[c for c in TRADE_COLS if c in T]].reset_index(drop=True)
    return out


def test_grid(D, P, cfg, grid=None) -> pd.DataFrame:
    """THAM KHẢO (không dùng để chọn): mọi ô lưới trên test -> đường R/lệnh theo số lệnh / năm."""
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
                                    "min_gap_bars": gp, "lệnh": len(T), "lệnh/năm": len(T) / span_y,
                                    "R/lệnh": float(T.R.mean()) if len(T) else np.nan, **st._year_stats(T, years)})
    return pd.DataFrame(out)


def run_arm(arm: Arm, levels=LEVELS, frozen: bool = False, log=print) -> dict:
    """Walk-forward dev, chọn + khoá tham số giao dịch trên dev cho từng mức lệnh / năm, walk-forward test, đánh giá.
    Như production: chọn tham số trên dự báo dev của Direction XGBoost, đánh giá bằng Direction gộp (mode full).
    Kết quả ghi ở artifacts/cusum_compare/<nhánh>/<mode>/."""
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
                log(f"{arm.name}: không ô nào đạt >= {lvl} lệnh / năm trên dev")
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
        any_cfg = next(iter(locked.values()))           # mọi mức có cùng trường model -> cùng dự báo test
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
    log(f"{arm.name} ({arm.mode}): xong sau {res['seconds']}s -> {out}")
    return res


def eval_with_cell(arm: Arm, cell: dict, level: int) -> pd.DataFrame:
    """Đánh giá dự báo test của nhánh với tham số giao dịch cho trước (vd ô đã khoá của A): so sánh cùng ô."""
    out = arm.out
    P = pd.read_pickle(out / "P_test.pkl")
    c = st.load_locked(str(out / f"config_locked_{level}.json"))
    c = replace(c, **cell)
    with arm_patches(arm):
        return st.seed_table(arm.D, P, c, "test")


# --------------------------------------------------------------------------- #
# Báo cáo dữ liệu / nhãn
# --------------------------------------------------------------------------- #
def data_report(arm: Arm) -> pd.DataFrame:
    """Theo năm, trên đúng các mẫu nhánh dùng: số mẫu, mẫu / ngày, b, tỉ lệ chạm, cân bằng hướng, thời lượng nhãn."""
    ds = arm.D.ds
    m = np.ones(len(ds.timestamp_ns), bool) if arm.mask is None else arm.mask
    lab = ds.labels
    dur = (ds.label_end_ns - ds.timestamp_ns) / cs.NS_HOUR
    T = pd.DataFrame({"năm": pd.to_datetime(ds.timestamp_ns, utc=True).year, "b": ds.barrier_pct * 100,
                      "touch": lab["y_touch"], "up": lab["first"] == 1,
                      "tie": (lab["y_touch"] == 1) & (lab["first"] == 0), "dur": dur, "t": ds.timestamp_ns})[m]
    g = T.groupby("năm")
    days = g.t.apply(lambda s: (s.max() - s.min()) / cs.NS_DAY)
    return pd.DataFrame({
        "mẫu": g.size(), "mẫu/ngày": g.size() / days, "b TB %": g.b.mean(), "tỉ lệ chạm": g.touch.mean(),
        "lên trước / đã chạm": g.apply(lambda x: x.up.sum() / max(x.touch.sum() - x.tie.sum(), 1)),
        "chạm 2 mức cùng bar": g.tie.mean(), "nhãn dài TB (h)": g.dur.mean(), "nhãn dài trung vị (h)": g.dur.median(),
        "nhãn dài p5 (h)": g.dur.quantile(0.05), "nhãn dài p95 (h)": g.dur.quantile(0.95),
    }).round(4)


def data_summary(arm: Arm) -> dict:
    R = data_report(arm)
    return {"desc": ARM_DESC[arm.name], "rows_per_day_calib": arm.rows_per_day, "K": arm.K, "hold": arm.hold,
            "samples": int(R["mẫu"].sum()), "b_mean_pct": float((R["b TB %"] * R["mẫu"]).sum() / R["mẫu"].sum()),
            "label_hours_mean": float((R["nhãn dài TB (h)"] * R["mẫu"]).sum() / R["mẫu"].sum()),
            "cusum": {k: v for k, v in arm.info.get("cusum", {}).items() if k != "spec"}}


# --------------------------------------------------------------------------- #
# So sánh các nhánh (đọc kết quả đã ghi -> chạy lại được mà không train lại)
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
    return {"R/lệnh ens": r["ens"], "TB seed": float(np.nanmean(single)), "std seed": float(np.nanstd(single, ddof=1)),
            "seed tệ nhất": float(np.nanmin(single)), "seed tốt nhất": float(np.nanmax(single))}


def _daily(T: pd.DataFrame, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(tổng R, số lệnh) theo ngày tín hiệu (UTC) trên lưới ngày days."""
    d = (T.t_ns.to_numpy(np.int64) // cs.NS_DAY)
    k = np.searchsorted(days, d)
    sR, n = np.zeros(len(days)), np.zeros(len(days))
    np.add.at(sR, k, T.R.to_numpy())
    np.add.at(n, k, 1)
    return sR, n


def _block_weights(n_days: int, block: int, n_boot: int, rng) -> np.ndarray:
    """Moving block bootstrap: số lần mỗi ngày được chọn (n_boot x n_days)."""
    nb = math.ceil(n_days / block)
    W = np.zeros((n_boot, n_days))
    starts = rng.integers(0, n_days - block + 1, size=(n_boot, nb))
    for j in range(nb):
        for o in range(block):
            idx = starts[:, j] + o
            np.add.at(W, (np.arange(n_boot), idx), 1)
    return W


def paired_bootstrap(TA: dict, TB: dict, block_days: int = 20, n_boot: int = 5000, seed: int = 0) -> dict:
    """Khác biệt R/lệnh (B - A), bootstrap theo khối NGÀY LỊCH chung (cả hai nhánh lấy cùng các ngày) -> giữ tương quan
    theo chế độ thị trường. Thống kê: R/lệnh ensemble và TB R/lệnh các seed."""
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
    for nm, a, b in (("R/lệnh ens", eA, eB), ("TB seed", mA, mB)):
        d = b - a
        out[nm] = {"chênh (B-A)": float(np.mean(d)), "CI 2.5%": float(np.quantile(d, 0.025)),
                   "CI 97.5%": float(np.quantile(d, 0.975)), "P(chênh > 0)": float((d > 0).mean())}
    return out


def verdict(sA: dict, sB: dict) -> dict:
    """Tiêu chí đặt trước (README): tốt hơn = TB seed tăng VÀ seed tệ nhất tăng. std seed giảm là điều kiện phụ."""
    better = sB["TB seed"] > sA["TB seed"] and sB["seed tệ nhất"] > sA["seed tệ nhất"]
    worse = sB["TB seed"] < sA["TB seed"] and sB["seed tệ nhất"] < sA["seed tệ nhất"]
    return {"tốt hơn mốc": bool(better), "kém hơn mốc": bool(worse),
            "std seed hẹp hơn": bool(sB["std seed"] < sA["std seed"])}


def compare(mode: str = "full", level: int = 150, arms=ARMS, base: str = BASE, block_days: int = 20,
            n_boot: int = 5000) -> dict:
    """Bảng so sánh trên TEST với config khoá trên dev (mức level lệnh / năm)."""
    rows, boot, years, quarters = [], {}, {}, {}
    T = {a: load_trades(a, mode, level) for a in arms}
    for a in arms:
        d = _arm_dir(a, mode)
        if T[a] is None:
            rows.append({"nhánh": a, "mô tả": ARM_DESC[a], "ghi chú": "chưa có kết quả / không ô nào hợp lệ"})
            continue
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        lv = run["levels"][str(level)]
        sm = lv["test"]
        n_years = (T[a]["ens"].t_ns.max() - T[a]["ens"].t_ns.min()) / (365.25 * cs.NS_DAY)
        rows.append({"nhánh": a, "mô tả": ARM_DESC[a], "ô khoá (dev)": lv["locked"],
                     "mẫu": run["data"]["samples"], "b TB %": run["data"]["b_mean_pct"],
                     "nhãn TB (h)": run["data"]["label_hours_mean"],
                     "lệnh": sm["trades"], "lệnh/năm": sm["trades"] / max(n_years, 1e-9), **seed_stats(T[a]),
                     "thắng": sm["win_rate"], "DD R": sm["max_dd_R"], "DD %": sm.get("max_dd_pct"),
                     "lãi % vốn": (sm.get("equity_multiple", np.nan) - 1) * 100, "quý âm": sm["negative_quarters"],
                     "tỉ lệ LONG": sm["long_share"], "hết giờ": sm["timeout_share"],
                     "R/lệnh dev (ens)": lv["dev"]["R_per_trade"]})
        years[a] = pd.read_csv(d / f"test_{level}" / "by_year.csv", index_col=0)
        quarters[a] = pd.read_csv(d / f"test_{level}" / "by_quarter.csv", index_col=0)
    S = pd.DataFrame(rows).set_index("nhánh")
    V = {}
    if T.get(base) is not None:
        sA = seed_stats(T[base])
        for a in arms:
            if a != base and T[a] is not None:
                V[a] = verdict(sA, seed_stats(T[a]))
                boot[a] = paired_bootstrap(T[base], T[a], block_days, n_boot)
    by_year = pd.concat({a: y[["lệnh", "R/lệnh", "tổng R", "tỉ lệ LONG"]] for a, y in years.items()}, axis=1)
    by_q = pd.concat({a: q[["lệnh", "R/lệnh"]] for a, q in quarters.items()}, axis=1)
    return {"summary": S, "verdict": pd.DataFrame(V).T, "bootstrap": boot, "by_year": by_year, "by_quarter": by_q,
            "daily_corr": daily_corr(T)}


def daily_corr(T: dict) -> pd.DataFrame:
    """Tương quan tổng R theo ngày giữa các nhánh (lệnh ensemble): cao = các nhánh bắt cùng cơ hội."""
    S = {}
    for a, t in T.items():
        if t is not None and len(t["ens"]):
            x = t["ens"]
            S[a] = x.groupby(x.t_ns // cs.NS_DAY).R.sum()
    return pd.DataFrame(S).fillna(0.0).corr().round(3) if S else pd.DataFrame()


def bootstrap_table(boot: dict) -> pd.DataFrame:
    return pd.DataFrame({(a, k): v for a, b in boot.items() for k, v in b.items()}).T.round(4)


def auc_table(mode: str = "full", arms=ARMS) -> pd.DataFrame:
    """AUC TB các quý test theo nhánh và model. Lưu ý: mỗi nhánh đo trên mẫu của chính nó (A mọi giờ, B giờ có sự kiện,
    C CUSUM bar), nên AUC chỉ để chẩn đoán; tiêu chí so sánh là kết quả giao dịch."""
    rows = []
    for a in arms:
        f = _arm_dir(a, mode) / "auc_test.csv"
        if not f.exists():
            continue
        R = pd.read_csv(f)
        if "model" not in R:
            R["model"] = "xgb"
        for m, g in R.groupby("model"):
            rows.append({"nhánh": a, "model": m, "quý": len(g), "AUC touch": g["AUC touch"].mean(),
                         "AUC direction (đã chạm)": g["AUC direction (đã chạm)"].mean(),
                         "AUC touch của Direction": g["AUC touch của Direction"].mean()})
    return pd.DataFrame(rows).round(4)


def check_reproduction(mode: str = "full", level: int = 150) -> pd.DataFrame:
    """Nhánh A chạy lại toàn bộ quy trình production từ đầu: ô khoá và kết quả test phải trùng production
    (artifacts/1h_strategy_v2). Trùng = bộ khung so sánh không làm sai lệch mốc. Chỉ có nghĩa ở mode full, level 150."""
    prod_cfg = json.loads(Path(PROD_LOCKED).read_text(encoding="utf-8"))
    prod_sum = json.loads((Path(PROD_LOCKED).parent / "test_walkforward" / "summary.json").read_text(encoding="utf-8"))["summary"]
    d = _arm_dir(BASE, mode)
    run = json.loads((d / "run.json").read_text(encoding="utf-8"))["levels"][str(level)]
    rows = [{"mục": f"ô khoá: {a}", "production": prod_cfg["config"][a], "A chạy lại": run["locked"][a]} for a in st.GRID]
    for k in ("trades", "R_per_trade", "total_R", "win_rate", "max_dd_R"):
        rows.append({"mục": f"test: {k}", "production": prod_sum.get(k), "A chạy lại": run["test"].get(k)})
    R = pd.DataFrame(rows)
    R["trùng"] = [(_close(a, b)) for a, b in zip(R["production"], R["A chạy lại"])]
    return R


def _close(a, b) -> bool:
    try:
        return bool(abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a))))
    except (TypeError, ValueError):
        return a == b

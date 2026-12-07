"""Early detector of bad periods for the V0 signal (touch_direction_h1_v2): pause opening new trades when the indicator is bad.

Design (approved 2026-11-29, trade threshold lowered to 70/year; criteria by total R, drawdown, R/drawdown):
  Signals, entry, exit, b, 5-trade limit: unchanged from V0 (cache, no retraining). Open trades keep running as usual.
  Indicators update daily at 00:00 UTC, using only information known before that moment (labels with known outcomes / closed shadow trades).
  I1: rolling direction AUC over all hours that touched ±b (14 / 30 / 60-day windows, >= 100 samples); pause when AUC < θ ∈ {0.50, 0.53, 0.55}.
  I2: mean R of the N most recent closed trades of the "shadow order book" (V0 trading normally, never paused); N ∈ {20, 30, 40};
      pause when mean R <= θ ∈ {-0.1, 0, +0.1}. (A shadow book avoids a deadlock while paused.)
  18 cells + the base cell. Not enough warm-up data -> no pause.
Cells are chosen on DEV (< dev_end): score = 0.5·mean + 0.5·min over years of (total R / max(drawdown, 1R)), each year >= 70 trades,
averaged over 5 seeds; locked before looking at test. The 42 new trades are only reported.
Improvement = (5-seed mean) R/drawdown up AND worst seed up AND mean total R not lower than base. R/drawdown up but total R down = "trade-off".
Direct measure of warning quality: R/trade of blocked trades versus entered trades (over the trades of the base book).

    python model_training/exp_early_warning.py --check-only
    python model_training/exp_early_warning.py
Output: artifacts/1h_strategy_v2/exp_early_warning/{report.txt, grid.csv, indicator_ens.csv, locked_trades.csv}
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import exp_exec_variants as ev  # noqa: E402
import strategy_h1 as st  # noqa: E402

V2 = ROOT / "artifacts" / "1h_strategy_v2"
OUT = V2 / "exp_early_warning"
H_NS, M5, DAY = 3_600_000_000_000, 300_000_000_000, 86_400_000_000_000
MIN_PER_YEAR = 70
MIN_AUC_N = 100


def cells() -> dict:
    C = {"base": None}
    for w in (14, 30, 60):
        for th in (0.50, 0.53, 0.55):
            C[f"I1 AUC{w}d<{th}"] = ("I1", w, th)
    for n in (20, 30, 40):
        for th in (-0.1, 0.0, 0.1):
            C[f"I2 R{n}<={th}"] = ("I2", n, th)
    return C


def fast_auc(score, pos):
    n1 = int(pos.sum())
    n0 = len(pos) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def series_i1(lend, pu, pos, days, w, minn=MIN_AUC_N):
    out = np.full(len(days), np.nan)
    lo = np.searchsorted(lend, days - w * DAY, "right")
    hi = np.searchsorted(lend, days, "right")
    for i in range(len(days)):
        if hi[i] - lo[i] >= minn:
            out[i] = fast_auc(pu[lo[i]:hi[i]], pos[lo[i]:hi[i]])
    return out


def series_i2(ex_ns, R, days, n):
    out = np.full(len(days), np.nan)
    idx = np.searchsorted(ex_ns, days, "right")
    for i in range(len(days)):
        if idx[i] >= n:
            out[i] = R[idx[i] - n:idx[i]].mean()
    return out


def max_dd(R):
    cum = np.r_[0, np.cumsum(R)]
    return float((np.maximum.accumulate(cum) - cum).max())


class Run:
    """One run (ensemble or 1 seed): all simulated signals + indicator + gated trade selection."""

    def __init__(self, S, tab, days, cfg):
        self.S, self.cfg, self.days = S.reset_index(drop=True), cfg, days
        self.t = self.S.t_ns.to_numpy(np.int64)
        self.ex = self.S.exit_ns.to_numpy(np.int64)
        self.R = self.S.R.to_numpy(float)
        self.didx = ((self.t + H_NS - days[0]) // DAY).astype(int)
        self.tab = tab
        self.cache = {}
        self.base_keep = self.select(np.zeros(len(self.t), bool))
        tb = np.flatnonzero(self.base_keep)
        o = np.argsort(self.ex[tb])
        self.sh_ex, self.sh_R = self.ex[tb][o], self.R[tb][o]

    def select(self, paused):
        cap, gap = self.cfg.max_positions, self.cfg.min_gap_bars * H_NS
        t, xe = self.t.tolist(), self.ex.tolist()
        keep = np.zeros(len(t), bool)
        opens, last = [], -(2**62)
        for k in range(len(t)):
            opens = [x for x in opens if x >= t[k]]
            if paused[k] or len(opens) >= cap or t[k] - last < gap:
                continue
            keep[k] = True
            opens.append(xe[k])
            last = t[k]
        return keep

    def indicator(self, spec):
        kind, p, _ = spec
        key = (kind, p)
        if key not in self.cache:
            if kind == "I1":
                self.cache[key] = series_i1(self.tab["lend"], self.tab["pu"], self.tab["pos"], self.days, p)
            else:
                self.cache[key] = series_i2(self.sh_ex, self.sh_R, self.days, p)
        return self.cache[key]

    def paused_days(self, spec):
        if spec is None:
            return np.zeros(len(self.days), bool)
        v = self.indicator(spec)
        with np.errstate(invalid="ignore"):
            return (v < spec[2]) if spec[0] == "I1" else (v <= spec[2])

    def paused_rows(self, spec):
        return self.paused_days(spec)[self.didx]


def pstats(t, ex, R, a, b):
    m = (t >= a) & (t < b)
    Rm = R[m][np.argsort(ex[m])]
    n = len(Rm)
    if n == 0:
        return {"trades": 0, "total R": 0.0, "max DD": 0.0, "R/DD": np.nan, "R/trade": np.nan, "win rate": np.nan}
    dd = max_dd(Rm)
    return {"trades": n, "total R": float(Rm.sum()), "max DD": dd, "R/DD": float(Rm.sum() / max(dd, 1e-9)),
            "R/trade": float(Rm.mean()), "win rate": float((Rm > 0).mean())}


def dev_score(t, ex, R, a, b):
    m = (t >= a) & (t < b)
    yr = pd.to_datetime(t[m], utc=True).year.to_numpy()
    vals, ok = [], True
    for y in sorted(set(yr)):
        mm = yr == y
        Ry = R[m][mm][np.argsort(ex[m][mm])]
        ok &= len(Ry) >= MIN_PER_YEAR
        vals.append(Ry.sum() / max(max_dd(Ry), 1.0))
    if not vals:
        return -np.inf, False
    return float(0.5 * np.mean(vals) + 0.5 * np.min(vals)), bool(ok)


def make_tab(P, suffix, lend_of, extra=None):
    X = P[P.is_test & (P.y_touch == 1) & (P["first"] != 0)]
    lend = lend_of(X)
    pu = X[f"p_up{suffix}"].to_numpy(np.float64)
    pos = (X["first"] == 1).to_numpy()
    if extra is not None:
        lend, pu, pos = np.r_[lend, extra[0]], np.r_[pu, extra[1]], np.r_[pos, extra[2]]
    o = np.argsort(lend, kind="stable")
    return {"lend": lend[o], "pu": pu[o], "pos": pos[o]}


def unit_tests(rng=np.random.default_rng(0)) -> list[tuple[str, bool]]:
    from sklearn.metrics import roc_auc_score
    s = rng.normal(size=500)
    p = rng.random(500) < 0.4
    s[p] += 0.3
    res = [("fast AUC = sklearn", abs(fast_auc(s, p) - roc_auc_score(p, s)) < 1e-12)]
    lend = np.sort(rng.integers(0, 200 * DAY, 3000))
    pu, pos = rng.random(3000), rng.random(3000) < 0.5
    days = np.arange(100, 200) * DAY
    full = series_i1(lend, pu, pos, days, 30)
    d0 = 150 * DAY
    keep = lend <= d0
    cut = series_i1(lend[keep], pu[keep], pos[keep], np.array([d0]), 30)
    res.append(("I1 causal: cutting data after day d does not change the value at d", abs(full[50] - cut[0]) < 1e-12))
    ex = np.sort(rng.integers(0, 200 * DAY, 400))
    R = rng.normal(size=400)
    f2 = series_i2(ex, R, days, 20)
    k2 = ex <= d0
    c2 = series_i2(ex[k2], R[k2], np.array([d0]), 20)
    res.append(("I2 causal", abs(f2[50] - c2[0]) < 1e-12))
    e1 = np.array([10, 20, 30]) * DAY
    res.append(("I1 needs enough samples (not enough -> NaN)", np.isnan(series_i1(e1, np.array([.1, .2, .3]), np.array([1, 0, 1], bool), np.array([40 * DAY]), 60)[0])))
    return res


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

    pd.set_option("display.width", 250, "display.max_columns", 50)
    ut = unit_tests()
    for name, ok in ut:
        say(("PASS   " if ok else "FAIL   ") + name)
    if not all(ok for _, ok in ut):
        raise SystemExit("unit tests failed")

    cfg = st.load_locked(str(V2 / "config_locked.json"))
    D = st.build(cfg, log=say)
    dev_end = st._ns(cfg.dev_end)
    W = pd.read_csv(V2 / "walkforward_signals.csv")
    start_recent = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    P_dev, P_test = ev.load_P(D, cfg, "dev", say), ev.load_P(D, cfg, "test", say)
    P_all = pd.concat([P_dev, P_test[P_test.t_ns < start_recent.value]], ignore_index=True)
    lend_of = lambda X: D.ds.label_end_ns[X["sample"].to_numpy()].astype(np.int64)  # noqa: E731

    def rows_for(suffix=""):
        rd = ev.signal_rows(P_dev, cfg, suffix)
        rt = ev.signal_rows(P_test, cfg, suffix)
        rd = rd[rd.t_ns < dev_end]
        rt = rt[(rt.t_ns >= dev_end) & (rt.t_ns < start_recent.value)]
        return pd.concat([rd, rt], ignore_index=True).sort_values("t_ns").reset_index(drop=True)

    import backtest_recent as br
    b = st.load_bundle(str(V2 / "models_final.joblib"))
    pos_df = pd.read_csv(cfg.positioning_csv, usecols=["open_time_ms", "m_ok"])
    pos_end = int(pos_df.open_time_ms[pos_df.m_ok == 1].max()) * 1_000_000
    t_all = D.ds.timestamp_ns.astype(np.int64)
    new = np.flatnonzero((t_all >= start_recent.value) & (t_all + H_NS <= pos_end + M5))
    pt, pu_new = br.predict(b, D, new)
    Pn = pd.DataFrame({"t_ns": t_all[new], "p_touch": pt, "p_up": pu_new})
    Hb = b["history"][["t_ns", "p_touch", "p_up"]]
    Sn = br.signals_from(pd.concat([Hb[Hb.t_ns < start_recent.value], Pn]), Pn.t_ns.to_numpy(np.int64), cfg)
    Sn = Sn[Sn.signal].copy()
    Sn["sample"] = new[np.searchsorted(t_all[new], Sn.t_ns.to_numpy())]
    Sn["b"] = D.ds.barrier_pct[Sn["sample"].to_numpy()]
    r0 = rows_for()
    common = [c for c in r0.columns if c in Sn.columns]
    ens_rows = pd.concat([r0[common], Sn[common]], ignore_index=True).sort_values("t_ns").reset_index(drop=True)
    lab = D.ds.labels
    y_new, f_new = lab["y_touch"][new], lab["first"][new]
    mk = (y_new == 1) & (f_new != 0)
    extra = (D.ds.label_end_ns[new][mk].astype(np.int64), pu_new[mk].astype(np.float64), (f_new[mk] == 1))

    day0 = (int(min(ens_rows.t_ns.min(), r0.t_ns.min())) // DAY) * DAY
    day1 = (int(ens_rows.t_ns.max()) // DAY + 2) * DAY
    days = np.arange(day0, day1, DAY, dtype=np.int64)

    runs = {"ens": Run(st.simulate(D, ens_rows, cfg), make_tab(P_all, "", lend_of, extra), days, cfg)}
    for s in cfg.seeds:
        runs[f"s{s}"] = Run(st.simulate(D, rows_for(f"_s{s}"), cfg), make_tab(P_all, f"_s{s}", lend_of), days, cfg)

    # check: no pause = select_trades
    R0 = runs["ens"]
    same = bool((R0.base_keep == st.select_trades(R0.S, cfg.max_positions, cfg.min_gap_bars)).all())
    dv = pstats(R0.t[R0.base_keep], R0.ex[R0.base_keep], R0.R[R0.base_keep], 0, dev_end)
    ts = pstats(R0.t[R0.base_keep], R0.ex[R0.base_keep], R0.R[R0.base_keep], dev_end, start_recent.value)
    say(f"Check: no pause = select_trades: {same}; base dev {dv['trades']} trades {dv['total R']:.2f}R (571 / 119.69R); "
        f"test {ts['trades']} trades {ts['total R']:.2f}R (376 / 80.45R)")
    if a.check_only:
        return
    dev_start = int(min(r.t.min() for r in runs.values()))
    end_all = int(R0.t.max()) + 1
    C = cells()
    recs, keeps = [], {}
    for name, spec in C.items():
        row = {"cell": name}
        per = {k: [] for k in ("dev", "test")}
        sc = []
        for rn, run in runs.items():
            pr = run.paused_rows(spec)
            keep = run.select(pr)
            t, ex, R = run.t[keep], run.ex[keep], run.R[keep]
            if rn == "ens":
                keeps[name] = (run, keep, pr)
                row["dev_enough_trades_ens"] = dev_score(t, ex, R, dev_start, dev_end)[1]
                for k, (x, y) in (("dev", (dev_start, dev_end)), ("test", (dev_end, start_recent.value))):
                    for kk, v in pstats(t, ex, R, x, y).items():
                        row[f"{k}_{kk}"] = v
                    pdays = run.paused_days(spec)
                    inr = (days >= x) & (days < y)
                    row[f"{k}_%days halted"] = float(pdays[inr].mean())
                nr = pstats(t, ex, R, start_recent.value, end_all)
                row["new_trades"], row["new_totalR"] = nr["trades"], nr["total R"]
                # warning quality over the trades of the base book (ens)
                bk = np.flatnonzero(run.base_keep)
                for k, (x, y) in (("dev", (dev_start, dev_end)), ("test", (dev_end, start_recent.value))):
                    mm = (run.t[bk] >= x) & (run.t[bk] < y)
                    blk = pr[bk][mm]
                    Rb = run.R[bk][mm]
                    row[f"{k}_blocked"] = int(blk.sum())
                    row[f"{k}_R/trade blocked"] = float(Rb[blk].mean()) if blk.any() else np.nan
                    row[f"{k}_R/trade entered"] = float(Rb[~blk].mean()) if (~blk).any() else np.nan
            else:
                s_, ok = dev_score(t, ex, R, dev_start, dev_end)
                sc.append((s_, ok))
                for k, (x, y) in (("dev", (dev_start, dev_end)), ("test", (dev_end, start_recent.value))):
                    per[k].append(pstats(t, ex, R, x, y))
        row["dev_score_seed_mean"] = float(np.mean([v[0] for v in sc]))
        row["dev_enough_trades"] = bool(row["dev_enough_trades_ens"] and all(v[1] for v in sc))
        for k in ("dev", "test"):
            row[f"{k}_seed_mean_R/DD"] = float(np.mean([p["R/DD"] for p in per[k]]))
            row[f"{k}_seed_worst_R/DD"] = float(np.min([p["R/DD"] for p in per[k]]))
            row[f"{k}_seed_mean_totalR"] = float(np.mean([p["total R"] for p in per[k]]))
            row[f"{k}_seed_mean_maxDD"] = float(np.mean([p["max DD"] for p in per[k]]))
            row[f"{k}_seed_mean_R/trade"] = float(np.mean([p["R/trade"] for p in per[k]]))
        recs.append(row)
        print(f"  {name} done")
    G = pd.DataFrame(recs)
    G.to_csv(OUT / "grid.csv", index=False)
    base = G[G["cell"] == "base"].iloc[0]
    okc = G[G.dev_enough_trades]
    best = okc.loc[okc.dev_score_seed_mean.idxmax()]

    say(f"\n== DEV 2022–2024 (used for selection; each year >= {MIN_PER_YEAR} trades). Score = 0.5·mean + 0.5·worst year of R/drawdown by year, mean over 5 seeds")
    c1 = ["cell", "dev_enough_trades", "dev_score_seed_mean", "dev_trades", "dev_total R", "dev_max DD", "dev_R/DD", "dev_seed_mean_R/DD",
          "dev_seed_worst_R/DD", "dev_%days halted", "dev_blocked", "dev_R/trade blocked", "dev_R/trade entered"]
    say(G[c1].round(3).to_string(index=False))
    say(f"\n== LOCKED CELL (selected on dev): {best['cell']}")
    say("\n== TEST 2025 -> 2026-10-08 (for observation only, NOT used for selection)")
    c2 = ["cell", "test_trades", "test_total R", "test_max DD", "test_R/DD", "test_seed_mean_R/DD", "test_seed_worst_R/DD",
          "test_seed_mean_totalR", "test_%days halted", "test_blocked", "test_R/trade blocked", "test_R/trade entered", "new_trades", "new_totalR"]
    say(G[c2].round(3).to_string(index=False))

    def verdict(per):
        d_rdd = best[f"{per}_seed_mean_R/DD"] - base[f"{per}_seed_mean_R/DD"]
        d_w = best[f"{per}_seed_worst_R/DD"] - base[f"{per}_seed_worst_R/DD"]
        d_tot = best[f"{per}_seed_mean_totalR"] - base[f"{per}_seed_mean_totalR"]
        say(f"\n{per.upper()}: locked cell vs base (5-seed mean): R/drawdown {base[f'{per}_seed_mean_R/DD']:.2f} -> "
            f"{best[f'{per}_seed_mean_R/DD']:.2f} ({d_rdd:+.2f}); worst seed {base[f'{per}_seed_worst_R/DD']:.2f} -> "
            f"{best[f'{per}_seed_worst_R/DD']:.2f} ({d_w:+.2f}); total R {base[f'{per}_seed_mean_totalR']:.1f} -> "
            f"{best[f'{per}_seed_mean_totalR']:.1f} ({d_tot:+.1f}); drawdown {base[f'{per}_seed_mean_maxDD']:.1f} -> "
            f"{best[f'{per}_seed_mean_maxDD']:.1f}; R/trade {base[f'{per}_seed_mean_R/trade']:.3f} -> {best[f'{per}_seed_mean_R/trade']:.3f}")
        if best["cell"] == "base":
            return "KEEP BASE (the base cell has the highest dev score)"
        if d_rdd > 0 and d_w > 0 and d_tot >= 0:
            return "IMPROVED"
        if d_rdd > 0 and d_w > 0:
            return "TRADE-OFF (R/drawdown up but total R down)"
        return "NOT improved"
    vd, vt = verdict("dev"), verdict("test")
    say(f"\nCONCLUSION by the pre-set criterion: dev: {vd} | test: {vt}")
    say(f"new period (42 trades): base {base.new_totalR:.1f}R, {int(base.new_trades)} trades | locked cell {best.new_totalR:.1f}R, {int(best.new_trades)} trades")

    run, keep, pr = keeps[best["cell"]]
    bk = np.flatnonzero(run.base_keep)
    rec = bk[run.t[bk] >= start_recent.value]
    say(f"\n== New period by the base book ({len(rec)} trades): blocked {int(pr[rec].sum())} trades (total R {run.R[rec][pr[rec]].sum():.1f}), "
        f"entered {int((~pr[rec]).sum())} trades (total R {run.R[rec][~pr[rec]].sum():.1f})")
    spec = C[best["cell"]]
    if spec is not None:
        pdays = run.paused_days(spec)
        dd = pd.to_datetime(days, utc=True)
        sel = (dd >= pd.Timestamp("2026-09-01", tz="UTC"))
        pdays_s = pd.Series(pdays[sel], index=dd[sel].strftime("%m-%d"))
        say("Dates paused since 2026-09-01: " + (", ".join(pdays_s.index[pdays_s]) if pdays_s.any() else "no dates"))
    ind = pd.DataFrame({"date": pd.to_datetime(days, utc=True).strftime("%Y-%m-%d")})
    for nm, sp in (("I1_AUC30d", ("I1", 30, 0)), ("I1_AUC60d", ("I1", 60, 0)), ("I2_R30", ("I2", 30, 0))):
        ind[nm] = run.indicator(sp)
    ind.to_csv(OUT / "indicator_ens.csv", index=False)
    w = ind[ind["date"] >= "2026-08-15"].iloc[::7]
    say("\n== Indicator values by week (ens) from 2026-08-15"); say(w.round(3).to_string(index=False))
    tr = run.S[keep].copy()
    tr.to_csv(OUT / "locked_trades.csv", index=False)
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

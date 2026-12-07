"""Stacking-entry gate chosen by walk-forward (design approved 2026-11-29), touch_direction_h1_v2.

Applies only to STACKED entries: at decision time there is already >= 1 open trade in the same direction (same convention as select_trades: a trade
counts as open until its exit time, including a pending limit). The first trade, signals, entry / exit method, max 5 trades, >= 1h apart stay unchanged.

Candidate rules (fixed in advance):
  base (always stack), never (never stack),
  conf_q{33,50,67}: |p_up - 0.5| >= percentile q of all signals BEFORE the current quarter,
  nochase_x{0.5,0.75,1.0}: price move in the trade direction over the 4h before the decision hour <= x * b,
  first_y{0,0.25}: the earliest open same-direction trade (already filled) has profit <= y * b,
  maxsame_m{2,3,4}: total number of same-direction trades (including the new one) <= m,
  conf_q x nochase_x (9 combinations).
Walk-forward: at the start of each quarter from 2023Q1, simulate every rule on all signals before the quarter (from 2022), pick the rule with the highest
score and apply it to that quarter. Score = 0.5 * mean + 0.5 * worst year of (total R / max(max drawdown, 1R)) by year; a year needs
>= 150 trades (incomplete year: 150 * the fraction of the year with data, only years with >= 60 days count).
Side branch (logit): each quarter train a LogisticRegression on the stacked entries of the base book before the quarter (label R > 0); block a stacked
entry if the predicted win probability < the win rate of those stacked entries.
Per seed: rerun the whole procedure for each seed (until 2026-10-08, since the new period only has the bundle's ensemble predictions).

Run from the BTC_PIPELINE root:
    python model_training/exp_stack_gate.py --check-only
    python model_training/exp_stack_gate.py
Output: artifacts/1h_strategy_v2/exp_stack_gate/{report.txt, oos.csv, chosen.csv, seeds.csv, trades_*.csv}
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
OUT = V2 / "exp_stack_gate"
H_NS = 3_600_000_000_000
M5 = 300_000_000_000
WF_START = pd.Period("2023Q1", "Q")
MIN_PER_YEAR, MIN_DAYS = 150, 60
LOGIT_FEATS = ["conf", "pre4_b", "move_first_b", "n_same", "sigma_ratio", "trend_side", "p_touch"]


# --------------------------------------------------------------------------- rules
def rules() -> dict[str, dict]:
    R = {"base": {}, "never": {"never": True}}
    for q in (33, 50, 67):
        R[f"conf_q{q}"] = {"conf_q": q}
    for x in (0.5, 0.75, 1.0):
        R[f"nochase_x{x}"] = {"nochase": x}
    for y in (0.0, 0.25):
        R[f"first_y{y}"] = {"first": y}
    for m in (2, 3, 4):
        R[f"maxsame_m{m}"] = {"maxsame": m}
    for q in (33, 50, 67):
        for x in (0.5, 0.75, 1.0):
            R[f"conf_q{q}+nochase_x{x}"] = {"conf_q": q, "nochase": x}
    return R


def allow(rule: dict, ctx: dict, conf_thr: dict) -> bool:
    """ctx: n_same (open in the same direction), conf, pre4_b, move_first_b."""
    if ctx["n_same"] == 0 or not rule:
        return True
    if rule.get("never"):
        return False
    if "conf_q" in rule and not ctx["conf"] >= conf_thr[rule["conf_q"]]:
        return False
    if "nochase" in rule and not ctx["pre4_b"] <= rule["nochase"]:
        return False
    if "first" in rule and not ctx["move_first_b"] <= rule["first"]:
        return False
    if "maxsame" in rule and not ctx["n_same"] + 1 <= rule["maxsame"]:
        return False
    return True


# --------------------------------------------------------------------------- trade selection
class Book:
    """All simulated signals (S) + 5m prices to compute the context at decision time."""

    def __init__(self, S: pd.DataFrame, c5_t: np.ndarray, c5_close: np.ndarray, feat: pd.DataFrame, cfg):
        self.S, self.cfg = S.reset_index(drop=True), cfg
        self.t = self.S.t_ns.to_numpy(np.int64)
        self.dec = self.t + H_NS
        self.ent, self.ex = self.S.entry_ns.to_numpy(np.int64), self.S.exit_ns.to_numpy(np.int64)
        self.side = self.S.side.to_numpy(float)
        self.epx, self.b = self.S.entry.to_numpy(float), self.S.b.to_numpy(float)
        self.conf = np.abs(self.S.p_up.to_numpy(float) - 0.5)
        i = np.searchsorted(c5_t, self.dec) - 1
        self.mark_t, self.mark = c5_t[i] + M5, c5_close[i]
        j = np.searchsorted(c5_t, self.dec - 4 * H_NS) - 1
        self.pre4_b = self.side * (self.mark / c5_close[j] - 1) / self.b
        f = feat.iloc[self.S["sample"].to_numpy()]
        self.sigma_ratio = f.sigma_ratio.to_numpy()
        self.trend_side = self.side * f.trend_5d_z.to_numpy()
        self.p_touch = self.S.p_touch.to_numpy(float)

    def ctx(self, k: int, opens: list[int]) -> dict:
        same = [j for j in opens if self.side[j] == self.side[k]]
        c = {"n_same": len(same), "conf": self.conf[k], "pre4_b": self.pre4_b[k], "move_first_b": 0.0}
        filled = [j for j in same if self.ent[j] < self.mark_t[k]]
        if filled:
            f = min(filled, key=lambda j: self.ent[j])
            c["move_first_b"] = self.side[k] * (self.mark[k] / self.epx[f] - 1) / self.b[f]
        c.update(sigma_ratio=self.sigma_ratio[k], trend_side=self.trend_side[k], p_touch=self.p_touch[k])
        return c

    def select(self, decide, upto_ns: int | None = None) -> tuple[np.ndarray, list]:
        """decide(k, ctx) -> bool for a stacked entry. Returns (keep, [(k, ctx)] of every stacked entry that was SELECTED)."""
        cap, gap = self.cfg.max_positions, self.cfg.min_gap_bars * H_NS
        n = len(self.t) if upto_ns is None else int(np.searchsorted(self.t, upto_ns))
        keep = np.zeros(len(self.t), bool)
        opens, last, stacked = [], -(2**62), []
        for k in range(n):
            opens = [j for j in opens if self.ex[j] >= self.t[k]]
            if len(opens) >= cap or self.t[k] - last < gap:
                continue
            c = self.ctx(k, opens)
            if c["n_same"] > 0 and not decide(k, c):
                continue
            keep[k] = True
            if c["n_same"] > 0:
                stacked.append((k, c))
            opens.append(k)
            last = self.t[k]
        return keep, stacked


def trades_of(book: Book, keep: np.ndarray) -> pd.DataFrame:
    return st.trades_table(book.S[keep].reset_index(drop=True))


def max_dd(R: np.ndarray) -> float:
    cum = np.r_[0, np.cumsum(R)]
    return float((np.maximum.accumulate(cum) - cum).max())


def score_past(T: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> tuple[float, bool]:
    """0.5 * mean + 0.5 * worst year of total R / max(drawdown, 1R); condition on the number of trades per year."""
    if T.empty:
        return -np.inf, False
    T = T.sort_values("exit_ns")
    y = pd.to_datetime(T.t_ns, utc=True).dt.year.to_numpy()
    vals, ok = [], True
    for yy in range(start.year, end.year + 1):
        a, b = max(start, pd.Timestamp(f"{yy}-01-01", tz="UTC")), min(end, pd.Timestamp(f"{yy + 1}-01-01", tz="UTC"))
        days = (b - a).days
        if days < MIN_DAYS:
            continue
        m = y == yy
        R = T.R.to_numpy()[m]
        ok &= m.sum() >= MIN_PER_YEAR * days / 365
        vals.append(R.sum() / max(max_dd(R), 1.0))
    if not vals:
        return -np.inf, False
    return float(0.5 * np.mean(vals) + 0.5 * np.min(vals)), bool(ok)


# --------------------------------------------------------------------------- walk-forward
def walk_forward(book: Book, end_ns: int, log=print) -> dict:
    R = rules()
    t = book.t
    t0 = pd.to_datetime(t[0], utc=True)
    q_end = pd.Period(pd.to_datetime(end_ns - 1, utc=True).tz_localize(None), "Q")
    quarters = pd.period_range(WF_START, q_end, freq="Q")
    chosen, conf_thr_q = [], {}
    for q in quarters:
        qs = pd.Timestamp(q.start_time, tz="UTC")
        past = t < qs.value
        thr = {p: float(np.quantile(book.conf[past], p / 100)) for p in (33, 50, 67)}
        conf_thr_q[str(q)] = thr
        best, best_s = "base", -np.inf
        rows = []
        for name, rule in R.items():
            keep, _ = book.select(lambda k, c, r=rule: allow(r, c, thr), upto_ns=qs.value)
            sc, ok = score_past(trades_of(book, keep), t0, qs)
            rows.append((name, sc, ok))
            if ok and sc > best_s:
                best, best_s = name, sc
        base_sc = next(s for n, s, _ in rows if n == "base")
        chosen.append({"quarter": str(q), "rule": best, "score": best_s, "base score": base_sc,
                       "conf threshold q50": thr[50]})
    C = pd.DataFrame(chosen)
    rule_of_q = dict(zip(C["quarter"], C["rule"]))

    def decide(k, c):
        q = str(pd.Period(pd.to_datetime(t[k], utc=True).tz_localize(None), "Q"))
        if q not in rule_of_q:
            return True                                      # before 2023Q1: same as base
        return allow(R[rule_of_q[q]], c, conf_thr_q[q])

    keep, _ = book.select(decide, upto_ns=end_ns)
    return {"chosen": C, "keep": keep}


def walk_forward_logit(book: Book, end_ns: int) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    keep0, stacked = book.select(lambda k, c: True, upto_ns=end_ns)
    X = pd.DataFrame([c for _, c in stacked])[LOGIT_FEATS].fillna(0.0)
    ks = np.array([k for k, _ in stacked])
    y = (book.S.R.to_numpy()[ks] > 0).astype(int)
    t = book.t
    models = {}
    for q in pd.period_range(WF_START, pd.Period(pd.to_datetime(end_ns - 1, utc=True).tz_localize(None), "Q"), freq="Q"):
        qs = pd.Timestamp(q.start_time, tz="UTC").value
        m = book.ex[ks] < qs                                  # only trades closed before the quarter (outcome known)
        if m.sum() < 50 or len(set(y[m])) < 2:
            models[str(q)] = None
            continue
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(X[m], y[m])
        models[str(q)] = (mdl, float(y[m].mean()))

    def decide(k, c):
        q = str(pd.Period(pd.to_datetime(t[k], utc=True).tz_localize(None), "Q"))
        mm = models.get(q)
        if mm is None:
            return True
        mdl, base_rate = mm
        p = mdl.predict_proba(pd.DataFrame([{f: c[f] for f in LOGIT_FEATS}]).fillna(0.0))[0, 1]
        return p >= base_rate

    keep, _ = book.select(decide, upto_ns=end_ns)
    return {"keep": keep, "n_models": sum(v is not None for v in models.values())}


# --------------------------------------------------------------------------- report
def stats(T: pd.DataFrame, cfg) -> dict:
    if T.empty:
        return {"trades": 0}
    s = st.summarize(T, st.equity_curve(T, cfg.risk_per_trade))
    return {"trades": s["trades"], "win rate": s["win_rate"], "R/trade": s["R_per_trade"], "total R": s["total_R"],
            "max DD R": s["max_dd_R"], "R/DD": s["total_R"] / max(s["max_dd_R"], 1e-9),
            "equity x": s.get("equity_multiple"), "max DD % equity": s.get("max_dd_pct"), "neg quarters": s["negative_quarters"]}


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
    feat = ev.feature_table(D)
    c5_t = pd.to_datetime(D.d5["timestamp"], utc=True).dt.tz_convert(None).astype("datetime64[ns]").astype("int64").to_numpy()
    c5_c = D.d5["close"].to_numpy(float)
    dev_end = st._ns(cfg.dev_end)
    W = pd.read_csv(V2 / "walkforward_signals.csv")
    start_recent = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    P_dev, P_test = ev.load_P(D, cfg, "dev", say), ev.load_P(D, cfg, "test", say)

    def rows_for(suffix=""):
        rd = ev.signal_rows(P_dev, cfg, suffix)
        rt = ev.signal_rows(P_test, cfg, suffix)
        rd = rd[rd.t_ns < dev_end]
        rt = rt[(rt.t_ns >= dev_end) & (rt.t_ns < start_recent.value)]
        pu, ptc = f"p_up{suffix}", f"p_touch{suffix}"
        R = pd.concat([rd, rt], ignore_index=True)
        R["p_up"], R["p_touch"] = R[pu] if pu in R else R.p_up, R[ptc] if ptc in R else R.p_touch
        return R[["t_ns", "b", "side", "sample", "p_up", "p_touch"]]

    # signals of the new period from the bundle (ensemble)
    import backtest_recent as br
    b = st.load_bundle(str(V2 / "models_final.joblib"))
    pos = pd.read_csv(cfg.positioning_csv, usecols=["open_time_ms", "m_ok"])
    pos_end = int(pos.open_time_ms[pos.m_ok == 1].max()) * 1_000_000
    t_all = D.ds.timestamp_ns.astype(np.int64)
    new = np.flatnonzero((t_all >= start_recent.value) & (t_all + H_NS <= pos_end + M5))
    pt, pu = br.predict(b, D, new)
    Pn = pd.DataFrame({"t_ns": t_all[new], "p_touch": pt, "p_up": pu})
    Hb = b["history"][["t_ns", "p_touch", "p_up"]]
    Sn = br.signals_from(pd.concat([Hb[Hb.t_ns < start_recent.value], Pn]), Pn.t_ns.to_numpy(np.int64), cfg)
    Sn = Sn[Sn.signal].copy()
    Sn["sample"] = new[np.searchsorted(t_all[new], Sn.t_ns.to_numpy())]
    Sn["b"] = D.ds.barrier_pct[Sn["sample"].to_numpy()]
    rows = pd.concat([rows_for(), Sn[["t_ns", "b", "side", "sample", "p_up", "p_touch"]]], ignore_index=True)
    rows = rows.sort_values("t_ns").reset_index(drop=True)
    S = st.simulate(D, rows, cfg)
    book = Book(S, c5_t, c5_c, feat, cfg)
    end_ns = int(book.t[-1]) + 1

    # check: rule base = select_trades; reproduce test 2025 -> 2026-10-08 (376 trades, 80.45R)
    k_base, _ = book.select(lambda k, c: True)
    same = bool((k_base == st.select_trades(book.S, cfg.max_positions, cfg.min_gap_bars)).all())
    Tb = trades_of(book, k_base)
    m = (Tb.t_ns >= dev_end) & (Tb.t_ns < start_recent.value)
    say(f"Check: rule base = select_trades: {same}; test 2025 -> 2026-10-08: {int(m.sum())} trades, "
        f"{Tb.R[m].sum():.2f}R (backtest_trades.csv: 376 trades, 80.45R)")
    if a.check_only:
        return

    # ---------------- walk-forward (ensemble)
    wf = walk_forward(book, end_ns, say)
    lg = walk_forward_logit(book, end_ns)
    C = wf["chosen"]
    C.to_csv(OUT / "chosen.csv", index=False)
    say("\n== Rule selected each quarter (uses only data before the quarter)")
    say(C.round(3).to_string(index=False))
    say(f"Logit branch: {lg['n_models']} quarters with a model")

    oos0 = pd.Timestamp(WF_START.start_time, tz="UTC").value
    periods = {"OOS 2023Q1 -> end": (oos0, end_ns), "2023-2024 (dev)": (oos0, dev_end),
               "2025 -> 2026-10-08 (test)": (dev_end, start_recent.value), "2026-10-08 -> end (new)": (start_recent.value, end_ns)}
    res = []
    for name, keep in (("base", k_base), ("walk-forward rule", wf["keep"]), ("walk-forward logit", lg["keep"])):
        T = trades_of(book, keep)
        T.to_csv(OUT / f"trades_{name.replace(' ', '_')}.csv", index=False)
        for per, (a0, a1) in periods.items():
            X = T[(T.t_ns >= a0) & (T.t_ns < a1)].reset_index(drop=True)
            res.append({"variant": name, "phase": per, **stats(X, cfg)})
        yy = T[T.t_ns >= oos0]
        for y, g in yy.groupby(pd.to_datetime(yy.t_ns, utc=True).dt.year):
            res.append({"variant": name, "phase": f"year {y}", **stats(g.reset_index(drop=True), cfg)})
    O = pd.DataFrame(res)
    O.to_csv(OUT / "oos.csv", index=False)
    for per in O["phase"].unique():
        say(f"\n== {per}")
        say(O[O["phase"] == per].drop(columns="phase").round(3).to_string(index=False))

    # ---------------- per seed (until 2026-10-08)
    srows = []
    for s in cfg.seeds:
        rs = rows_for(f"_s{s}").sort_values("t_ns").reset_index(drop=True)
        bs = Book(st.simulate(D, rs, cfg), c5_t, c5_c, feat, cfg)
        e = start_recent.value
        kb, _ = bs.select(lambda k, c: True, upto_ns=e)
        kw = walk_forward(bs, e, lambda *x: None)["keep"]
        kl = walk_forward_logit(bs, e)["keep"]
        for name, kk in (("base", kb), ("walk-forward rule", kw), ("walk-forward logit", kl)):
            T = trades_of(bs, kk)
            T = T[T.t_ns >= oos0].reset_index(drop=True)
            srows.append({"seed": s, "variant": name, **stats(T, cfg)})
        print(f"  seed {s} done")
    SD = pd.DataFrame(srows)
    SD.to_csv(OUT / "seeds.csv", index=False)
    agg = SD.groupby("variant").agg(**{"R/trade mean": ("R/trade", "mean"), "R/trade worst": ("R/trade", "min"),
                                        "total R mean": ("total R", "mean"), "max DD R mean": ("max DD R", "mean"),
                                        "R/DD mean": ("R/DD", "mean"), "R/DD worst": ("R/DD", "min")})
    say("\n== Per 5 seeds, OOS 2023Q1 -> 2026-10-08")
    say(agg.round(3).to_string())
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

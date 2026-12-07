"""Evaluate the LLM's 7-day market-regime predictions against the true labels and against non-LLM baselines (B0).

Run from the BTC_PIPELINE root:
    python llm_branch/llm/evaluate.py                       # main model (LLM_MODEL), every period that has data
    python llm_branch/llm/evaluate.py --model claude-haiku-4-5-20251001   # re-score the old Claude runs

B0 baselines:
  B0_majority  always predicts the most common label of the 365 days before the period
  B0_momentum  follows the past 7-day direction: z_past = log(C[D]/C[D-7]) / sigma7(D), threshold +-0.5 like the labels
  B0_xgb       sum of the directions of the XGBoost H1 signals over the past 7 days (>0 up, <0 down, 0 unclear)
Metrics: accuracy, macro-F1, Brier (3 classes), directional hit rate (only days where both the prediction and the truth are up/down),
mean z by predicted label. 95% confidence intervals: week-block bootstrap (days in the same ISO week are resampled together,
because the 7-day labels of consecutive days overlap). Paired comparisons use exactly the days both arms have.
Output: historical_data/llm/eval/<model>/{metrics.csv, comparisons.csv, daily.csv, report.txt}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import data  # noqa: E402

LAB = list(data.LABELS)                    # up, down, unclear
SIGNALS = data.ROOT / "artifacts" / "1h_strategy_v2" / "walkforward_signals.csv"
EVAL = data.HIST / "llm" / "eval"
N_BOOT = 2000
COMPARISONS = [("E1", "B0_majority"), ("E1", "B0_momentum"), ("E1", "B0_xgb"), ("E0", "B0_momentum"),
               ("E2", "E1"), ("E3", "E1"), ("E3", "E2"), ("E4", "E0"), ("E4", "E1"), ("E5", "E1"), ("E6", "E1")]


# --------------------------------------------------------------------------- aggregating calls
def onehot_prob(regime: str | None, conf: float | None) -> np.ndarray:
    if regime not in LAB:
        return np.full(3, 1 / 3)
    c = 0.5 if conf is None or not np.isfinite(conf) else float(conf)
    p = np.full(3, (1 - c) / 2)
    p[LAB.index(regime)] = c
    return p


def aggregate_runs(R: pd.DataFrame) -> pd.DataFrame:
    """R: the rows of one arm (day, repeat, regime, confidence, parse_ok). Per day: majority label (tie -> unclear),
    probability = mean over the calls, n_calls, agree = all calls gave the same label. A malformed answer = unclear with a uniform probability."""
    rows = []
    for day, G in R.groupby("day", sort=True):
        regs = [r if ok else "unclear" for r, ok in zip(G.regime, G.parse_ok)]
        cnt = pd.Series(regs).value_counts()
        top = cnt[cnt == cnt.max()].index.tolist()
        pred = top[0] if len(top) == 1 else "unclear"
        P = np.mean([onehot_prob(r if ok else None, c) for r, c, ok in zip(G.regime, G.confidence, G.parse_ok)], 0)
        rows.append({"day": pd.Timestamp(day, tz="UTC"), "pred": pred, "p_up": P[0], "p_down": P[1],
                     "p_unclear": P[2], "n_calls": len(G), "n_bad": int((~G.parse_ok.astype(bool)).sum()),
                     "agree": len(cnt) == 1})
    return pd.DataFrame(rows).set_index("day")


def latest_only(R: pd.DataFrame) -> pd.DataFrame:
    """For each (day, repeat) keep only the latest call (when the prompt changes, the old result is replaced)."""
    if "called_at" not in R:
        return R
    return R.sort_values("called_at").drop_duplicates(["day", "repeat"], keep="last")


def load_runs(model_id: str) -> dict[str, pd.DataFrame]:
    out = {}
    d = data.HIST / "llm" / "runs" / model_id
    for p in sorted(d.glob("*.jsonl")) if d.exists() else []:
        with p.open(encoding="utf-8") as fh:
            R = pd.DataFrame([json.loads(l) for l in fh if l.strip()])
        if len(R):
            R = latest_only(R)
            R["confidence"] = pd.to_numeric(R.confidence, errors="coerce")
            out[p.stem] = aggregate_runs(R)
    return out


# --------------------------------------------------------------------------- B0 baselines
def _z_label(z: pd.Series, k: float = data.K_LABEL) -> pd.Series:
    out = pd.Series(np.where(z > k, "up", np.where(z < -k, "down", "unclear")), index=z.index, dtype=object)
    out[z.isna()] = None
    return out


def momentum_baseline(L: pd.DataFrame) -> pd.Series:
    c = L.close
    z = np.log(c / c.shift(7, freq="1D").reindex(c.index)) / L.sigma7
    return _z_label(z)


def xgb_baseline(days: pd.DatetimeIndex, signals: pd.DataFrame, data_end: pd.Timestamp) -> pd.Series:
    """signals: column t (UTC, signal hour), side (+1/-1). data_end: last hour of the signals file (after that -> None)."""
    t = signals.t.sort_values()
    s = signals.loc[t.index, "side"].to_numpy()
    tv = t.dt.tz_convert(None).to_numpy()
    out = []
    for D in days:
        if D > data_end:
            out.append(None)
            continue
        a = np.searchsorted(tv, (D - data.WINDOW).tz_convert(None).to_datetime64())
        b = np.searchsorted(tv, D.tz_convert(None).to_datetime64())
        v = s[a:b].sum()
        out.append("up" if v > 0 else ("down" if v < 0 else "unclear"))
    return pd.Series(out, index=days, dtype=object)


def load_signals(path: Path = SIGNALS) -> tuple[pd.DataFrame, pd.Timestamp]:
    S = pd.read_csv(path, usecols=["timestamp", "side", "signal"])
    end = pd.to_datetime(S.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    S = S[S.signal.astype(bool)]
    return pd.DataFrame({"t": pd.to_datetime(S.timestamp, utc=True).dt.tz_convert("UTC").reset_index(drop=True)
                         + pd.Timedelta(hours=1),            # the signal exists once the 1h candle closes
                         "side": S.side.to_numpy()}).astype({"side": int}), end


def climatology(L: pd.DataFrame, start: pd.Timestamp) -> tuple[str, np.ndarray]:
    h = L.label[(L.index < start) & (L.index >= start - pd.Timedelta(days=365))].dropna()
    freq = h.value_counts(normalize=True).reindex(LAB).fillna(0).to_numpy()
    return LAB[int(freq.argmax())], freq


# --------------------------------------------------------------------------- metrics
def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    f = []
    for c in LAB:
        tp = np.sum((p == c) & (y == c))
        fp, fn = np.sum((p == c) & (y != c)), np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def metrics(y: np.ndarray, pred: np.ndarray, P: np.ndarray | None = None) -> dict:
    y, pred = np.asarray(y, object), np.asarray(pred, object)
    d = (np.isin(pred, ["up", "down"])) & (np.isin(y, ["up", "down"]))
    out = {"n": int(len(y)), "accuracy": float(np.mean(y == pred)) if len(y) else np.nan, "macro_f1": macro_f1(y, pred),
           "dir_hit": float(np.mean(y[d] == pred[d])) if d.any() else np.nan, "n_dir": int(d.sum()),
           "share_up": float(np.mean(pred == "up")), "share_down": float(np.mean(pred == "down")),
           "share_unclear": float(np.mean(pred == "unclear"))}
    if P is not None:
        Y = np.stack([(y == c).astype(float) for c in LAB], 1)
        out["brier"] = float(np.mean(np.sum((P - Y) ** 2, 1)))
    return out


def week_blocks(days: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(days.tz_convert(None).to_period("W").astype(str))


def boot_ci(days: pd.DatetimeIndex, fn, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """fn(idx) -> number; week-block bootstrap."""
    wk = week_blocks(days)
    uw, inv = np.unique(wk, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uw))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        vals.append(fn(idx))
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    return (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if len(v) else (np.nan, np.nan)


def paired(days, y, a, b, n_boot=N_BOOT, seed=0) -> dict:
    """Difference in accuracy and macro-F1 of a versus b on the same days; week-block bootstrap CI; one-sided p = P(difference <= 0)."""
    y, a, b = map(lambda x: np.asarray(x, object), (y, a, b))
    out = {"n": len(y), "d_accuracy": float(np.mean(a == y) - np.mean(b == y)),
           "d_macro_f1": macro_f1(y, a) - macro_f1(y, b)}
    wk = week_blocks(days)
    uw, inv = np.unique(wk, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uw))]
    rng = np.random.default_rng(seed)
    da, df = [], []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        da.append(np.mean(a[idx] == y[idx]) - np.mean(b[idx] == y[idx]))
        df.append(macro_f1(y[idx], a[idx]) - macro_f1(y[idx], b[idx]))
    da, df = np.asarray(da), np.asarray(df)
    out.update({"acc_lo": float(np.quantile(da, 0.025)), "acc_hi": float(np.quantile(da, 0.975)),
                "p_acc": float(np.mean(da <= 0)), "f1_lo": float(np.quantile(df, 0.025)),
                "f1_hi": float(np.quantile(df, 0.975)), "p_f1": float(np.mean(df <= 0)), "n_weeks": len(uw)})
    return out


# --------------------------------------------------------------------------- run
def split_of_days(days: pd.DatetimeIndex, model_id: str) -> pd.Series:
    return pd.Series([config.split_of(d, model_id) for d in days], index=days)


def evaluate_model(model_id: str, L: pd.DataFrame, signals: tuple | None, n_boot: int = N_BOOT):
    runs = load_runs(model_id)
    if not runs:
        raise SystemExit(f"No results yet in {data.HIST / 'llm' / 'runs' / model_id}")
    allday = sorted(set().union(*[set(R.index) for R in runs.values()]))
    days = pd.DatetimeIndex(allday)
    split = split_of_days(days, model_id)
    mom = momentum_baseline(L)
    xgb = xgb_baseline(days, *signals) if signals is not None else pd.Series(None, index=days, dtype=object)
    daily = pd.DataFrame({"split": split, "label": L.label.reindex(days), "z": L.z.reindex(days),
                          "B0_momentum": mom.reindex(days), "B0_xgb": xgb})
    for arm, R in runs.items():
        daily[arm] = R.pred.reindex(days)
    probs = {arm: R[["p_up", "p_down", "p_unclear"]].reindex(days) for arm, R in runs.items()}
    rows, comps = [], []
    for sp in ("leak", "dev", "test"):
        S = daily[(daily.split == sp) & daily.label.notna()]
        if S.empty:
            continue
        maj, freq = climatology(L, S.index.min())
        S = S.assign(B0_majority=maj)
        cols = ["B0_majority", "B0_momentum", "B0_xgb"] + sorted(runs)
        for c in cols:
            M = S[S[c].notna()]
            if M.empty:
                continue
            P = (probs[c].loc[M.index].to_numpy() if c in probs
                 else np.tile(freq, (len(M), 1)) if c == "B0_majority" else None)
            r = {"split": sp, "arm": c, **metrics(M.label.to_numpy(), M[c].to_numpy(), P),
                 "start": f"{M.index.min():%Y-%m-%d}", "end": f"{M.index.max():%Y-%m-%d}"}
            y, p = M.label.to_numpy(object), M[c].to_numpy(object)
            r["acc_lo"], r["acc_hi"] = boot_ci(M.index, lambda i: np.mean(y[i] == p[i]), n_boot)
            r["f1_lo"], r["f1_hi"] = boot_ci(M.index, lambda i: macro_f1(y[i], p[i]), n_boot)
            for g in LAB:
                r[f"z_mean_pred_{g}"] = float(M.z[M[c] == g].mean()) if (M[c] == g).any() else np.nan
            if c in runs:
                R = runs[c].loc[M.index]
                r["agree_all_calls"] = float(R.agree.mean())
                r["bad_calls"] = int(R.n_bad.sum())
            rows.append(r)
        for a, b in COMPARISONS:
            if a not in S or b not in S:
                continue
            M = S[S[a].notna() & S[b].notna()]
            if len(M) < 14:
                continue
            comps.append({"split": sp, "a": a, "b": b, **paired(M.index, M.label, M[a], M[b], n_boot)})
    return pd.DataFrame(rows), pd.DataFrame(comps), daily


def leak_vs_test(daily: pd.DataFrame, arm: str = "E1", n_boot: int = N_BOOT) -> dict | None:
    """E7: accuracy of E1 in the leak period minus the test period (unpaired), with a week-block bootstrap CI for each part."""
    out = {}
    for sp in ("leak", "test"):
        S = daily[(daily.split == sp) & daily.label.notna() & daily.get(arm, pd.Series(dtype=object)).notna()]
        if len(S) < 14:
            return None
        out[sp] = S
    rng = np.random.default_rng(1)
    acc = {}
    for sp, S in out.items():
        y, p = S.label.to_numpy(object), S[arm].to_numpy(object)
        wk = week_blocks(S.index)
        uw, inv = np.unique(wk, return_inverse=True)
        groups = [np.flatnonzero(inv == i) for i in range(len(uw))]
        acc[sp] = np.array([np.mean((y == p)[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])])
                            for _ in range(n_boot)])
    d = acc["leak"] - acc["test"]
    return {"acc_leak": float((out["leak"].label == out["leak"][arm]).mean()),
            "acc_test": float((out["test"].label == out["test"][arm]).mean()),
            "d": float((out["leak"].label == out["leak"][arm]).mean() - (out["test"].label == out["test"][arm]).mean()),
            "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975)), "p_leak_le_test": float(np.mean(d <= 0)),
            "n_leak": len(out["leak"]), "n_test": len(out["test"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--ref-model", default=None, help="compare this model's E1 with the reference model on the common days")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    m = a.model or config.model()
    ref = a.ref_model or config.ref_model()
    pd.set_option("display.width", 250, "display.max_columns", 40)
    L = data.make_labels(data.daily_close(data.load_5m_close()))
    sig = load_signals() if SIGNALS.exists() else None
    T, C, daily = evaluate_model(m, L, sig, a.n_boot)
    out = EVAL / m
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "metrics.csv", index=False)
    C.to_csv(out / "comparisons.csv", index=False)
    daily.to_csv(out / "daily.csv")
    lines = [f"Model {m}. Label: z = r7/sigma7, threshold +-{data.K_LABEL}. 95% CI via week-block bootstrap ({a.n_boot} resamples)."]
    show = ["split", "arm", "n", "start", "end", "accuracy", "acc_lo", "acc_hi", "macro_f1", "f1_lo", "f1_hi", "brier",
            "dir_hit", "n_dir", "share_up", "share_down", "share_unclear", "z_mean_pred_up", "z_mean_pred_down",
            "agree_all_calls", "bad_calls"]
    lines += ["\n== Metrics by period", T[[c for c in show if c in T]].round(3).to_string(index=False)]
    if len(C):
        lines += ["\n== Paired comparison (a - b, same days)", C.round(3).to_string(index=False)]
    lv = leak_vs_test(daily, "E1", a.n_boot)
    if lv:
        lines += ["\n== E7: E1 in the leak period vs. test (accuracy leak - test)",
                  "  " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in lv.items())]
    if ref and ref != m and (data.HIST / "llm" / "runs" / ref / "E1.jsonl").exists() and "E1" in daily:
        Rr = load_runs(ref).get("E1")
        common = daily.index[daily.E1.notna() & daily.label.notna()].intersection(Rr.index)
        if len(common) >= 14:
            pc = paired(common, daily.label.loc[common], daily.E1.loc[common], Rr.pred.loc[common], a.n_boot)
            lines += [f"\n== E1: {m} - {ref} on {len(common)} common days ({common.min():%Y-%m-%d} -> {common.max():%Y-%m-%d})",
                      "  " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in pc.items())]
    rep = "\n".join(lines)
    (out / "report.txt").write_text(rep, encoding="utf-8")
    print(rep)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()

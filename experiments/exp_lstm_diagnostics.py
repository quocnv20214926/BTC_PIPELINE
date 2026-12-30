"""Does the direction LSTM learn a real relation or the noise of its training data, and what does it use? Seed 1000, all quarters.
  1. fit gap      log-loss and AUC on train / early-stopping / calibration / evaluation hours, LSTM next to XGBoost
  2. null test    the LSTM trained on labels rotated by at least 30 days (same class shares and autocorrelation, no relation to the
                  features) must lose the AUC and the trading result of the real one
  3. permutation  loss of AUC when one feature, or a whole group, is shuffled (LSTM and XGBoost)
  4. history      AUC when the LSTM sees only the last k hours of its 24-hour sequence
  5. causality    changing the features after hour t, or before the sequence, must not change the prediction at t
Trains models (GPU recommended, about one hour); nothing in the fold cache or the live bundle changes.

    python experiments/exp_lstm_diagnostics.py
Output: artifacts/1h_strategy_v2/exp_lstm_overfit/{gap_by_quarter, null_test, permutation_importance, history_ablation}.csv, report.txt
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import exp_common as cm
import nn_models as nm
import strategy_h1 as st

OUT = cm.V2 / "exp_lstm_overfit"
SEED, MIN_SHIFT = 1000, 30 * 24
N_DIRECTIONAL = 20                     # the first 20 direction features are price / flow, the other 17 positioning


class Diagnostics:
    def __init__(self, D, cfg):
        self.D, self.cfg, self.lstm = D, cfg, replace(cfg, model_kind="lstm", nn_params={})
        lab = D.ds.labels
        self.y = st.direction_labels(D.ds)
        self.touched, self.up_first = (lab["y_touch"] == 1) & (lab["first"] != 0), lab["first"] == 1
        self.models = {}
        for phase in ("dev", "test"):
            for q in st.quarters(cfg, phase, D):
                sp = st.fold_split(D, q, cfg)
                self.models[str(q)] = {"phase": phase, "sp": sp, "lstm": nm.fit_direction_nn(D, sp, self.lstm, SEED),
                                       "xgb": st.fit_direction(D, sp, cfg, SEED)}
        self.val = [q for q, m in self.models.items() if m["phase"] == "test"]

    # ----------------------------------------------------------------- metrics on the hours idx
    def log_loss(self, pr, idx) -> float:
        return float(-np.mean(np.log(np.clip(pr[np.arange(len(idx)), self.y[idx]], 1e-7, 1))))

    def auc(self, pr, idx) -> float:
        ok = self.touched[idx]
        return float(roc_auc_score(self.up_first[idx][ok], (0.5 + 0.5 * (pr[:, 1] - pr[:, 2]))[ok])) if ok.sum() > 50 else np.nan

    def proba(self, q: str, kind: str, idx, X=None):
        m = self.models[q]
        if kind == "LSTM":
            return m["lstm"].predict_proba(idx) if X is None else m["lstm"].predict_proba(idx, Z=m["lstm"].prep.transform(X))
        model, best = m["xgb"]
        return model.predict_proba((self.D.xd if X is None else X)[idx], iteration_range=(0, best))

    # ----------------------------------------------------------------- 1. fit gap
    def fit_gap(self) -> pd.DataFrame:
        return pd.DataFrame([{"phase": m["phase"], "quarter": q, "model": k, "hours": part, "log_loss": self.log_loss(pr, m["sp"][part]),
                              "auc": self.auc(pr, m["sp"][part])}
                             for q, m in self.models.items() for part in ("train", "es", "cal", "test") for k in ("LSTM", "XGB")
                             for pr in [self.proba(q, k, m["sp"][part])]])

    # ----------------------------------------------------------------- 2. null test
    def fit_rotated(self, sp: dict, shift_train: int, shift_es: int):
        D, tr, es = self.D, sp["train"], sp["es"]
        prep = nm.Prep().fit(D.xd[tr])
        m = nm.NNClassifier("lstm", nm.make_params("lstm", {}), 3, SEED, device=self.lstm.nn_device, threads=self.lstm.nn_threads)
        m.fit(prep.transform(D.xd), D.ds.timestamp_ns, tr, np.roll(self.y[tr], shift_train), es, np.roll(self.y[es], shift_es))
        return m

    def null_test(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(0)
        scores, aucs = {"LSTM": {}, "null 0": {}, "null 1": {}}, []
        for q in self.val:
            m, sp = self.models[q], self.models[q]["sp"]
            fits = {"LSTM": m["lstm"]}
            for k in ("null 0", "null 1"):
                a = int(rng.integers(MIN_SHIFT, len(sp["train"]) - MIN_SHIFT))
                b = int(rng.integers(MIN_SHIFT, max(len(sp["es"]) - MIN_SHIFT, MIN_SHIFT + 1))) % len(sp["es"])
                fits[k] = self.fit_rotated(sp, a, b)
            for k, model in fits.items():
                scores[k][q] = nm.scores(model.predict_proba(sp["window"]))[0]
                aucs.append({"quarter": q, "labels": k, "auc": self.auc(model.predict_proba(sp["test"]), sp["test"])})
        base = st.walk_forward(self.D, replace(self.cfg, model_kind="xgb"), "test")[0]
        rows = []
        for k, by_quarter in scores.items():
            P = base.copy()
            for c in [c for c in P.columns if c == "p_up" or c.startswith("p_up_s")]:
                P[c] = np.concatenate([by_quarter[q] for q in P.fold.unique()])
            for how, X in (("LSTM alone", P), ("50/50 with XGB", st.blend_direction({"xgb": base, "lstm": P}, {"xgb": .5, "lstm": .5}))):
                s = st.evaluate(self.D, X, self.cfg, "test")["summary"]
                rows.append({"labels": k, "direction": how, "trades": s["trades"], "R_per_trade": s["R_per_trade"],
                             "win_rate": s["win_rate"], "max_dd_pct": s["max_dd_pct"]})
        return pd.DataFrame(aucs), pd.DataFrame(rows)

    # ----------------------------------------------------------------- 3. permutation importance, 4. history, 5. causality
    def mean_scores(self, kind: str, X=None) -> np.ndarray:
        return np.nanmean([(self.auc(pr, idx), self.log_loss(pr, idx)) for q in self.val for idx in [self.models[q]["sp"]["test"]]
                           for pr in [self.proba(q, kind, idx, X)]], axis=0)

    def permutation(self) -> pd.DataFrame:
        D, names = self.D, list(self.D.dir_names)
        order = np.random.default_rng(1).permutation(len(D.xd))
        ref = {k: self.mean_scores(k) for k in ("LSTM", "XGB")}
        targets = {n: [i] for i, n in enumerate(names)}
        targets |= {"[group] price and flow": list(range(N_DIRECTIONAL)), "[group] positioning": list(range(N_DIRECTIONAL, len(names)))}
        rows = []
        for name, cols in targets.items():
            X = D.xd.copy()
            X[:, cols] = X[order][:, cols]
            r = {k: self.mean_scores(k, X) for k in ref}
            rows.append({"feature": name, **{f"{k} AUC loss": ref[k][0] - r[k][0] for k in r},
                         **{f"{k} log-loss increase": r[k][1] - ref[k][1] for k in r}})
        return pd.DataFrame(rows).sort_values("LSTM AUC loss", ascending=False)

    def history(self) -> pd.DataFrame:
        rows = []
        for k in (1, 2, 3, 6, 12, 24):
            v = [(self.auc(pr, idx), self.log_loss(pr, idx)) for q in self.val for idx in [self.models[q]["sp"]["test"]]
                 for pr in [self.models[q]["lstm"].predict_proba(idx, keep_last=k)]]
            rows.append({"hours seen": k, **dict(zip(("auc", "log_loss"), np.nanmean(v, axis=0)))})
        return pd.DataFrame(rows)

    def causality(self) -> pd.Series:
        """Largest change of the predicted probabilities at hour i; the first two must be 0, the last must not."""
        m = self.models[self.val[3]]
        lstm, test = m["lstm"], m["sp"]["test"]
        i = int(test[len(test) // 2])
        Z0 = lstm.prep.transform(self.D.xd)
        p0, out = lstm.predict_proba([i], Z=Z0)[0], {}
        for name, rows in (("after t", np.arange(i + 1, i + 201)), ("before the sequence", np.arange(i - 100, i - 29)),
                           ("inside the sequence", np.array([i - 5]))):
            Z = Z0.copy()
            Z[rows] = np.random.default_rng(0).normal(size=Z[rows].shape)
            out[name] = float(np.abs(lstm.predict_proba([i], Z=Z)[0] - p0).max())
        return pd.Series(out)


def main():
    say = cm.start(OUT)
    cfg = cm.locked_config()
    d = Diagnostics(st.build(cfg, log=say), cfg)
    G = d.fit_gap()
    G.to_csv(OUT / "gap_by_quarter.csv", index=False)
    say("\n== 1. Fit gap\n" + G.pivot_table(index=["model", "phase"], columns="hours", values=["auc", "log_loss"]).round(4).to_string())
    A, N = d.null_test()
    N.to_csv(OUT / "null_test.csv", index=False)
    say("\n== 2. Null test\n" + A.groupby("labels").auc.mean().round(4).to_string() + "\n" + N.round(3).to_string(index=False))
    for title, name, T in (("3. Permutation importance", "permutation_importance", d.permutation()),
                           ("4. Hours of history", "history_ablation", d.history())):
        T.to_csv(OUT / f"{name}.csv", index=False)
        say(f"\n== {title}\n" + T.round(4).to_string(index=False))
    say("\n== 5. Causality: largest change of the prediction at t\n" + d.causality().to_string())
    say.save()


if __name__ == "__main__":
    main()

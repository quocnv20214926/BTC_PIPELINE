"""Two deep learning models replacing XGBoost in the H1 strategy (touch + Direction): TabM and LSTM.

Both use EXACTLY the same data, features, labels, walk-forward folds, time weights (touch), temperature calibration (touch) and
early stopping on the es set as XGBoost (strategy_h1.fit_fold), for a fair comparison. Selected via StrategyConfig.model_kind.

TabM (Gorishniy et al., ICLR 2025, "TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"):
  MLP + BatchEnsemble. Each linear layer has a shared W and per-member vectors r_i, s_i, b_i for member i:
  y_i = ((x_i * r_i) @ W) * s_i + b_i. k members train simultaneously (loss = mean cross-entropy over members),
  prediction = mean probability. Input: features of candle t (same as XGBoost).
LSTM: the input is the sequence of features of the last seq_len candles (t - seq_len + 1 .. t), using only past candles known at t;
  missing candles (start of data / gaps) = 0 and the flag channel = 0. Multi-layer LSTM -> last state -> linear layer.

Preprocessing (learned only on the fold's train set): NaN / inf -> median + missing-flag columns, QuantileTransformer to a
normal distribution, clip ±5. Cross-entropy loss (touch: 2 classes, Direction: number of label classes), with sample weights.
Early stopping on the log-loss of predictions on the es set, keeping the weights of the best epoch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

import modelv2 as mv2

H_NS = 3600 * 10**9


@dataclass
class TabMParams:
    k: int = 16                 # number of BatchEnsemble members
    width: int = 256
    depth: int = 3
    dropout: float = 0.15
    lr: float = 1e-3
    weight_decay: float = 1e-3
    batch_size: int = 512
    max_epochs: int = 80
    patience: int = 8


@dataclass
class LSTMParams:
    seq_len: int = 24           # number of H1 candles in the input sequence
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.2
    in_proj: int = 64           # linear layer compressing features before the LSTM (0 = none)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    max_epochs: int = 60
    patience: int = 8            # measured in epochs
    # --- guard against stopping too early at epoch 1-2 / variance reduction (default = off, keeps the old behaviour exactly) ---
    eval_per_epoch: int = 1      # number of es evaluations per epoch (finer early stopping)
    lr_schedule: str = "none"    # none | cosine (linear warmup then cosine down to 5% lr)
    warmup_frac: float = 0.05    # fraction of total steps used for warmup (cosine)
    label_smoothing: float = 0.0
    ema: float = 0.0             # moving average of weights (e.g. 0.999); es is measured and saved with the EMA weights
    input_noise: float = 0.0     # Gaussian noise added to the (normalised) features during training
    input_dropout: float = 0.0   # probability of setting a feature = 0 (= median) during training
    n_models: int = 1            # bagging: number of models / seeds (seed + 7919 * j), prediction = mean


# new fields: dropped from the cache key when left at the default -> old caches remain usable
_NEW_DEFAULTS = {"eval_per_epoch": 1, "lr_schedule": "none", "warmup_frac": 0.05, "label_smoothing": 0.0, "ema": 0.0,
                 "input_noise": 0.0, "input_dropout": 0.0, "n_models": 1}


def make_params(kind: str, over: dict | None = None):
    P = {"tabm": TabMParams, "lstm": LSTMParams}[kind]
    return P(**(over or {}))


class Prep:
    """NaN -> median + missing flag, QuantileTransformer (normal), clip ±5. Fitted on the train rows."""

    def fit(self, X: np.ndarray):
        from sklearn.preprocessing import QuantileTransformer
        X = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
        self.med = np.nan_to_num(np.nanmedian(X, 0))
        self.nan_cols = np.where(np.isnan(X).any(0))[0]
        Z = np.where(np.isnan(X), self.med, X)
        self.qt = QuantileTransformer(n_quantiles=min(1000, len(Z)), output_distribution="normal",
                                      subsample=200_000, random_state=0).fit(Z)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
        m = np.isnan(X)
        Z = np.clip(self.qt.transform(np.where(m, self.med, X)), -5, 5)
        return np.hstack([Z, m[:, self.nan_cols]]).astype(np.float32)


def prep_to_arrays(prep: "Prep") -> dict:
    """Prep -> plain numpy arrays (to save without pickle). Rebuilt with prep_from_arrays giving identical results."""
    qt = prep.qt
    return {"med": np.asarray(prep.med, np.float64), "nan_cols": np.asarray(prep.nan_cols, np.int64),
            "quantiles": np.asarray(qt.quantiles_, np.float64), "references": np.asarray(qt.references_, np.float64),
            "n_quantiles": np.array([int(qt.n_quantiles_)], np.int64), "subsample": np.array([int(qt.subsample)], np.int64),
            "n_features": np.array([int(qt.n_features_in_)], np.int64)}


def prep_from_arrays(a: dict) -> "Prep":
    from sklearn.preprocessing import QuantileTransformer
    p = Prep()
    p.med, p.nan_cols = np.asarray(a["med"], np.float64), np.asarray(a["nan_cols"], np.int64)
    qt = QuantileTransformer(n_quantiles=int(a["n_quantiles"][0]), output_distribution="normal",
                             subsample=int(a["subsample"][0]), random_state=0)
    qt.n_quantiles_, qt.n_features_in_ = int(a["n_quantiles"][0]), int(a["n_features"][0])
    qt.quantiles_, qt.references_ = np.asarray(a["quantiles"], np.float64), np.asarray(a["references"], np.float64)
    p.qt = qt
    return p


def _torch():
    import torch
    from torch import nn
    return torch, nn


def _build_net(kind: str, d_in: int, n_out: int, p):
    torch, nn = _torch()

    class LinearBE(nn.Module):
        def __init__(self, a, b, k, random_r):
            super().__init__()
            self.W = nn.Parameter(torch.empty(a, b))
            nn.init.kaiming_uniform_(self.W.T, a=5 ** 0.5)
            r = torch.where(torch.rand(k, a) < 0.5, -1.0, 1.0) if random_r else torch.ones(k, a)
            self.r = nn.Parameter(r)
            self.s = nn.Parameter(torch.ones(k, b))
            bound = 1 / a ** 0.5
            self.b = nn.Parameter(torch.empty(k, b).uniform_(-bound, bound))

        def forward(self, x):                              # (B, k, a) -> (B, k, b)
            return ((x * self.r) @ self.W) * self.s + self.b

    class TabM(nn.Module):
        def __init__(self):
            super().__init__()
            self.k = p.k
            layers, a = [], d_in
            for i in range(p.depth):
                layers += [LinearBE(a, p.width, p.k, i == 0), nn.ReLU(), nn.Dropout(p.dropout)]
                a = p.width
            self.body = nn.Sequential(*layers)
            self.head = LinearBE(a, n_out, p.k, False)

        def forward(self, x):                              # (B, d) -> logits (B, k, C)
            return self.head(self.body(x.unsqueeze(1).expand(-1, self.k, -1)))

    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            d = d_in + 1                                   # + flag channel "candles with data"
            self.proj = nn.Sequential(nn.Linear(d, p.in_proj), nn.GELU()) if p.in_proj else nn.Identity()
            self.lstm = nn.LSTM(p.in_proj or d, p.hidden, num_layers=p.layers, batch_first=True,
                                dropout=p.dropout if p.layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Dropout(p.dropout), nn.Linear(p.hidden, n_out))

        def forward(self, x):                              # (B, L, d+1) -> logits (B, 1, C)
            out, _ = self.lstm(self.proj(x))
            return self.head(out[:, -1]).unsqueeze(1)

    return TabM() if kind == "tabm" else LSTMNet()


class NNClassifier:
    """fit(Z, ts_ns, tr, y_tr, es, y_es, w_tr) on the preprocessed matrix Z of ALL rows (in time order);
    predict_proba(idx) -> (n, C). TabM uses row idx; LSTM uses the sequence of seq_len rows ending at idx."""

    def __init__(self, kind: str, params, n_classes: int, seed: int, device: str = "auto", threads: int = 4):
        self.kind, self.p, self.C, self.seed = kind, params, n_classes, seed
        self.device, self.threads = device, threads

    def _dev(self):
        torch, _ = _torch()
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _batch(self, idx, keep_last: int | None = None):
        torch, _ = _torch()
        if self.kind == "tabm":
            return self.Zt[torch.as_tensor(idx, device=self.dev)]
        L = self.p.seq_len
        J = idx[:, None] + np.arange(-L + 1, 1)[None, :]
        Jc = np.clip(J, 0, None)
        ok = (J >= 0) & (self.ts[idx][:, None] - self.ts[Jc] <= (L - 1) * H_NS)
        if keep_last is not None and keep_last < L:                   # diagnostic: mask candles older than the last keep_last candles
            ok[:, :L - keep_last] = False
        Jt = torch.as_tensor(Jc, device=self.dev)
        okt = torch.as_tensor(ok, device=self.dev, dtype=torch.float32).unsqueeze(-1)
        return torch.cat([self.Zt[Jt] * okt, okt], dim=-1)

    def fit(self, Z, ts_ns, tr, y_tr, es, y_es, w_tr=None, verbose=False):
        import copy
        import math
        torch, nn = _torch()
        p = self.p
        g = lambda k, d: getattr(p, k, d)                                  # noqa: E731  (TabMParams has no new fields)
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.threads)
        rng = np.random.default_rng(self.seed)
        self.dev = self._dev()
        self.Zt = torch.as_tensor(Z, device=self.dev)
        self.ts = np.asarray(ts_ns, np.int64)
        tr, es = np.asarray(tr, np.int64), np.asarray(es, np.int64)
        yt = torch.as_tensor(np.asarray(y_tr, np.int64), device=self.dev)
        w = np.ones(len(tr), np.float32) if w_tr is None else np.asarray(w_tr, np.float32) / np.mean(w_tr)
        wt = torch.as_tensor(w, device=self.dev)
        y_es = np.asarray(y_es, np.int64)
        self.net = _build_net(self.kind, Z.shape[1], self.C, p).to(self.dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=p.lr, weight_decay=p.weight_decay)
        ce = nn.CrossEntropyLoss(reduction="none", label_smoothing=g("label_smoothing", 0.0))
        steps_ep = math.ceil(len(tr) / p.batch_size)
        n_eval = max(1, int(g("eval_per_epoch", 1)))
        eval_at = {round(steps_ep * (e + 1) / n_eval) for e in range(n_eval)}   # steps (within an epoch) at which es is measured
        sched = None
        if g("lr_schedule", "none") == "cosine":
            total, warm = steps_ep * p.max_epochs, max(1, int(g("warmup_frac", 0.05) * steps_ep * p.max_epochs))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm) if t < warm else
                                                      0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
        ema_d = float(g("ema", 0.0))
        ema_net = copy.deepcopy(self.net) if ema_d > 0 else None
        noise, idrop = float(g("input_noise", 0.0)), float(g("input_dropout", 0.0))
        patience = p.patience * n_eval
        best, best_state, bad, self.history, self.train_history = np.inf, None, 0, [], []
        stop = False
        for ep in range(p.max_epochs):
            self.net.train()
            perm = rng.permutation(len(tr))
            tot, seen = torch.zeros((), device=self.dev), 0
            for step, i in enumerate(range(0, len(tr), p.batch_size), start=1):
                b = perm[i:i + p.batch_size]
                x = self._batch(tr[b])
                if noise > 0 or idrop > 0:                                  # data augmentation: on features only
                    f = x[..., :-1] if self.kind == "lstm" else x
                    if noise > 0:
                        f = f + noise * torch.randn_like(f) * (x[..., -1:] if self.kind == "lstm" else 1.0)
                    if idrop > 0:
                        f = f * (torch.rand_like(f) >= idrop)
                    x = torch.cat([f, x[..., -1:]], dim=-1) if self.kind == "lstm" else f
                logits = self.net(x)                                        # (B, k, C)
                B, k, C = logits.shape
                yb = yt[torch.as_tensor(b, device=self.dev)]
                loss = ce(logits.reshape(B * k, C), yb.repeat_interleave(k)).reshape(B, k).mean(1)
                loss = (loss * wt[torch.as_tensor(b, device=self.dev)]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if sched is not None:
                    sched.step()
                if ema_net is not None:
                    with torch.no_grad():
                        for pe_, pn in zip(ema_net.parameters(), self.net.parameters()):
                            pe_.mul_(ema_d).add_(pn.detach(), alpha=1 - ema_d)
                tot, seen = tot + loss.detach() * len(b), seen + len(b)
                if step not in eval_at:
                    continue
                self.train_history.append(float(tot) / max(seen, 1))     # mean train loss since the previous evaluation (with dropout)
                tot, seen = torch.zeros((), device=self.dev), 0
                raw = self.net
                if ema_net is not None:
                    self.net = ema_net
                pe = np.clip(self.predict_proba(es)[np.arange(len(es)), y_es], 1e-7, 1)
                cur = self.net
                self.net = raw
                raw.train()
                ll = float(-np.mean(np.log(pe)))
                self.history.append(ll)
                if verbose:
                    print(self.kind, ep, step, round(ll, 5))
                if ll < best - 1e-5:
                    best, bad = ll, 0
                    best_state = {k_: v.detach().clone() for k_, v in cur.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience:
                        stop = True
                        break
            if stop:
                break
        self.net.load_state_dict(best_state)
        self.best_epoch = (int(np.argmin(self.history)) + 1) / n_eval        # number of epochs (possibly fractional) at the best point
        if n_eval == 1:
            self.best_epoch = int(self.best_epoch)
        self.best_logloss = best
        return self

    def predict_proba(self, idx, Z: np.ndarray | None = None, keep_last: int | None = None) -> np.ndarray:
        """Z: preprocessed matrix replacing the one used at fit (diagnostic, e.g. feature permutation);
        keep_last: the LSTM only sees the last keep_last candles of the sequence."""
        torch, _ = _torch()
        idx = np.asarray(idx, np.int64)
        old = self.Zt
        if Z is not None:
            self.Zt = torch.as_tensor(np.asarray(Z, np.float32), device=self.dev)
        self.net.eval()
        out = []
        try:
            with torch.no_grad():
                for i in range(0, len(idx), 4096):
                    pr = torch.softmax(self.net(self._batch(idx[i:i + 4096], keep_last)), dim=-1).mean(1)
                    out.append(pr.float().cpu().numpy())
        finally:
            self.Zt = old
        return np.concatenate(out).astype(np.float64)


def fit_fold_nn(D, sp: dict, cfg, seed: int) -> dict:
    """Like strategy_h1.fit_fold but with model = cfg.model_kind (tabm | lstm). Returns p_touch / p_up / p_dtouch on the window."""
    kind = cfg.model_kind
    p = make_params(kind, cfg.nn_params)
    ds, tc = D.ds, cfg.touch_cfg()
    tr, es, cal, win = sp["train"], sp["es"], sp["cal"], sp["window"]
    ts = ds.timestamp_ns
    kw = dict(device=cfg.nn_device, threads=cfg.nn_threads)
    # touch: binary, time weights, temperature calibration on cal (same as XGBoost)
    y = ds.labels["y_touch"].astype(np.int64)
    Zt = Prep().fit(ds.x[tr]).transform(ds.x)
    w = mv2._time_weights(ds, tr, int(ts[tr].max()), tc)
    tm = NNClassifier(kind, p, 2, seed, **kw).fit(Zt, ts, tr, y[tr], es, y[es], w)
    T = mv2.fit_temperature(mv2.logit(tm.predict_proba(cal)[:, 1]), y[cal])
    p_touch = mv2.sigmoid(mv2.logit(tm.predict_proba(win)[:, 1]) / max(T, 1e-4))
    dm = fit_direction_nn(D, sp, cfg, seed)
    p_up, p_dt = scores(dm.predict_proba(win))
    return {"p_touch": p_touch.astype(np.float32), "p_up": p_up.astype(np.float32), "p_dtouch": p_dt.astype(np.float32),
            "meta": {"touch_rounds": tm.best_epoch, "dir_rounds": dm.best_epoch, "T_touch": float(T),
                     "n_train": int(len(tr)), "touch_es_logloss": tm.best_logloss, "dir_es_logloss": dm.best_logloss},
            "models": {"touch": tm, "direction": dm}}


def scores(pr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(p_up, p_dtouch) from class probabilities, same as strategy_h1.direction_proba."""
    if pr.shape[1] == 3:
        return 0.5 + 0.5 * (pr[:, 1] - pr[:, 2]), 1.0 - pr[:, 0]
    return pr[:, 1], np.full(len(pr), np.nan)


def fit_direction_nn(D, sp: dict, cfg, seed: int, kind: str | None = None):
    """Direction (label cfg.direction_label, unweighted - same as XGBoost) with model `kind` (default cfg.model_kind)."""
    import strategy_h1 as st
    kind = kind or cfg.model_kind
    p = make_params(kind, cfg.nn_params)
    ds, tr, es = D.ds, sp["train"], sp["es"]
    y3 = st.direction_labels(ds, cfg.direction_label)
    prep = Prep().fit(D.xd[tr])
    Z = prep.transform(D.xd)
    members = []
    for j in range(max(1, int(getattr(p, "n_models", 1)))):              # j = 0: exactly the 1-seed model as before
        dm = NNClassifier(kind, p, int(y3.max()) + 1, seed + 7919 * j, device=cfg.nn_device, threads=cfg.nn_threads)
        dm.fit(Z, ds.timestamp_ns, tr, y3[tr], es, y3[es])
        dm.prep = prep
        members.append(dm)
    return members[0] if len(members) == 1 else Bag(members)


class Bag:
    """Bagging of several NNClassifiers on the same data with different seeds: probability = mean over members. Same API as NNClassifier."""

    def __init__(self, members: list):
        self.members, self.kind, self.prep = members, members[0].kind, members[0].prep
        self.best_epoch = float(np.mean([m.best_epoch for m in members]))
        self.best_logloss = float(np.mean([m.best_logloss for m in members]))

    def predict_proba(self, idx, Z=None, keep_last=None) -> np.ndarray:
        return np.mean([m.predict_proba(idx, Z=Z, keep_last=keep_last) for m in self.members], axis=0)


# --------------------------------------------------------------------------- #
# ONNX export / prediction with onnxruntime (the live container does not need torch)
# --------------------------------------------------------------------------- #
ONNX_OPSET = 17
_SESSIONS: dict = {}


def export_model(m) -> dict:
    """Trained model -> dict {kind, params, n_classes, prep (sklearn), onnx (bytes)}; used with predict_model.
    The ONNX graph takes preprocessed input (TabM: (B, d); LSTM: (B, L, d+1)) and returns logits (B, k, C).
    Bag -> {"kind": "bag", "members": [...]}."""
    import io
    if isinstance(m, Bag):
        return {"kind": "bag", "members": [export_model(x) for x in m.members]}
    torch, _ = _torch()
    net = m.net.to("cpu").eval()
    d = len(m.prep.med) + len(m.prep.nan_cols)
    dummy = torch.zeros((2, d) if m.kind == "tabm" else (2, m.p.seq_len, d + 1), dtype=torch.float32)
    buf = io.BytesIO()
    torch.onnx.export(net, dummy, buf, input_names=["x"], output_names=["logits"], opset_version=ONNX_OPSET,
                      dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    net.to(m.dev)
    return {"kind": m.kind, "params": asdict(m.p), "n_classes": m.C, "prep": m.prep, "onnx": buf.getvalue()}


def _session(m: dict):
    key = id(m["onnx"])
    if key not in _SESSIONS:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        _SESSIONS[key] = ort.InferenceSession(m["onnx"], so, providers=["CPUExecutionProvider"])
    return _SESSIONS[key]


def sequences(Z: np.ndarray, ts_ns: np.ndarray, idx: np.ndarray, L: int) -> np.ndarray:
    """Sequences (n, L, d+1) ending at rows idx, same as NNClassifier._batch."""
    ts_ns = np.asarray(ts_ns, np.int64)
    J = idx[:, None] + np.arange(-L + 1, 1)[None, :]
    Jc = np.clip(J, 0, None)
    ok = ((J >= 0) & (ts_ns[idx][:, None] - ts_ns[Jc] <= (L - 1) * H_NS)).astype(np.float32)[..., None]
    return np.concatenate([Z[Jc] * ok, ok], axis=-1).astype(np.float32)


def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def predict_model(m: dict, X: np.ndarray, ts_ns: np.ndarray, idx=None) -> np.ndarray:
    """Class probabilities (onnxruntime) for rows idx (default all rows) of the raw feature matrix X (in time order).
    LSTM: a row with fewer than seq_len preceding rows in X lacks the start of its sequence -> only use it for the last row of X."""
    if m["kind"] == "bag":
        return np.mean([predict_model(x, X, ts_ns, idx) for x in m["members"]], axis=0)
    Z = m["prep"].transform(X)
    idx = np.arange(len(Z)) if idx is None else np.asarray(idx, np.int64)
    sess, out = _session(m), []
    for a in range(0, len(idx), 2048):
        b = idx[a:a + 2048]
        x = sequences(Z, ts_ns, b, m["params"]["seq_len"]) if m["kind"] == "lstm" else Z[b].astype(np.float32)
        logits = sess.run(None, {"x": x})[0].astype(np.float64)
        out.append(_softmax(logits).mean(1))
    return np.concatenate(out)


def history_rows(bundle_models: list) -> int:
    """Number of live feature rows needed to predict the last row (largest seq_len among the LSTM models)."""
    L = 1
    for m in bundle_models:
        for nm in m.get("nn", {}).values():
            for x in (nm["members"] if nm["kind"] == "bag" else [nm]):
                if x["kind"] == "lstm":
                    L = max(L, int(x["params"]["seq_len"]))
    return L


def params_dict(cfg) -> dict:
    d = asdict(make_params(cfg.model_kind, cfg.nn_params))
    return {"kind": cfg.model_kind, **{k: v for k, v in d.items() if not (k in _NEW_DEFAULTS and v == _NEW_DEFAULTS[k])}}

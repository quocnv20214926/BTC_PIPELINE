"""Retrospective checks for the thesis (the test period had already been seen when these were run).
A. Where the value comes from: volatility-rule gate + momentum | ML touch + momentum | ML touch + ML direction, on the same
   executor, with paired 7-day block bootstraps over the whole calendar (days without trades included).
   The primary momentum rule is the one exp_baselines picked on dev (ret_12); the primary gate is picked on dev for that rule;
   every other momentum x gate combination is reported as sensitivity.
B. Costs and fills of the locked strategy: funding while holding, market entry, stricter limit fills, break-even extra cost.
C. The deployed blend against the dev-leading blend is NOT re-run here (see exp_direction_blend).
    python model_training/exp_thesis_checks.py
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model_training"))

import backtest_recent as br  # noqa: E402
import exp_baselines as bl  # noqa: E402
import exp_exec_variants as ex  # noqa: E402
import sensitivity as sv  # noqa: E402
import strategy_h1 as st  # noqa: E402

OUT = ex.V2 / "exp_thesis_checks"
PRIMARY_RULE = "ret_12"
MOMENTUM = {"ret_6": "d_ret_6", "ret_12": "d_ret_12", "ret_24": "d_ret_24"}
GATES = ("rvol", "sigma_ratio")


def row(T: pd.DataFrame, cfg) -> dict:
    s = st.summarize(T, st.equity_curve(T, cfg.risk_per_trade))
    return {"trades": s["trades"], "R_per_trade": s["R_per_trade"], "total_R": s["total_R"], "win": s["win_rate"],
            "max_dd_R": s["max_dd_R"], "equity_x": s["equity_multiple"], "maker": s["maker_share"], "long": s["long_share"]}


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    cfg = st.load_locked(str(ex.V2 / "config_locked.json"))
    D = st.build(cfg, log=say)
    feat = ex.feature_table(D)
    W = pd.read_csv(ex.V2 / "walkforward_signals.csv")
    recent0 = pd.to_datetime(W.timestamp.iloc[-1], utc=True) + pd.Timedelta(hours=1)
    P = {ph: ex.load_P(D, cfg, ph, say) for ph in ("dev", "test")}
    cut = {"dev": lambda R: R, "test": lambda R: R[R.t_ns < recent0.value]}
    end = {"dev": st._ns(cfg.dev_end), "test": None}
    window = {"dev": ("2022-01-01", "2025-01-01"), "test": ("2025-01-01", str((recent0.floor("D") + pd.Timedelta(days=1)).date()))}

    def run(p, ph, c=cfg):
        return ex.run(D, cut[ph](ex.signal_rows(p, c)), feat, {}, c, end[ph])

    # ------------------------------------------------------------------ A. decomposition
    dn, tn = list(D.dir_names), list(D.ds.names)
    arms, T = [], {}
    for ph in ("dev", "test"):
        sample = P[ph]["sample"].to_numpy()
        T[(ph, "full")] = run(P[ph], ph)
        arms.append({"phase": ph, "arm": "ML touch + ML direction", "rule": "-", "gate": "ML touch", **row(T[(ph, "full")], cfg)})
        for rule, f in MOMENTUM.items():
            x = D.xd[:, dn.index(f)].astype(np.float64)
            pu = bl.squash(x[sample], float(np.nanstd(x)) or 1.0)
            T[(ph, rule, "ML touch")] = run(bl.with_scores(P[ph], p_up=pu), ph)
            arms.append({"phase": ph, "arm": "ML touch + momentum", "rule": rule, "gate": "ML touch",
                         **row(T[(ph, rule, "ML touch")], cfg)})
            for gate in GATES:
                g = D.ds.x[:, tn.index(gate)].astype(np.float64)
                pt = bl.squash(g[sample], float(np.nanstd(g)) or 1.0)
                T[(ph, rule, gate)] = run(bl.with_scores(P[ph], p_up=pu, p_touch=pt), ph)
                arms.append({"phase": ph, "arm": "rule gate + momentum", "rule": rule, "gate": gate,
                             **row(T[(ph, rule, gate)], cfg)})
    A = pd.DataFrame(arms)
    A.to_csv(OUT / "arms.csv", index=False)
    assert len(T[("dev", "full")]) == len(pd.read_csv(ex.V2 / "dev" / "trades.csv")) and \
        len(T[("test", "full")]) == len(pd.read_csv(ex.V2 / "backtest_trades.csv")), "the locked strategy was not reproduced"
    dev = A[(A.phase == "dev") & (A.rule == PRIMARY_RULE) & (A.arm == "rule gate + momentum")]
    gate1 = dev.loc[dev.R_per_trade.idxmax(), "gate"]
    say(f"\nPrimary rule {PRIMARY_RULE}; primary gate chosen on dev by R/trade: {gate1}")
    pairs = []
    for ph in ("dev", "test"):
        for rule in MOMENTUM:
            for gate in GATES:
                for name, a, b in (("ML touch added (ML touch+mom - rule gate+mom)", T[(ph, rule, "ML touch")], T[(ph, rule, gate)]),
                                   ("ML direction added (full - ML touch+mom)", T[(ph, "full")], T[(ph, rule, "ML touch")]),
                                   ("both (full - rule gate+mom)", T[(ph, "full")], T[(ph, rule, gate)])):
                    pairs.append({"phase": ph, "rule": rule, "gate": gate, "primary": rule == PRIMARY_RULE and gate == gate1,
                                  "comparison": name, **sv.paired_block_bootstrap(a, b, *window[ph])})
    B = pd.DataFrame(pairs)
    B.to_csv(OUT / "decomposition.csv", index=False)
    say("\n== A. Arms")
    say(A.round(3).to_string(index=False))
    say("\n== A. Primary paired differences")
    say(B[B.primary].drop(columns="primary").round(3).to_string(index=False))
    say("\n== A. Sensitivity: all momentum x gate combinations")
    say(B.drop(columns="primary").round(3).to_string(index=False))

    # ------------------------------------------------------------------ B. costs and fills (locked strategy)
    b = st.load_bundle(str(ex.V2 / "models_final.zip"))
    pos = pd.read_csv(cfg.positioning_csv, usecols=["open_time_ms", "m_ok"])
    pos_end = int(pos.open_time_ms[pos.m_ok == 1].max()) * 1_000_000
    t_all = D.ds.timestamp_ns.astype(np.int64)
    new = np.flatnonzero((t_all >= recent0.value) & (t_all + ex.H_NS <= pos_end + 300_000_000_000))
    pt, pu = br.predict(b, D, new)
    Pn = pd.DataFrame({"t_ns": t_all[new], "p_touch": pt, "p_up": pu})
    H = b["history"][["t_ns", "p_touch", "p_up"]]
    Sn = br.signals_from(pd.concat([H[H.t_ns < recent0.value], Pn]), Pn.t_ns.to_numpy(np.int64), cfg)
    Sn = Sn[Sn.signal].copy()
    at = new[np.searchsorted(t_all[new], Sn.t_ns.to_numpy())]
    Sn["sample"], Sn["b"] = at, D.ds.barrier_pct[at]
    rows_test = cut["test"](ex.signal_rows(P["test"], cfg))[["t_ns", "b", "side", "sample"]]
    rows_later = pd.concat([rows_test, Sn[["t_ns", "b", "side", "sample"]]], ignore_index=True)
    funding = pd.read_csv(cfg.funding_csv)
    fills = {"locked limit pullback (1 bp through)": cfg, "limit, 5 bp through": replace(cfg, fill_bp=0.0005),
             "limit, 10 bp through": replace(cfg, fill_bp=0.001), "market at next open": replace(cfg, entry_mode="next_open")}
    cost = []
    for name, c in fills.items():
        dev_T = ex.run(D, ex.signal_rows(P["dev"], c), feat, {}, c, end["dev"])
        later = ex.run(D, rows_later, feat, {}, c)
        for per, X in (("dev 2022-2024", dev_T), ("test", later[later.t_ns < recent0.value]),
                       ("after test", later[later.t_ns >= recent0.value]), ("test + after", later)):
            X = X.reset_index(drop=True)
            fc = sv.funding_cost_R(X, funding)
            Y = X.assign(R=X.R - fc)
            s0, s1 = row(X, c), row(Y, c)
            cost.append({"scenario": name, "period": per, "trades": s0["trades"], "maker": s0["maker"],
                         "R_per_trade": s0["R_per_trade"], "funding_R_per_trade": float(fc.mean()),
                         "R_per_trade_after_funding": s1["R_per_trade"], "total_R_after_funding": s1["total_R"],
                         "max_dd_R_after_funding": s1["max_dd_R"], "breakeven_extra_bp": sv.breakeven_extra_cost_bp(Y)})
    C = pd.DataFrame(cost)
    C.to_csv(OUT / "costs.csv", index=False)
    base = C[C.scenario.str.startswith("locked")].set_index("period").trades
    assert base["test"] == len(T[("test", "full")]), "the test trades were not reproduced"
    say("\n== B. Costs and fills")
    say(C.round(3).to_string(index=False))
    # ------------------------------------------------------------------ C. the period after the test against the whole test
    full = ex.run(D, rows_later, feat, {}, cfg)
    after, ref = full[full.t_ns >= recent0.value], T[("test", "full")]
    obs_end = pd.Timestamp(int(t_all[new].max()) + ex.H_NS, tz="UTC")
    days = int(round((obs_end - recent0).total_seconds() / 86400))
    Ws = sv.window_totals(ref, *window["test"], days=days)
    post = {"observed_days": days, "observed_end": str(obs_end), "windows": len(Ws), "trades": len(after),
            "total_R": float(after.R.sum()), "window_median_R": float(Ws.total_R.median()),
            "window_p05_R": float(Ws.total_R.quantile(.05)), "window_p95_R": float(Ws.total_R.quantile(.95)),
            "share_windows_at_or_below_pct": float((Ws.total_R <= after.R.sum()).mean() * 100),
            "window_median_trades": float(Ws.trades.median()),
            "share_windows_trades_at_or_below_pct": float((Ws.trades <= len(after)).mean() * 100)}
    pd.DataFrame([post]).to_csv(OUT / "after_test.csv", index=False)
    say("== C. After-test period against every window of the same length in the test")
    for k, v in post.items():
        say(f"  {k}: {v}")
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()

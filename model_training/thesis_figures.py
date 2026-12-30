"""Trading figures of the thesis from the saved results (run rebuild_from_folds.py, exp_baselines.py and exp_no_cap.py first).
The validation period of the thesis (2025-01-01 → 2026-10-08) is labelled "test" in the result files; the test period is 2026-10-08 → 12-16.

    python model_training/thesis_figures.py [output folder]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V2 = Path(__file__).resolve().parents[1] / "artifacts" / "1h_strategy_v2"
BLUE, GREY, RED, ORANGE = "#2a78dc", "#898989", "#ea4243", "#ef7430"
NAMES = {"ML base": "ML strategy (XGB+LSTM)", "ret_24": "Momentum ret_24", "ret_12": "Momentum ret_12", "ret_6": "Momentum ret_6",
         "LR C=1": "Logistic regression", "taker_6": "Flow taker_6", "-acct_ls_z7d": "Flow −acct_ls_z7d",
         "top_minus_crowd": "Flow top−crowd", "-funding_z": "Flow −funding_z", "mean 100 seed": "Random side (mean of 100)",
         "-close_loc": "Mean-rev −close_loc", "-ret_6": "Mean-rev −ret_6", "-ret_24": "Mean-rev −ret_24"}


def trades(name):
    T = pd.read_csv(V2 / name)
    for c in ("signal_time", "exit_time"):
        T[c] = pd.to_datetime(T[c], utc=True)
    return T


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e3e3e3", "axes.axisbelow": True})
    dev, test = trades("dev/trades.csv"), trades("test_walkforward/trades.csv")
    post = trades("recent/trades_post_test.csv")

    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    a = 0.0
    for T, c, lab in ((dev, GREY, "Development (walk-forward, 2022–2024)"), (test, BLUE, "Validation (walk-forward, 2025 → 2026-10-08)"),
                      (post, ORANGE, "Test with the live bundle (2026-10-08 → 12-16)")):
        T = T.sort_values("exit_time")
        ax.plot(T.exit_time, (a if c == ORANGE else 0) + T.R.cumsum(), color=c, lw=1.3, label=lab)
        a = T.R.sum()
    ax.axvline(pd.Timestamp("2025-01-01", tz="UTC"), color="#444", ls="--", lw=.8)
    ax.text(pd.Timestamp("2023-01-01", tz="UTC"), dev.R.sum() * .97, f"dev: {len(dev)} trades, {dev.R.sum():.1f} R", fontsize=7, color="#555")
    ax.text(pd.Timestamp("2025-04-01", tz="UTC"), test.R.sum() + 12, f"validation: {len(test)} trades, {test.R.sum():.1f} R", fontsize=7, color="#555")
    ax.set_ylabel("Cumulative R after fees")
    ax.legend(loc="upper center", bbox_to_anchor=(.45, -.1), frameon=False, fontsize=7)
    fig.savefig(out / "cum_r.pdf", bbox_inches="tight")

    q = pd.concat([T.groupby(T.signal_time.dt.tz_localize(None).dt.to_period("Q")).R.sum() for T in (dev, test)])
    q = q[q.index <= pd.Period("2026Q3")]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    ax.bar(q.index.astype(str), q, width=.65, color=[RED if v < 0 else GREY if p.year < 2025 else BLUE for p, v in q.items()])
    ax.axhline(0, color="#444", lw=.8)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", rotation=60)
    ax.set_ylabel("Total R per quarter")
    ax.set_title("grey: development quarters, blue: validation quarters, red: negative quarter", fontsize=7, loc="left", color="#555")
    fig.savefig(out / "quarters.pdf", bbox_inches="tight")

    B = pd.read_csv(V2 / "exp_baselines" / "all_results.csv")
    B = B[(B.phase == "test") & B["mode"].isin(["ML", "A"])].set_index("rule")["R/trade"].sort_values()
    fig, ax = plt.subplots(figsize=(6.3, 3.1))
    ax.barh([NAMES[r] for r in B.index], B, height=.6, color=[BLUE if r == "ML base" else "#c8c8c8" if v < 0 else GREY for r, v in B.items()])
    for i, v in enumerate(B):
        ax.text(v + (.006 if v > 0 else -.006), i, f"{v:+.3f}", va="center", ha="left" if v > 0 else "right", fontsize=6.5)
    ax.axvline(0, color="#444", lw=.8)
    ax.set_xlim(B.min() - .06, B.max() + .06)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Validation R/trade after fees (2025 → 2026-10-08), same touch gate and executor")
    fig.savefig(out / "baselines.pdf", bbox_inches="tight")

    T = pd.concat([test, post])
    m = T.signal_time.dt.tz_localize(None).dt.to_period("M")
    s = (T.side_name == "long").groupby(m).mean().mul(100).reindex(pd.period_range("2025-01", m.max(), freq="M"))
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    ax.bar(s.index.astype(str), s.fillna(0), width=.65, color=BLUE)
    ax.axhline(50, color="#444", ls=":", lw=.8)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", rotation=70, labelsize=7)
    ax.set_ylabel("Long share of trades (%)")
    fig.savefig(out / "long_share.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "report_figures"))

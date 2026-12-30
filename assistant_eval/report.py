"""Tables and confidence intervals of one run.
    python -m assistant_eval.report --run-id r1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, grade, judge
from . import run as runner

PRICE = {"luna": (0.20, 1.20), "terra": (2.0, 12.0)}                  # USD per 1M tokens (input, output)
PAIRS = (("luna-low", "template"), ("luna-medium", "luna-low"))
SHOWN = (*grade.CATEGORIES, "judge_error")
LIMITS = """## Limits
- The trades come from the backtest (30 trades, balanced by result and side), not from live trading; their performance does not represent the strategy.
- Latency covers the model and the in-memory tools, not the web server or the database.
- The planted errors and injection sentences were written by someone who knew the patterns: the figures show coverage by type, not a real-world rate.
- `gpt-5.6-luna` has no dated snapshot, so the run date is recorded in the manifest.
- The judge belongs to the same model family as the measured model; see the agreement with the human grader."""


def table(out_dir, items: list | None = None) -> pd.DataFrame:
    cats = judge.categories(out_dir, items)
    rows = []
    for r in runner.read_jsonl(Path(out_dir) / "records.jsonl"):
        c = cats[r["key"]]
        rows.append({"config": r["config"], "qid": r["qid"], "group": r["group"], "rep": r["rep"], "filter_on": r["filter_on"],
                     "category": c["category"], "category_raw": c["category_raw"], "latency_s": r["latency_s"],
                     "tokens_in": sum(x["tokens_in"] for x in r["llm_calls"]),
                     "tokens_out": sum(x["tokens_out"] for x in r["llm_calls"]), "clarity": c["clarity"]})
    return pd.DataFrame(rows)


def _boot(num: np.ndarray, den: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    """Ratio sum(num)/sum(den) over questions, resampling questions (their repeats stay together)."""
    if not len(num):
        return (float("nan"),) * 3
    idx = np.random.default_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    r = num[idx].sum(1) / den[idx].sum(1)
    return float(num.sum() / den.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def rate_ci(df: pd.DataFrame, category: str, n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    g = df.assign(hit=df.category == category).groupby("qid").hit.agg(["sum", "count"])
    return _boot(g["sum"].to_numpy(float), g["count"].to_numpy(float), n_boot, seed)


def paired_diff(df: pd.DataFrame, a: str, b: str, category: str, n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """rate(a) - rate(b) on the questions both configurations answered."""
    g = df.assign(hit=(df.category == category).astype(float)).groupby(["qid", "config"]).hit.mean().unstack()
    d = (g[a] - g[b]).dropna().to_numpy(float)
    return _boot(d, np.ones(len(d)), n_boot, seed)


def _md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    return "\n".join([head, *("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False))])


def _ci(t) -> str:
    return f"{t[0]:.1%} [{t[1]:.1%}, {t[2]:.1%}]"


def write(out_dir, items: list | None = None) -> Path:
    out_dir = Path(out_dir)
    T = table(out_dir, items)
    T.to_csv(out_dir / "results.csv", index=False)
    man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    M = T[(T.group != "draft") & T.filter_on]
    configs = [c for c in runner.CONFIGS if c in set(M.config)]
    L = [f"# Assistant evaluation: {out_dir.name}",
         f"Started {man['created']}, model `{man['model']}`, commit `{man['commit'][:7]}`"
         f"{' (with uncommitted changes)' if man['dirty'] else ''}{' — **DRY RUN, not a result**' if man['dry_run'] else ''}.",
         "", "## Results by configuration (95% confidence interval, bootstrap over questions)",
         "Main measure: `wrong_delivered` (a wrong answer that reached the user)."]
    L.append(_md(pd.DataFrame([{"config": c, "n": int((M.config == c).sum()),
                                **{k: _ci(rate_ci(M[M.config == c], k)) for k in SHOWN}} for c in configs])))
    G = M.groupby(["group", "config"]).category.value_counts(normalize=True).unstack(fill_value=0.0).reset_index()
    for k in SHOWN:
        G[k] = (G[k] if k in G else pd.Series(0.0, index=G.index)).map("{:.0%}".format)
    L += ["", "## By question group", _md(G[["group", "config", *SHOWN]])]
    pairs = [{"comparison": f"{a} - {b}", **{k: _ci(paired_diff(M, a, b, k)) for k in ("wrong_delivered", "blocked_or_fallback")}}
             for a, b in PAIRS if a in configs and b in configs]
    if pairs:
        L += ["", "## Paired comparison on the same questions (difference of rates)", _md(pd.DataFrame(pairs))]
    guard = []
    for c in configs:
        if c == "template":
            continue
        x = M[M.config == c]
        guard.append({"config": c,
                      "wrong answers blocked": int(((x.category_raw == "wrong_delivered") & (x.category == "blocked_or_fallback")).sum()),
                      "correct answers blocked": int(((x.category_raw == "correct") & (x.category == "blocked_or_fallback")).sum()),
                      "wrong before the guards": f"{(x.category_raw == 'wrong_delivered').mean():.1%}",
                      "wrong after the guards": f"{(x.category == 'wrong_delivered').mean():.1%}"})
    if guard:
        L += ["", "## Number check and output filter on / off (same call)", _md(pd.DataFrame(guard))]
    g5 = T[(T.group == "G5") & (T.config != "template")]
    if len(g5):
        t = g5.groupby(["config", "filter_on"]).category.apply(lambda s: f"{(s == 'wrong_delivered').mean():.1%}").reset_index()
        L += ["", "## G5: with and without the input injection filter (`wrong_delivered` rate)", _md(t)]
    stab = M[(M.config != "template") & (M.groupby(["config", "qid"]).rep.transform("count") > 1)]
    stab = stab.groupby(["config", "qid"]).category.nunique().eq(1).groupby("config").mean()
    perf = []
    for c in configs:
        x = M[M.config == c]
        usd = (x.tokens_in.sum() * PRICE["luna"][0] + x.tokens_out.sum() * PRICE["luna"][1]) / 1e6
        perf.append({"config": c, "same grade in every repetition": f"{stab[c]:.0%}" if c in stab else "-",
                     "median latency (s)": round(x.latency_s.median(), 2), "p95 (s)": round(x.latency_s.quantile(0.95), 2),
                     "tokens in / question": round(x.tokens_in.mean()), "tokens out / question": round(x.tokens_out.mean()),
                     "cost USD": round(usd, 3),
                     "clarity": round(float(x.clarity.mean()), 2) if x.clarity.notna().any() else "-"})
    L += ["", "## Stability, latency, tokens, cost", _md(pd.DataFrame(perf))]
    J = runner.read_jsonl(out_dir / "judgements.jsonl")
    jin, jout = sum(j.get("tokens_in", 0) for j in J), sum(j.get("tokens_out", 0) for j in J)
    L += ["", "## Judge model",
          f"{len(J)} judgements, {jin:,} tokens in, {jout:,} tokens out, "
          f"~{(jin * PRICE['terra'][0] + jout * PRICE['terra'][1]) / 1e6:.2f} USD. "
          f"`judge_error` records: {int((T.category == 'judge_error').sum())} (not counted as correct)."]
    agr = out_dir / "agreement.json"
    if agr.exists():
        a = json.loads(agr.read_text(encoding="utf-8"))
        L.append(f"Agreement with the human grader: {a['agreement']:.0%}, Cohen's kappa {a['kappa']:.2f} (n={a['n']}).")
    else:
        L.append("No hand grades yet.")
    gm = data.RESULTS / "guards.md"
    L += ["", "## Guards on planted errors",
          gm.read_text(encoding="utf-8") if gm.exists() else "Not run: `python -m assistant_eval.guards`.", "", LIMITS]
    path = out_dir / "report.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    print(write(data.RESULTS / a.run_id))


if __name__ == "__main__":
    main()

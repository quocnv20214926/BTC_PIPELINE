"""Call the LLM for every day and arm and store the raw answers. Days that already have an answer are skipped.

    python llm_branch/llm/run_llm.py --arm E1 --split dev --dry-run      # sample prompt + token estimate, no API call
    python llm_branch/llm/run_llm.py --arm E1 --split dev --limit 5
    python llm_branch/llm/run_llm.py --arm all --split dev
    python llm_branch/llm/run_llm.py --arm E1 --split leak               # = arm E7
    python llm_branch/llm/run_llm.py --arm E1 --split test --model gpt-5.6-luna      # default model: LLM_MODEL

Periods (by model, see config.MODELS): leak = the 182 days before eval_start; dev = [eval_start, dev_end); test = [dev_end, latest digest].
--start / --end (YYYY-MM-DD, end excluded) override them.
Output: historical_data/llm/runs/<model>/<arm>.jsonl (one line per call: day, repeat, prompt_sha, raw answer, parsed label).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client as llm  # noqa: E402
import config  # noqa: E402
import data  # noqa: E402
import prompts  # noqa: E402

RUNS = data.HIST / "llm" / "runs"
LEAK_DAYS = 182


def split_days(model_id: str, split: str, start: str | None = None, end: str | None = None) -> pd.DatetimeIndex:
    _, ev, dev_end = config.MODELS[model_id]
    last = max(pd.Timestamp(p.stem, tz="UTC") for p in data.DIGEST_DIR.glob("*.md")) + pd.Timedelta(days=1)
    a, b = {"leak": (ev - pd.Timedelta(days=LEAK_DAYS), ev), "dev": (ev, dev_end), "test": (dev_end, last)}[split]
    a = pd.Timestamp(start, tz="UTC") if start else a
    b = pd.Timestamp(end, tz="UTC") if end else b
    return pd.date_range(a, b, freq="1D", inclusive="left")


def out_path(model_id: str, arm: str) -> Path:
    return RUNS / model_id / f"{arm}.jsonl"


def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["key"] for l in path.open(encoding="utf-8") if l.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="E0..E6, several arms separated by commas, or all")
    ap.add_argument("--split", default="dev", choices=["leak", "dev", "test"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--repeats", type=int, default=None, help="default: 3 for E5, 1 for the others")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only the first N days (trial)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    m = a.model or config.model()
    arms = list(prompts.ARMS) if a.arm == "all" else [x.strip() for x in a.arm.split(",")]
    days = split_days(m, a.split, a.start, a.end)
    if a.limit:
        days = days[:a.limit]
    print(f"Model {m}, period {a.split}: {days[0]:%Y-%m-%d} -> {days[-1]:%Y-%m-%d} ({len(days)} days)")
    ctx = prompts.Context()
    client = None
    if not a.dry_run:
        llm.check_model(m)
        client = llm.make_client()

    for arm in arms:
        reps = a.repeats or prompts.ARMS[arm].get("repeats", 1)
        path = out_path(m, arm)
        path.parent.mkdir(parents=True, exist_ok=True)
        have = done_keys(path)
        jobs, skipped = [], 0
        for D in days:
            if not prompts.available(arm, D, ctx):
                skipped += 1
                continue
            for rep in range(reps):
                system, user = prompts.build_prompt(arm, D, ctx, rep)
                sha = prompts.prompt_sha(system, user)
                key = f"{D:%Y-%m-%d}|{rep}|{sha}"
                if key not in have:
                    jobs.append((D, rep, sha, key, system, user))
        est = sum(len(j[4]) + len(j[5]) for j in jobs) / 4
        print(f"\n[{arm}] {len(jobs)} new calls, {len(have)} saved, {skipped} days without data skipped, "
              f"~{est / 1e6:.2f} million input tokens")
        if a.dry_run:
            if jobs:
                print("----- sample prompt (first day) -----\n" + jobs[0][4] + "\n\n" + jobs[0][5][:6000])
            continue
        lock, n_ok, n_bad, t0 = threading.Lock(), 0, 0, time.time()

        def work(job):
            D, rep, sha, key, system, user = job
            txt, usage = llm.call(client, m, system, user)
            p = prompts.parse_response(txt)
            return {"key": key, "model": m, "arm": arm, "day": f"{D:%Y-%m-%d}", "repeat": rep, "prompt_sha": sha,
                    "prompt_version": prompts.PROMPT_VERSION, **p, "raw": txt, **usage,
                    "called_at": pd.Timestamp.now(tz="UTC").isoformat()}

        with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(work, j) for j in jobs]
            for i, fu in enumerate(as_completed(futs), 1):
                try:
                    rec = fu.result()
                except Exception as e:                                 # API error: skipped, the next run tries again
                    print(f"  error: {type(e).__name__}: {str(e)[:200]}")
                    continue
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    n_ok += rec["parse_ok"]
                    n_bad += not rec["parse_ok"]
                if i % 25 == 0 or i == len(futs):
                    print(f"  {i}/{len(futs)}  ({time.time() - t0:.0f}s, {n_bad} unreadable)")
        print(f"[{arm}] done: {n_ok} readable, {n_bad} unreadable -> {path}")


if __name__ == "__main__":
    main()

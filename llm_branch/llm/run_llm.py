"""Gọi LLM cho từng ngày và từng nhánh thử nghiệm; lưu nguyên câu trả lời. Chạy lại thì bỏ qua ngày đã có.

Chạy từ gốc BTC_PIPELINE (đã bật .venv, đã `pip install anthropic pyarrow`):
    python llm_branch/llm/run_llm.py --arm E1 --split dev --dry-run      # xem prompt mẫu + ước lượng token, không gọi API
    python llm_branch/llm/run_llm.py --arm E0,E1 --split dev
    python llm_branch/llm/run_llm.py --arm all --split dev
    python llm_branch/llm/run_llm.py --arm E1 --split leak               # = thử nghiệm E7
    python llm_branch/llm/run_llm.py --arm E1 --split test --model claude-haiku-5-5   # đối chiếu model mới

Giai đoạn (theo model, xem config.MODELS): leak = 182 ngày trước eval_start; dev = [eval_start, dev_end);
test = [dev_end, ngày có bản tin mới nhất]. Có thể ghi đè bằng --start / --end (YYYY-MM-DD, end không tính).
Kết quả: historical_data/llm/runs/<model>/<arm>.jsonl (mỗi dòng: ngày, lần gọi, prompt_sha, câu trả lời gốc, nhãn đọc được).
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


def text_of(msg) -> str:
    return "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text").strip()


def call(client, model_id: str, system: str, user: str) -> tuple[str, dict]:
    r = client.messages.create(model=model_id, max_tokens=config.MAX_TOKENS, system=system,
                               messages=[{"role": "user", "content": user}])
    return text_of(r), {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
                        "stop_reason": r.stop_reason}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="E0..E6, nhiều nhánh cách nhau dấu phẩy, hoặc all")
    ap.add_argument("--split", default="dev", choices=["leak", "dev", "test"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--repeats", type=int, default=None, help="mặc định: 3 với E5, 1 với nhánh khác")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N ngày đầu (để thử)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    m = a.model or config.model()
    arms = list(prompts.ARMS) if a.arm == "all" else [x.strip() for x in a.arm.split(",")]
    days = split_days(m, a.split, a.start, a.end)
    if a.limit:
        days = days[:a.limit]
    print(f"Model {m}, giai đoạn {a.split}: {days[0]:%Y-%m-%d} -> {days[-1]:%Y-%m-%d} ({len(days)} ngày)")
    ctx = prompts.Context()
    client = None
    if not a.dry_run:
        import anthropic
        client = anthropic.Anthropic(api_key=config.api_key(), max_retries=6)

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
        print(f"\n[{arm}] {len(jobs)} lần gọi mới, đã có {len(have)}, bỏ {skipped} ngày thiếu dữ liệu, "
              f"~{est / 1e6:.2f} triệu token đầu vào")
        if a.dry_run:
            if jobs:
                print("----- prompt mẫu (ngày đầu) -----\n" + jobs[0][4] + "\n\n" + jobs[0][5][:6000])
            continue
        lock, n_ok, n_bad, t0 = threading.Lock(), 0, 0, time.time()

        def work(job):
            D, rep, sha, key, system, user = job
            txt, usage = call(client, m, system, user)
            p = prompts.parse_response(txt)
            return {"key": key, "model": m, "arm": arm, "day": f"{D:%Y-%m-%d}", "repeat": rep, "prompt_sha": sha,
                    "prompt_version": prompts.PROMPT_VERSION, **p, "raw": txt, **usage,
                    "called_at": pd.Timestamp.now(tz="UTC").isoformat()}

        with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(work, j) for j in jobs]
            for i, fu in enumerate(as_completed(futs), 1):
                try:
                    rec = fu.result()
                except Exception as e:                                 # lỗi API: bỏ qua, lần chạy sau thử lại
                    print(f"  lỗi: {type(e).__name__}: {str(e)[:200]}")
                    continue
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    n_ok += rec["parse_ok"]
                    n_bad += not rec["parse_ok"]
                if i % 25 == 0 or i == len(futs):
                    print(f"  {i}/{len(futs)}  ({time.time() - t0:.0f}s, đọc lỗi {n_bad})")
        print(f"[{arm}] xong: {n_ok} đọc được, {n_bad} không đọc được -> {path}")


if __name__ == "__main__":
    main()

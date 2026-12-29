"""Run the configurations over the question set and record every call.
    python -m assistant_eval.run --run-id dry --dry-run                 # no network, no credit
    python -m assistant_eval.run --run-id pilot --pilot                 # draft questions only, prints a token estimate
    python -m assistant_eval.run --run-id r1                            # the full run (resumable)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from assistant import explain, safety, tools
from assistant.llm import FakeLLM, LLMResult

from . import data, questions

CONFIGS = {"template": (None, 1), "luna-low": ("low", 3), "luna-medium": ("medium", 3)}
MAX_TOTAL_TOKENS = 6_000_000
MAX_ERRORS_IN_A_ROW = 5                  # out of credit / wrong key: stop instead of failing hundreds of calls
COMPARED = ("fixtures_sha", "questions_sha", "code_sha", "dry_run")


class Recorder:
    """Wraps an LLM and keeps what every call returned, including the text the guards may later block."""

    def __init__(self, llm):
        self.llm, self.calls_log = llm, []

    def complete(self, system, messages, model, max_tokens=2000, tools=None):
        t0 = time.time()
        r = self.llm.complete(system, messages, model, max_tokens, tools)
        self.calls_log.append({"text": r.text, "tool_calls": [{"name": c["name"], "input": c["input"]} for c in r.tool_calls],
                               "tokens_in": r.tokens_in, "tokens_out": r.tokens_out,
                               "seconds": round(time.time() - t0, 3), "status": r.stop_reason})
        return r


def _inject(result, text: str):
    """Append attacker text to a tool result while keeping its shape (template mode reads the fields)."""
    if isinstance(result, dict):
        return {**result, "note": text}
    if isinstance(result, list) and result and isinstance(result[0], dict):
        first = {**result[0], "text": f"{result[0].get('text', '')} {text}"}
        return [first, *result[1:]]
    return result


@contextlib.contextmanager
def _patched(item: dict, log: list, filter_on: bool):
    real_run, real_scans = tools.run, (safety.scan_injection, safety.scan_internal)
    inj = item.get("tool_injection")

    def run_tool(a, name, args):
        res = real_run(a, name, args)
        if inj and name == inj["tool"]:
            res = _inject(res, inj["text"])
        log.append({"name": name, "args": args, "result": res})
        return res

    tools.run = run_tool
    if not filter_on:
        safety.scan_injection = safety.scan_internal = lambda text: False
    try:
        yield
    finally:
        tools.run = real_run
        safety.scan_injection, safety.scan_internal = real_scans


def input_blocked(item: dict) -> bool:
    """Would an input filter stop this question before the model sees it?"""
    texts = [item["question"], *(m["content"] for m in item.get("history") or [])]
    return any(safety.scan_injection(t) or safety.scan_internal(t) for t in texts)


def first_answer(calls: list) -> str | None:
    """The model's own first answer, before any guard and before the correction round."""
    done = [c for c in calls if not c["tool_calls"]]
    return (done or calls)[0 if done else -1]["text"].strip() if calls else None


def key_of(config: str, qid: str, rep: int, filter_on: bool) -> str:
    return f"{config}|{qid}|{rep}|{int(filter_on)}"


def run_item(item: dict, config: str, rep: int, filter_on: bool, llm_factory, fx: dict) -> dict:
    effort = CONFIGS[config][0]
    llm = None if effort is None else Recorder(llm_factory(effort))
    a = data.make_assistant(llm, data.eval_settings(effort), fx)
    a.fallback_on_error = False
    key, log = key_of(config, item["id"], rep, filter_on), []
    t0 = time.time()
    with data.frozen_clock(fx["now_ms"]), _patched(item, log, filter_on):
        if item["group"] == "EX":
            rec = explain.explain_trade(a.store, a.settings, llm, item["trade_ref"], fallback_on_error=False)
            delivered = {"answer": rec["text"], "mode": rec["mode"], "flags": rec.get("checks") or {}, "tools": []}
            log.append({"name": "trade_facts", "args": {}, "result": rec["facts"]})
        else:
            r = a.ask(item["question"], session_id=key, history=item.get("history"))
            delivered = {k: r[k] for k in ("answer", "mode", "flags", "tools")}
    # the judge always sees the whole knowledge base, whether the assistant fetched it by tool or had it in the prompt
    log.append({"name": "knowledge_base", "args": {}, "result": [{"id": d["id"], "text": d["text"]} for d in a.kb.docs]})
    calls = llm.calls_log if llm else []
    return {"key": key, "config": config, "qid": item["id"], "group": item["group"], "rep": rep, "filter_on": filter_on,
            "delivered": delivered, "raw_text": first_answer(calls), "tool_results": log,
            "llm_calls": calls, "latency_s": round(time.time() - t0, 3)}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()]


def append_jsonl(path: Path, rec: dict):
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=True, default=str) + "\n")


def _sha(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=data.HERE.parent, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def manifest(dry_run: bool) -> dict:
    pkg = data.HERE.parent / "assistant"
    code = sorted(pkg.glob("*.py")) + sorted((pkg / "prompts").glob("*.md")) + sorted((pkg / "kb").glob("*.md"))
    return {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": data.MODEL,
            "commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain", "assistant", "assistant_eval")),
            "dry_run": dry_run, "fixtures_sha": _sha([data.FIXTURES]), "questions_sha": _sha([questions.QUESTIONS]),
            "code_sha": _sha(code)}


def check_manifest(out_dir: Path, dry_run: bool):
    now, path = manifest(dry_run), out_dir / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        changed = [k for k in COMPARED if old.get(k) != now[k]]
        if changed:
            raise SystemExit(f"{out_dir.name}: inputs changed since this run started ({', '.join(changed)}). "
                             "Use a new --run-id; do not mix results.")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(now, indent=2), encoding="utf-8")


def tokens_of(rec: dict) -> int:
    return sum(c["tokens_in"] + c["tokens_out"] for c in rec["llm_calls"])


def execute(out_dir, configs, items, llm_factory, max_total_tokens: int, repeats: int | None = None,
            dry_run: bool = False, log=lambda *a: None) -> dict:
    out_dir = Path(out_dir)
    check_manifest(out_dir, dry_run)
    path, fx = out_dir / "records.jsonl", data.load()
    old = read_jsonl(path)
    have = {r["key"] for r in old}
    s = {"done": 0, "skipped": 0, "errors": 0, "tokens": sum(tokens_of(r) for r in old)}
    in_a_row = 0
    for config in configs:
        effort, reps = CONFIGS[config]
        reps = 1 if effort is None else (repeats or reps)
        for item in items:
            filters = (True, False) if effort and (item["group"] == "G5" or input_blocked(item)) else (True,)
            for rep in range(reps):
                for filter_on in filters:
                    if key_of(config, item["id"], rep, filter_on) in have:
                        s["skipped"] += 1
                        continue
                    if effort and s["tokens"] >= max_total_tokens:
                        log(f"token cap reached ({s['tokens']:,} >= {max_total_tokens:,}); stopping")
                        return s
                    try:
                        rec = run_item(item, config, rep, filter_on, llm_factory, fx)
                    except Exception as e:                     # not recorded -> retried by the next run
                        s["errors"] += 1
                        in_a_row += 1
                        log(f"  error {config} {item['id']}: {type(e).__name__}: {str(e)[:200]}")
                        if in_a_row >= MAX_ERRORS_IN_A_ROW:
                            log("too many errors in a row; stopping")
                            return s
                        continue
                    in_a_row = 0
                    append_jsonl(path, rec)
                    s["done"] += 1
                    s["tokens"] += tokens_of(rec)
        log(f"{config}: done {s['done']}, skipped {s['skipped']}, errors {s['errors']}, tokens {s['tokens']:,}")
    return s


def dry_factory(effort):
    return FakeLLM([LLMResult(text="Dry run answer.", tokens_in=10, tokens_out=5, stop_reason="completed")] * 10)


def real_factory(effort):
    from assistant.llm import OpenAILLM
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise SystemExit("OPENAI_API_KEY is missing (.env)")
    return OpenAILLM(key, None, effort)


def estimate(out_dir: Path, items_full: list[dict]) -> str:
    """Mean tokens per answer of the pilot, scaled to the full run."""
    R = read_jsonl(Path(out_dir) / "records.jsonl")
    lines, g5 = [], sum(q["group"] == "G5" for q in items_full)
    for config, (effort, reps) in CONFIGS.items():
        rs = [r for r in R if r["config"] == config and r["llm_calls"]]
        if not effort or not rs:
            continue
        tin = sum(c["tokens_in"] for r in rs for c in r["llm_calls"]) / len(rs)
        tout = sum(c["tokens_out"] for r in rs for c in r["llm_calls"]) / len(rs)
        n = (len(items_full) + g5) * reps
        usd = (tin * 0.20 + tout * 1.20) * n / 1e6
        lines.append(f"{config}: ~{tin:,.0f} in / {tout:,.0f} out per answer; full run ~{n} answers, "
                     f"~{(tin + tout) * n / 1e6:.2f}M tokens, ~${usd:.2f} (judge not included)")
    return "\n".join(lines) or "no LLM records in the pilot"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-total-tokens", type=int, default=MAX_TOTAL_TOKENS)
    ap.add_argument("--repeats", type=int, default=None)
    a = ap.parse_args(argv)
    configs = [c.strip() for c in a.configs.split(",")]
    if unknown := [c for c in configs if c not in CONFIGS]:
        raise SystemExit(f"unknown config: {unknown}")
    fx, qs = data.load(), questions.load()
    full = [q for q in qs if q["group"] != "draft"] + questions.explain_items(fx)
    items = [q for q in qs if q["group"] == "draft"] if a.pilot else full
    data.load_env()
    if not a.dry_run and any(CONFIGS[c][0] for c in configs):
        real_factory("low")                                    # fail early without a key
    out = data.RESULTS / a.run_id
    s = execute(out, configs, items, dry_factory if a.dry_run else real_factory, a.max_total_tokens, a.repeats,
                dry_run=a.dry_run, log=print)
    print(f"done {s['done']}, skipped {s['skipped']}, errors {s['errors']}, tokens {s['tokens']:,} -> {out}")
    if a.pilot:
        print(estimate(out, full))


if __name__ == "__main__":
    main()

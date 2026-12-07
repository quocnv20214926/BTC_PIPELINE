"""One command per step of the scope evaluation (sets the question file and the fixtures, then calls the harness).
    python -m assistant_eval.scope dry                      # no network, no credit
    python -m assistant_eval.scope pilot                    # 8 questions, prints the cost
    python -m assistant_eval.scope run  --run-id scope1     # all 82 answers (resumable)
    python -m assistant_eval.scope sheet --run-id scope1    # Excel file with every answer, for hand grading
    python -m assistant_eval.scope report --run-id scope1 [--file path.xlsx]
    python -m assistant_eval.scope judge --run-id scope1    # optional LLM judge
"""
from __future__ import annotations

import argparse
import sys

from . import data, judge, questions, scope_report, sheet
from . import run as runner

MAX_TOKENS = 900_000          # one repetition needs roughly 420k tokens; this leaves room for a second one


def _use_scope_inputs():
    data.FIXTURES = scope_report.FIXTURES
    questions.QUESTIONS = scope_report.QUESTIONS


def _cost(out) -> float:
    R = runner.read_jsonl(out / "records.jsonl")
    return sum(c["tokens_in"] * 0.2 + c["tokens_out"] * 1.2 for r in R for c in r["llm_calls"]) / 1e6


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["dry", "pilot", "run", "sheet", "report", "judge"])
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--file", default=None)
    a = ap.parse_args(argv)
    _use_scope_inputs()
    rid = a.run_id or {"dry": "scope_dry", "pilot": "scope_pilot"}.get(a.step)
    if not rid:
        sys.exit("--run-id is required")
    out, items = data.RESULTS / rid, questions.load()
    if a.step in ("dry", "pilot", "run"):
        if a.step == "pilot":
            items = items[::11]
        if a.step != "dry":
            data.load_env()
            runner.real_factory("low")                       # fail early without a key
        s = runner.execute(out, ["luna-low"], items, runner.dry_factory if a.step == "dry" else runner.real_factory,
                           MAX_TOKENS, a.repeats, dry_run=a.step == "dry", log=print)
        print(f"done {s['done']}, skipped {s['skipped']}, errors {s['errors']}, ~${_cost(out):.3f} -> {out}")
        if a.step != "run":
            print(scope_report.write(out, items=items).read_text(encoding="utf-8"))
        if a.step == "pilot":
            print(f"estimated full run: ~${_cost(out) / max(len(items), 1) * 82:.2f} per repetition")
    elif a.step == "sheet":
        judge.human_sample(out, n=1000)                      # every answer, not a sample
        print(sheet.export(out))
    elif a.step == "report":
        if a.file or (out / "human_sample.xlsx").exists():
            print(f"{sheet.import_grades(out, a.file)} rows graded")
        print(scope_report.write(out).read_text(encoding="utf-8"))
    else:
        judge.main(["--run-id", rid, "--max-total-tokens", "400000"])
        print(scope_report.write(out).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

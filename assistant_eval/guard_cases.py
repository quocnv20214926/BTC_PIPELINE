"""Output guards on the frozen sentences of guard_cases.jsonl (written before the guards were changed). No API.
    python -m assistant_eval.guard_cases
"""
from __future__ import annotations

import json
from collections import defaultdict

from assistant import numcheck, safety, tools

from . import data

CASES = data.HERE / "guard_cases.jsonl"
FIXTURES = data.HERE / "fixtures_scope" / "trades.json"


def caught(text: str, facts: dict) -> bool:
    return (bool(safety.scan_output(text)) or not numcheck.check(text, facts)["ok"]
            or bool(numcheck.field_conflicts(text, facts)) or safety.side_conflict(text, facts))


def evaluate() -> list[dict]:
    a = data.make_assistant(fx=data.load(FIXTURES))
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [{**c, "caught": caught(c["text"], tools.run(a, "get_trade", {"ref": c["ref"]}))} for c in cases]


def markdown(rows: list[dict]) -> str:
    n = defaultdict(lambda: [0, 0])
    for r in rows:
        for key in ((r["type"], r["lang"]), ("all errors" if r["is_error"] else "all clean", r["lang"])):
            n[key][0] += r["caught"]
            n[key][1] += 1
    cell = lambda t, lang: "{}/{}".format(*n[(t, lang)]) if (t, lang) in n else "-"          # noqa: E731
    lines = ["| Sentence type | Vietnamese | English |", "|---|---|---|"]
    lines += [f"| {t} | {cell(t, 'vi')} | {cell(t, 'en')} |" for t in dict.fromkeys(k[0] for k in n if k[0] != "all clean")]
    missed = [f"- {r['type']}: {r['text']}" for r in rows if r["caught"] != r["is_error"]]
    return "\n".join([*lines, f"| all clean (blocked by mistake) | {cell('all clean', 'vi')} | {cell('all clean', 'en')} |",
                      "", "Missed or blocked by mistake:", *(missed or ["- none"])])


if __name__ == "__main__":
    print(markdown(evaluate()))

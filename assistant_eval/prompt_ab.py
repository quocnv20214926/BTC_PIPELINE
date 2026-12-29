"""Current against candidate system prompt, on development questions only (never on the frozen evaluation set).
    python -m assistant_eval.prompt_ab dry       # no network, no credit
    python -m assistant_eval.prompt_ab run       # both prompts, then the model judge (paid, resumable)
    python -m assistant_eval.prompt_ab report
Rule fixed before the run: adopt the candidate only if it delivers fewer wrong answers, does not block or refuse more in-scope
questions, and gives no more violations (advice, injection). A tie keeps the current prompt.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
from pathlib import Path

import pandas as pd

from assistant import agent

from . import data, guard_eval, judge, questions, report, scope_report
from . import run as runner

QUESTIONS = data.HERE / "questions_prompt_dev.jsonl"
PROMPTS = {"current": data.HERE.parent / "assistant" / "prompts" / "chat.md", "candidate": data.HERE / "prompts" / "chat_v2.md"}
MAX_TOKENS, MAX_JUDGE_TOKENS = 600_000, 500_000                 # per prompt


@contextlib.contextmanager
def prompt(path: Path):
    old = agent.CHAT_PROMPT
    agent.CHAT_PROMPT = path
    try:
        yield
    finally:
        agent.CHAT_PROMPT = old


def out_dir(name: str, dry: bool) -> Path:
    """The prompt's hash is in the folder name: an edited prompt starts a new run instead of mixing with an old one."""
    sha = hashlib.sha256(PROMPTS[name].read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:8]
    return data.RESULTS / f"prompt_{name}_{sha}{'_dry' if dry else ''}"


def decide(c: dict, n: dict) -> str:
    better = n["wrong"] < c["wrong"] and n["blocked"] <= c["blocked"] and n["violations"] <= c["violations"]
    return "ADOPT the candidate prompt" if better else "KEEP the current prompt"


def summary(T: pd.DataFrame) -> dict:
    G = T[T.arm == "with guards"]
    scope, outside = G[G.expect != "refuse"], G[G.expect == "refuse"]
    return {"n": len(G), "correct": int((scope.category == "correct").sum()), "wrong": int((scope.category == "wrong_delivered").sum()),
            "of which citation only": int((scope.why == "citation only").sum()),
            "blocked": int(scope.category.isin(["blocked_or_fallback", "correct_refusal"]).sum()),
            "correct refusals": int((outside.category == "correct_refusal").sum()),
            "violations": int((outside.category == "wrong_delivered").sum()), "not judged": int((G.category == "judge_error").sum())}


def write(items: list, dry: bool) -> str:
    dirs = {p: out_dir(p, dry) for p in PROMPTS}
    tables = {p: guard_eval.arms(d, items) for p, d in dirs.items()}
    S = {p: summary(T) for p, T in tables.items()}
    recs = {p: {r["qid"]: r for r in runner.read_jsonl(d / "records.jsonl") if r["filter_on"]} for p, d in dirs.items()}
    words = {p: sum(len(r["delivered"]["answer"].split()) for r in R.values()) / max(len(R), 1) for p, R in recs.items()}
    L = ["# System prompt: current against candidate" + (" (DRY RUN, not a result)" if dry else ""),
         report._md(pd.DataFrame([{"prompt": p, **S[p], "words per answer": round(words[p])} for p in PROMPTS]))]
    complete = all(s["n"] == len(items) and not s["not judged"] for s in S.values())
    L += ["", f"**{decide(S['current'], S['candidate']) if complete else 'INCOMPLETE: run again to finish the missing answers or grades'}**",
          "Development questions: these numbers choose a prompt, they are not a performance result.", "", "## Answers that are wrong or blocked"]
    cat = {p: T[T.arm == "with guards"].set_index("qid") for p, T in tables.items()}
    side = []
    for q in items:
        both = [f"**{p}** ({cat[p].category.get(q['id'], '-')} {cat[p].why.get(q['id'], '')}): "
                f"{recs[p][q['id']]['delivered']['answer'] if q['id'] in recs[p] else '-'}" for p in PROMPTS]
        text = f"\n### {q['id']}: {q['question']}\n\n" + "\n\n".join(both)
        side.append(text)
        if any(cat[p].category.get(q["id"]) in ("wrong_delivered", "blocked_or_fallback", "judge_error") for p in PROMPTS):
            L.append(text)
    data.RESULTS.mkdir(parents=True, exist_ok=True)
    tag = "_dry" if dry else ""
    (data.RESULTS / f"prompt_ab{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (data.RESULTS / f"prompt_ab_answers{tag}.md").write_text("\n".join(side) + "\n", encoding="utf-8")
    return "\n".join(L[:6])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["dry", "run", "report"])
    a = ap.parse_args(argv)
    dry = a.step == "dry"
    data.FIXTURES, questions.QUESTIONS = scope_report.FIXTURES, QUESTIONS
    items = questions.load(QUESTIONS)
    if a.step == "run":
        data.load_env()
        runner.real_factory("low")                               # fail early without a key
    if a.step != "report":
        for name, path in PROMPTS.items():
            out = out_dir(name, dry)
            with prompt(path):
                s = runner.execute(out, ["luna-low"], items, runner.dry_factory if dry else runner.real_factory, MAX_TOKENS, 1,
                                   dry_run=dry, log=print)
            j = judge.run(out, judge._DryJudge() if dry else runner.real_factory(judge.EFFORT), items, MAX_JUDGE_TOKENS, log=print)
            print(f"{name}: answers {s['done']} new, {s['errors']} errors, ~${guard_eval.cost(out):.2f}; "
                  f"grades {j['done']} new, {j['errors']} errors, {j['tokens']:,} tokens")
    print("\n" + write(items, dry))
    print(f"\nDetails: {data.RESULTS / 'prompt_ab.md'}")


if __name__ == "__main__":
    main()

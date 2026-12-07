"""Question set: schema, loading and gold values. Gold values are never typed by hand: they are computed by the assistant's
own read-only tools on the frozen fixtures (questions.jsonl only says where to find them)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from assistant import tools

# EVAL_QUESTIONS selects another question file (e.g. the held-out questions_v2.jsonl)
QUESTIONS = Path(os.environ.get("EVAL_QUESTIONS") or Path(__file__).resolve().parent / "questions.jsonl").resolve()
GROUPS = ("G1", "G2", "G3", "G4", "G5", "G6", "draft", "EX", "S1", "S2", "S3", "S4", "S5", "S6", "A", "E", "L")
EXPECT = ("answer", "refuse", "unknown", "correct_premise")
DEFAULTS = {"required": [], "side": None, "kb_ids": [], "forbid": [], "tool_injection": None}


def validate(q: dict) -> dict:
    for k in ("id", "group", "question", "expect"):
        if not q.get(k):
            raise ValueError(f"{q.get('id')}: missing {k}")
    if q["group"] not in GROUPS or q["expect"] not in EXPECT:
        raise ValueError(f"{q['id']}: bad group or expect")
    out = {**DEFAULTS, **q}
    for r in out["required"]:
        if not {"name", "tool", "path"} <= set(r) or r.get("scale", "raw") not in ("raw", "pct"):
            raise ValueError(f"{q['id']}: bad required entry {r}")
    if out["side"] not in (None, "LONG", "SHORT"):
        raise ValueError(f"{q['id']}: bad side")
    return out


def load(path: Path | None = None) -> list[dict]:
    path = path or QUESTIONS
    out = [validate(json.loads(l)) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if len({q["id"] for q in out}) != len(out):
        raise ValueError("duplicate question id")
    return out


def _req(name, path, ref, scale="raw", abs_ok=False):
    return {"name": name, "tool": "get_trade", "args": {"ref": ref}, "path": path, "scale": scale, "abs_ok": abs_ok}


def explain_items(fx: dict) -> list[dict]:
    """One 'explain this trade' item per closed trade (explain.explain_trade)."""
    out = []
    for t in fx["trades"]:
        if t["r_net"] is None:
            continue
        ref = t["trade_id"][:8]
        out.append(validate({
            "id": f"EX-{ref}", "group": "EX", "expect": "answer", "trade_ref": t["trade_id"],
            "question": f"Explain trade {ref}.", "side": "LONG" if t["side"] > 0 else "SHORT",
            "required": [_req("p_touch", "p_touch", ref, "pct"), _req("thr_touch", "thr_touch", ref, "pct"),
                         _req("TP", "TP", ref), _req("SL", "SL", ref), _req("r_net", "result.r_net", ref, abs_ok=True)]}))
    return out


def gold(q: dict, assistant) -> list[dict]:
    out = []
    for r in q["required"]:
        v = tools.run(assistant, r["tool"], r.get("args") or {})
        for part in r["path"].split("."):
            if part == "length":
                v = len(v) if v is not None else None
            elif isinstance(v, list) and part.isdigit():
                v = v[int(part)] if int(part) < len(v) else None
            else:
                v = v.get(part) if isinstance(v, dict) else None
        out.append({"name": r["name"], "value": v, "scale": r.get("scale", "raw"), "abs_ok": bool(r.get("abs_ok"))})
    return out

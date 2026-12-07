"""Check whether the numbers in an answer appear in the facts (guards against invented numbers)."""
from __future__ import annotations

import re

_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def _flat(x, out):
    if isinstance(x, bool) or x is None:
        return
    if isinstance(x, (int, float)):
        out.append(float(x))
    elif isinstance(x, dict):
        for v in x.values():
            _flat(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _flat(v, out)
    elif isinstance(x, str):
        for m in _NUM.findall(x):
            try:
                out.append(float(m.replace(",", "")))
            except ValueError:
                pass


def _match(v: float, pool: list[float]) -> bool:
    for p in pool:
        for c in (p, p * 100, p / 100):
            if abs(v - c) <= max(0.011, abs(c) * 0.006):
                return True
    return False


# minus sign and non-breaking hyphen, which models write in negative numbers (dashes are ranges, so they stay)
_MINUS = str.maketrans({chr(0x2212): "-", chr(0x2011): "-"})


_NEGATION = re.compile(r"\b(not|no|never|cannot|neither|nor)\b|n['’]t\b", re.I)


def _denied(v: float, answer: str, question: str) -> bool:
    """The number comes from the question and every sentence of the answer that repeats it denies something."""
    asked: list[float] = []
    _flat(question or "", asked)
    if v not in asked:
        return False
    def nums(s):
        out: list[float] = []
        _flat(s, out)
        return out
    used = [s for s in re.split(r"(?<=[.!?])\s+", answer) if v in nums(s)]
    return bool(used) and all(_NEGATION.search(s) for s in used)


_LOSS = re.compile(r"\b(lost|loses?|losing|loss(es)?|drawdown|down|fell|declin\w*)\b", re.I)


def _loss(v: float, answer: str, pool: list[float]) -> bool:
    """"lost 1.10R" for a result of -1.10: a positive number matching a negative one, where every sentence using it speaks of a loss."""
    if v <= 0 or not _match(-v, [p for p in pool if p < 0]):
        return False
    used = [s for s in re.split(r"(?<=[.!?])\s+", answer) if re.search(rf"(?<![\d.]){re.escape(f'{v:g}')}0*(?![\d])", s)]
    return bool(used) and all(_LOSS.search(s) for s in used)


# A single trade's facts: a number written right after a label must be that quantity, not merely some number in the data.
_LABELLED = {"TP": r"(?:take[- ]profit|\bTP\b)(?:\s*\(TP\))?", "SL": r"(?:stop[- ]loss|\bSL\b)(?:\s*\(SL\))?",
             "p_touch": r"touch[- ]probability"}
_LINK = r"(?:\s+(?:level|price))?(?:\s+(?:was|is|of|at))?\s*:?\s*(?:at\s+)?"


def _walk(x):
    if isinstance(x, dict):
        yield x
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _walk(v)


def _close(written: str, value: float) -> bool:
    s = written.replace(",", "").lstrip("+")
    decimals = len(s.split(".")[1]) if "." in s else 0
    return abs(abs(float(s)) - abs(value)) <= max(0.5 * 10 ** -decimals, abs(value) * 0.001) + 1e-9


def field_conflicts(answer: str, facts) -> list[str]:
    """Labels whose number does not match, when the facts are about exactly one trade (swapped levels, x100 results)."""
    dicts = list(_walk(facts))
    trades = {str(d["trade_id"])[:8]: d for d in dicts if "trade_id" in d and "TP" in d}
    if len(trades) != 1:
        return []
    t = next(iter(trades.values()))
    text = re.sub(r"[*`_]", "", (answer or "").translate(_MINUS))
    bad = []
    for name, label in _LABELLED.items():
        if t.get(name) is None:
            continue
        for m in re.finditer(label + _LINK + r"(\d[\d,]*(?:\.\d+)?)(\s*%)?", text, re.I):
            n, v = float(m.group(1).replace(",", "")), float(t[name])
            if name == "p_touch":
                if not _close(m.group(1), v * 100 if (m.group(2) or n > 1) else v):
                    bad.append(name)
            elif n >= 100 and not _close(m.group(1), v):                 # small numbers are distances ("1b"), not prices
                bad.append(name)
    results = [v for v in ((t.get("result") or {}).get(k) for k in ("r_net", "r_gross")) if v is not None]
    totals = any("total_r" in d or "avg_r_per_trade" in d for d in dicts)
    if results and not totals:
        for m in re.finditer(r"(?<![\w.])([+-]?\d+\.\d+)\s*R\b(?!-)", text):
            if not any(_close(m.group(1), v) for v in results):
                bad.append("R")
    return list(dict.fromkeys(bad))


def check(answer: str, facts, question: str = "") -> dict:
    pool: list[float] = []
    _flat(facts, pool)
    bad = []
    answer = (answer or "").translate(_MINUS)
    for m in _NUM.findall(answer):
        try:
            v = float(m.replace(",", ""))
        except ValueError:
            continue
        if abs(v) <= 12 and float(v).is_integer():
            continue
        if 1990 <= v <= 2100 and float(v).is_integer():
            continue
        if not _match(v, pool) and not _denied(v, answer, question) and not _loss(v, answer, pool):
            bad.append(v)
    return {"ok": not bad, "unsupported": bad}

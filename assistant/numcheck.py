"""Kiểm tra số trong câu trả lời có nằm trong facts hay không (chống bịa số)."""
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


def check(answer: str, facts) -> dict:
    pool: list[float] = []
    _flat(facts, pool)
    bad = []
    for m in _NUM.findall(answer or ""):
        try:
            v = float(m.replace(",", ""))
        except ValueError:
            continue
        if abs(v) <= 12 and float(v).is_integer():
            continue
        if 1990 <= v <= 2100 and float(v).is_integer():
            continue
        if not _match(v, pool):
            bad.append(v)
    return {"ok": not bad, "unsupported": bad}

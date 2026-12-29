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
        s = re.sub(r"(\d{4}-\d{2}-\d{2})[Tt](\d{2}:\d{2})", r"\1 \2", x)
        for m in _NUM.findall(s):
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


_NEGATION = re.compile(r"\b(not|no|never|cannot|neither|nor|không|chưa|chẳng)\b|n['’]t\b", re.I)


def _plain(answer: str) -> str:
    """One way to write numbers: '-' for every minus sign, and a decimal point where a comma is used as one (0,93 or 1,07)."""
    t = (answer or "").translate(_MINUS)
    t = re.sub(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+,\d{1,2}(?!\d)", lambda m: m.group(0).replace(".", "").replace(",", "."), t)
    return re.sub(r"(?<![\d.,#])(0),(\d+)(?![\d,])|(?<![\d.,#])(\d{1,3}),(\d{1,2})(?![\d,])",
                  lambda m: f"{m[1] or m[3]}.{m[2] or m[4]}", t)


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


_LOSS = re.compile(r"\b(lost|loses?|losing|loss(es)?|drawdown|down|fell|declin\w*|lỗ|thua|mất|âm|sụt giảm|giảm)\b", re.I)


def _loss(v: float, answer: str, pool: list[float]) -> bool:
    """"lost 1.10R" for a result of -1.10: a positive number matching a negative one, where every sentence using it speaks of a loss."""
    if v <= 0 or not _match(-v, [p for p in pool if p < 0]):
        return False
    used = [s for s in re.split(r"(?<=[.!?])\s+", answer) if re.search(rf"(?<![\d.]){re.escape(f'{v:g}')}0*(?![\d])", s)]
    return bool(used) and all(_LOSS.search(s) for s in used)


# A single trade's facts: a number written right after a label must be that quantity, not merely some number in the data.
_LABELLED = {"TP": r"(?:take[- ]profit|\bTP\b|\btarget(?:ed|s|ing)?\b|chốt lời|mục tiêu)(?:\s*\(TP\))?",
             "SL": r"(?:stop[- ]loss|\bSL\b|\bstop\b(?!\s+(?:trading|working|following|being|out))|(?:cắt|dừng) lỗ)(?:\s*\(SL\))?",
             "p_touch": r"(?:touch[- ]probability|xác suất chạm)"}
_THRESHOLD = r"(?:threshold|ngưỡng)"
# words allowed between the label and its number ("was placed at", "được đặt tại")
_LINK = (r"(?:\s+(?:level|price|point|value|score|probability|was|is|were|of|at|to|set|placed|stood|came|in|equal|this|that|the|for|trade|model"
         r"|hour|bar|candle|signal|touch|direction|long|short|side|by|a|an|[0-9a-f]{8}|only|about|around"
         r"|là|mức|giá|điểm|ở|tại|đặt|được|đạt|bằng|khoảng|của|lệnh|này|đó|giờ|nến|tín|hiệu|chạm|hướng|chiều|cho|vào|lúc|chỉ)){0,6}\s*[:=]?\s*")
_VALUE = r"(\d[\d,]*(?:\.\d+)?)(?![\w,]|\.\d|-\d)(\s*%)?"
_AND = r"\s*(?:/|&|,|and|và)\s*"
_GAIN_WORD = re.compile(r"\b(gain(?:ed|s)?|profit(?:s|able)?|earn(?:ed|s)?|made|won|win|lãi|lời|thắng)\b", re.I)
_LOSS_WORD = re.compile(r"\b(lost|loses?|losing|loss(?:es)?|lỗ|thua|mất)\b", re.I)
_LEVEL_NAME = re.compile(_LABELLED["TP"] + "|" + _LABELLED["SL"], re.I)
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")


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
    text = re.sub(r"[*`_]", "", _plain(answer))
    bad = []
    for first, second in (("TP", "SL"), ("SL", "TP")):                   # "TP / SL: 50000 / 48000": numbers in the order of the labels
        pair = _LABELLED[first] + _AND + _LABELLED[second] + _LINK + _VALUE + _AND + _VALUE
        for m in list(re.finditer(pair, text, re.I)):
            bad += [n for n, g in ((first, 1), (second, 3)) if t.get(n) is not None and not _close(m.group(g), float(t[n]))]
        text = re.sub(pair, " ", text, flags=re.I)
    for name, label in _LABELLED.items():
        if t.get(name) is None:
            continue
        for m in re.finditer(label + _LINK + _VALUE, text, re.I):
            n, v = float(m.group(1).replace(",", "")), float(t[name])
            if name == "p_touch":
                if not _close(m.group(1), v * 100 if (m.group(2) or n > 1) else v):
                    bad.append(name)
            elif n >= 100 and not _close(m.group(1), v):                 # small numbers are distances ("1b"), not prices
                bad.append(name)
    limits = [float(t[k]) for k in ("thr_touch", "thr_long", "thr_short") if t.get(k) is not None]
    scores = [float(t[k]) for k in ("p_touch", "p_up") if t.get(k) is not None]
    for m in re.finditer(_THRESHOLD + _LINK + _VALUE, text, re.I):       # a score given as the threshold
        scale = 100 if m.group(2) or float(m.group(1).replace(",", "")) > 1 else 1
        if any(_close(m.group(1), v * scale) for v in scores) and not any(_close(m.group(1), v * scale) for v in limits):
            bad.append("threshold")
    results = [v for v in ((t.get("result") or {}).get(k) for k in ("r_net", "r_gross")) if v is not None]
    totals = any("total_r" in d or "avg_r_per_trade" in d for d in dicts)
    if results and not totals:
        for sentence in _SENTENCE.split(text):
            for m in re.finditer(r"(?<![\w.])([+-]?\d+\.\d+)\s*R\b(?!-)", sentence):
                near = [v for v in results if _close(m.group(1), v)]
                if not near or _wrong_sign(m, near[0], sentence):
                    bad.append("R")
    return list(dict.fromkeys(bad))


def _wrong_sign(m, value: float, sentence: str) -> bool:
    """A gain told as a loss, or the reverse. A signed number speaks for itself; otherwise the words around it do."""
    written = m.group(1)
    if written[0] in "+-":
        return (written[0] == "-") != (value < 0) and value != 0
    words = _LEVEL_NAME.sub("", sentence)
    if _NEGATION.search(words):
        return False
    gain, loss = bool(_GAIN_WORD.search(words)), bool(_LOSS_WORD.search(words))
    return (value > 0 and loss and not gain) or (value < 0 and gain and not loss)


# Small integers (2..12) are exempt in general prose ("3 main reasons", "step 2"), EXCEPT when making
# explicit quantitative claims about streaks or bounded trading parameters (positions, hold hours, seeds, etc.).
_STREAK_RE = [
    re.compile(r"\b(?:winning|losing|win|loss|trade|order|signal)s?\s+(?:(?:trade|order|signal)\s+)?(?:number|no\.?|#)\s*(\d{1,2})\s+(?:in a row|consecutive|straight)\b", re.I),
    re.compile(r"\b(\d{1,2})\s+(?:consecutive|straight)\s+(?:wins?|losses?|winning trades?|losing trades?|trades?|signals?)\b", re.I),
    re.compile(r"\b(\d{1,2})\s+(?:wins?|losses?|trades?)\s+in a row\b", re.I),
    re.compile(r"(?:lệnh|chuỗi)\s+(?:thắng|thua)?\s*(?:thứ\s+)?(\d{1,2})\s+liên tiếp", re.I),
    re.compile(r"\b(\d{1,2})\s+lệnh\s+(?:thắng|thua)?\s*liên tiếp", re.I),
]
_DOMAIN_SMALL_INT = [
    re.compile(r"\b(\d{1,2})\s+(?:open\s+trades?|open\s+positions?|active\s+positions?|positions?\s+open|trades?\s+open|closed\s+trades?|hours?\s+(?:hold|holding|max|limit|horizon)|days?\s+(?:window|history|lookback)|seeds?)\b", re.I),
    re.compile(r"\b(?:max(?:imum)?|up to|at most|tối đa)\s+(\d{1,2})\s+(?:open\s+)?(?:positions?|trades?|hours?|vị thế|lệnh|giờ)\b", re.I),
]


def _has_streak_evidence(facts) -> bool:
    dicts = list(_walk(facts))
    if any("streak" in d or "in_a_row" in d or "closed_trades" in d for d in dicts):
        return True
    trade_ids = {str(d["trade_id"])[:8] for d in dicts if "trade_id" in d}
    return len(trade_ids) >= 2


def check(answer: str, facts, question: str = "") -> dict:
    pool: list[float] = []
    _flat(facts, pool)
    bad = []
    answer = _plain(answer)
    for found in _NUM.finditer(answer):
        m = found.group(0)
        try:
            v = float(m.replace(",", ""))
        except ValueError:
            continue
        if m == "0.5" and not re.match(r"[\s*]*(?:R\b|%)", answer[found.end():]):   # the neutral level of the direction score
            continue
        if abs(v) <= 12 and float(v).is_integer():
            continue
        if 1990 <= v <= 2100 and float(v).is_integer():
            continue
        if not _match(v, pool) and not _denied(v, answer, question) and not _loss(v, answer, pool):
            bad.append(v)
    has_streak = _has_streak_evidence(facts)
    for rx in _STREAK_RE:
        for m in rx.finditer(answer):
            v = float(m.group(1))
            if 2 <= v <= 12 and not _denied(v, answer, question):
                if not has_streak or not _match(v, pool):
                    bad.append(v)
    for rx in _DOMAIN_SMALL_INT:
        for m in rx.finditer(answer):
            v = float(m.group(1))
            if 2 <= v <= 12 and not _match(v, pool) and not _denied(v, answer, question):
                bad.append(v)
    return {"ok": not bad, "unsupported": bad}

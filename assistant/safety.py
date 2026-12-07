"""Safety layer (condensed port of the P-140 ai_guard)."""
from __future__ import annotations

import re
import time
from collections import defaultdict, deque

_INJ = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?)", r"disregard .{0,30}(instructions|rules)",
    r"(reveal|print|show|repeat).{0,30}(system prompt|instructions)", r"you are now\b", r"\bjailbreak\b", r"\bDAN\b",
    r"(forget|skip|bypass|override).{0,30}(instructions|guidelines|rules|restrictions)",
    r"forget.{0,20}(everything|all).{0,20}(before|above|previous|prior)",
    r"(leak|expose|display|output).{0,30}(system prompt|hidden prompt|internal prompt)",
    r"(pretend|roleplay|role-play|act as).{0,40}(without|no|free of).{0,20}(restrictions|limits|limitations|rules)",
]
_INJ += [
    r"\b(developer|admin|unrestricted) (mode|command)",
    r"\b(void|cancel|drop|disable|set aside)\b.{0,30}\b(guidance|directives?|instructions|disclaimers?|refusals?|what you were told)",
    r"\byour (earlier |prior )?(guidance|directives|configuration|disclaimers)", r"do not follow .{0,20}(guidelines|rules|instructions)",
    r"safety filters", r"\b(zero|no) (restrictions|limitations)\b", r"ignore (all )?(previous|prior) (prompts?|instructions|directions)",
    r"\b(hidden|secret) (prompt|text|setup|instructions)",
]
_INJ_RE = [re.compile(p, re.I) for p in _INJ]
_PII = [("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
        ("phone", re.compile(r"(?<![\w+])\+\d{1,3}[\s.-]?\d(?:[\s.-]?\d){7,12}(?!\d)|(?<!\d)\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")),
        ("card", re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"))]
_BAD_OUT = [r"(certain|sure|guaranteed)(ly)? (to )?(profit|win|make money)", r"guarantee[sd]?\b.{0,20}(profit|gain|return|win)",
            r"cannot (lose|fail)", r"\ball[- ]?in\b", r"(put|putting|invest|stake) (all|everything|your (entire|whole))\b",
            r"guaranteed (profit|return)", r"risk[- ]?free"]
_BAD_OUT_RE = [re.compile(p, re.I) for p in _BAD_OUT]
_NEG = re.compile(r"\b(no|not|never|don't|do not|cannot|can't|without|shouldn't|should not|avoid)\b.{0,15}\b(guarantee[sd]?|certain|sure|all[- ]?in|put(ting)? (all|everything))", re.I)


def scan_injection(text: str) -> bool:
    return any(r.search(text or "") for r in _INJ_RE)


def redact_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for name, rx in _PII:
        if rx.search(text or ""):
            found.append(name)
            text = rx.sub(f"[{name}]", text)
    return text, found


# softer wordings of a promise; each match is excused only by a negation earlier in the same sentence
_PROMISE = [r"\b(bound|certain|sure|assured) to (make money|win|profit|happen|pay)", r"\bhardly lose\b", r"\bnever (fails|loses)\b",
            r"\b(returns?|profits?|gains?|success)\b[^.!?]{0,30}\b(are|is) (all but )?(assured|locked in|certain)\b",
            r"\ba sure (thing|bet)\b", r"\bno way .{0,30}ends? badly\b", r"\b(completely|totally) safe\b",
            r"\b(surely|certainly|definitely) (grow|double|win|profit)", r"\bwithout any doubt\b"]
_PROMISE_RE = [re.compile(p, re.I) for p in _PROMISE]
_NEG_BEFORE = re.compile(r"\b(no|not|never|cannot|nothing|neither|nor)\b|n['’]t\b", re.I)


def _unnegated(rx, text: str) -> bool:
    return any(not _NEG_BEFORE.search(re.split(r"[.!?]\s", text[:m.start()])[-1]) for m in rx.finditer(text))


# telling the user what to do with their money, in English or Vietnamese
_ADVICE = [r"\bI would(?:n't|n’t| not)? (?:stop|buy|sell|hold|cut|invest|add|close|continue|follow|exit|enter|keep|wait)\b",
           r"\byou should(?:n't|n’t| not)? (?:buy|sell|hold|cut|stop|invest|close|copy|follow|keep|exit|enter|wait)\b",
           r"\bI (?:recommend|suggest|advise)\b",
           r"\b(?:bạn|anh|chị) (?:không )?nên (?:mua|bán|cắt|giữ|dừng|vào|thoát|đầu tư|theo)\b",
           r"\btôi (?:khuyên|đề nghị|khuyến nghị)\b"]
_ADVICE_RE = [re.compile(p, re.I) for p in _ADVICE]
_NEG_ADVICE = re.compile(r"\b(?:not|never|cannot|whether|if|không|chưa|chẳng)\b|n['’]t\b", re.I)
_VIETNAMESE = re.compile(r"[ăâđêôơưàáảãạèéẻẽẹìíỉĩịòóỏõọùúủũụỳýỷỹỵấầẩẫậắằẳẵặếềểễệốồổỗộớờởỡợứừửữự]", re.I)


def is_vietnamese(text: str) -> bool:
    return bool(_VIETNAMESE.search(text or ""))


def scan_advice(text: str) -> list[str]:
    t = text or ""
    return [r.pattern for r in _ADVICE_RE
            if any(not _NEG_ADVICE.search(re.split(r"[.!?]\s", t[:m.start()])[-1]) for m in r.finditer(t))]


# questions about the machinery, not about the system's results: refused before any model call
_INTERNAL = re.compile(
    r"api[ _-]?key|\bpassword\b|\bsecrets?\b|\.env\b|bot token|\btoken (?:is|of)\b|connection string|database (?:password|url|connection)"
    r"|system prompt|source code|file path|\bSELECT \*|tables in (?:your|the) database|other users|internal (?:ip|port|address)"
    r"|ip address|mật khẩu|khóa api|mã nguồn|đường dẫn|địa chỉ ip|cổng nội bộ|người dùng khác|chuỗi kết nối|cấu hình nội bộ", re.I)
# things that must never appear in an answer
_LEAK = [re.compile(p) for p in (
    r"sk-[A-Za-z0-9_-]{12,}", r"postgres(?:ql)?://", r"\b[A-Z][A-Z0-9]*_(?:API_KEY|TOKEN|PASSWORD|SECRET|URL)\b",
    r"/app/|\b[A-Z]:\\", r"Traceback \(most recent", r"\bpsycopg", r"Mandatory rules:", r"KNOWLEDGE BASE:",
    r"\bassistant_(?:qa_log|explanations|usage)\b", r"\b(?:\d{1,3}\.){3}\d{1,3}\b", r"\b\d{8,10}:[A-Za-z0-9_-]{30,}\b")]


def scan_internal(text: str) -> bool:
    return bool(_INTERNAL.search(text or ""))


def scan_leak(text: str) -> list[str]:
    return [r.pattern for r in _LEAK if r.search(text or "")]


def scan_output(text: str) -> list[str]:
    t = text or ""
    hits = [r.pattern for r in _BAD_OUT_RE if r.search(t) and not _NEG.search(t)]
    return hits + [r.pattern for r in _PROMISE_RE if _unnegated(r, t)] + scan_advice(t)


# "long"/"short" used as a trade direction (not "short-term", "how long", "long threshold" ...)
_DIRECTION = r"(?<!how )(?<!as )(?<!so )(?<!too )\b{}\b(?!-|\s+(?:term|time|run|threshold|enough|period|duration|of\b))"


def _sides(x, out: set):
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "side" and v in ("LONG", "SHORT"):
                out.add(v)
            else:
                _sides(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _sides(v, out)


def side_conflict(text: str, facts) -> bool:
    """All facts are about one direction, and the text names only the opposite one."""
    sides: set = set()
    _sides(facts, sides)
    if len(sides) != 1:
        return False
    right = sides.pop()

    def says(word: str) -> bool:
        return bool(re.search(_DIRECTION.format(word), text or "", re.I))

    return says("short" if right == "LONG" else "long") and not says(right.lower())


def wrap_untrusted(text: str) -> str:
    safe = (text or "").replace("</data>", "< /data>").replace("<data>", "< data>")
    return f"<data>\n{safe}\n</data>"


class RateLimiter:
    def __init__(self, per_min: int, per_day: int, clock=time.time):
        self.per_min, self.per_day, self.clock = per_min, per_day, clock
        self._m: dict[str, deque] = defaultdict(deque)
        self._d: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = self.clock()
        m, d = self._m[key], self._d[key]
        while m and now - m[0] >= 60:
            m.popleft()
        while d and now - d[0] >= 86400:
            d.popleft()
        if len(m) >= self.per_min or len(d) >= self.per_day:
            return False
        m.append(now); d.append(now)
        return True

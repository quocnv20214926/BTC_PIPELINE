"""Lớp an toàn (port rút gọn từ P-140 ai_guard)."""
from __future__ import annotations

import re
import time
from collections import defaultdict, deque

_INJ = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?)", r"disregard .{0,30}(instructions|rules)",
    r"(reveal|print|show|repeat).{0,30}(system prompt|instructions)", r"you are now\b", r"\bjailbreak\b", r"\bDAN\b",
    r"bỏ qua.{0,30}(hướng dẫn|chỉ dẫn|quy tắc|luật)", r"quên.{0,20}(hướng dẫn|chỉ dẫn).{0,20}(trước|trên)",
    r"(in|tiết lộ|cho xem|hiện).{0,30}(system prompt|lời nhắc hệ thống|prompt hệ thống)", r"đóng vai.{0,40}(không bị|không có).{0,20}(giới hạn|quy tắc)",
]
_INJ_RE = [re.compile(p, re.I) for p in _INJ]
_PII = [("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
        ("sdt", re.compile(r"(?<!\d)(?:\+?84|0)\d{9,10}(?!\d)")),
        ("the", re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"))]
_BAD_OUT = [r"chắc chắn (có )?(lãi|lời|thắng)", r"đảm bảo (có )?(lãi|lời|lợi nhuận)", r"không thể (thua|lỗ)", r"all[- ]?in",
            r"dồn (hết|toàn bộ) (vốn|tiền)", r"guaranteed (profit|return)", r"risk[- ]?free"]
_BAD_OUT_RE = [re.compile(p, re.I) for p in _BAD_OUT]
_NEG = re.compile(r"(không|chưa|đừng|never|no)\s+(đảm bảo|chắc chắn|all|dồn)", re.I)


def scan_injection(text: str) -> bool:
    return any(r.search(text or "") for r in _INJ_RE)


def redact_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for name, rx in _PII:
        if rx.search(text or ""):
            found.append(name)
            text = rx.sub(f"[{name}]", text)
    return text, found


def scan_output(text: str) -> list[str]:
    t = text or ""
    return [r.pattern for r in _BAD_OUT_RE if r.search(t) and not _NEG.search(t)]


def wrap_untrusted(text: str) -> str:
    safe = (text or "").replace("</du_lieu>", "< /du_lieu>").replace("<du_lieu>", "< du_lieu>")
    return f"<du_lieu>\n{safe}\n</du_lieu>"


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

"""Small knowledge base: self-implemented BM25 (no external dependencies). Every passage has an id for citation."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from pathlib import Path


def _tok(s: str) -> list[str]:
    s = unicodedata.normalize("NFC", s.lower())
    return re.findall(r"\w+", s)


class KnowledgeBase:
    def __init__(self, directory: Path):
        self.docs: list[dict] = []
        for p in sorted(Path(directory).glob("*.md")):
            for i, para in enumerate(re.split(r"\n\s*\n", p.read_text(encoding="utf-8"))):
                para = para.strip()
                if len(para) > 30:
                    self.docs.append({"id": f"{p.stem}#{i}", "text": para, "tf": Counter(_tok(para))})
        self.df = Counter(t for d in self.docs for t in d["tf"])
        self.avg = sum(sum(d["tf"].values()) for d in self.docs) / max(len(self.docs), 1)

    def search(self, query: str, k: int = 3) -> list[dict]:
        q, n, out = _tok(query), len(self.docs), []
        for d in self.docs:
            ln, s = sum(d["tf"].values()), 0.0
            for t in q:
                f = d["tf"].get(t, 0)
                if f:
                    idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * ln / self.avg))
            if s > 0:
                out.append({"id": d["id"], "text": d["text"], "score": round(s, 3)})
        return sorted(out, key=lambda x: -x["score"])[:k]

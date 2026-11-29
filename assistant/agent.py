"""Agent hỏi-đáp: guardrail -> (LLM + tool | mẫu) -> kiểm số + an toàn -> log. Gọi SDK trực tiếp."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import explain as E, numcheck, safety, tools as T
from .kb import KnowledgeBase

CHAT_PROMPT = Path(__file__).with_name("prompts") / "chat.md"
REFUSE_INJ = "Tôi không thể làm theo yêu cầu đó. Tôi có thể giải thích lệnh, hiệu suất hoặc cách chiến lược hoạt động."
REFUSE_RATE = "Bạn hỏi hơi nhanh, vui lòng thử lại sau ít phút."
SAFE_FALLBACK = "Tôi không xác minh được các con số trong câu trả lời nên không đưa ra. Dữ liệu gốc (từ công cụ):\n"


def run_tool(a, name: str, args: dict):
    try:
        return T.run(a, name, args or {})
    except Exception as e:  # công cụ lỗi không được làm sập lượt hỏi
        return {"error": f"{type(e).__name__}: {e}"}


class Assistant:
    def __init__(self, store, settings, llm=None):
        self.store, self.settings, self.llm = store, settings, llm
        self.kb = KnowledgeBase(settings.kb_dir)
        self.limiter = safety.RateLimiter(settings.rate_per_min, settings.rate_per_day)

    # ---- chế độ mẫu (không cần khoá API) ----
    def _template(self, q: str, used: list, pool: list) -> str:
        ql = q.lower()
        if re.search(r"hiệu suất|kết quả|lãi|lỗ|tổng|thống kê|performance|r/dd|sụt giảm", ql):
            m = re.search(r"20\d\d-\d\d", ql)
            per = m.group(0) if m else ("30d" if "30" in ql else "month" if "tháng" in ql else "all")
            r = T.run(self, "performance", {"period": per}); used.append("performance"); pool.append(r)
            if "error" in r or not r.get("lenh_da_dong"):
                return "Chưa có lệnh đã đóng trong giai đoạn này."
            return (f"Giai đoạn {r['giai_doan']}: {r['lenh_da_dong']} lệnh đã đóng, tổng {r['tong_R']:+.2f}R, "
                    f"tỉ lệ thắng {r['ti_le_thang_pct']:.1f}%, sụt giảm tối đa {r['sut_giam_toi_da_R']:.2f}R. Đây là paper-trading, kết quả quá khứ không bảo đảm tương lai.")
        if re.search(r"đang mở|đang chạy|hiện tại|vốn", ql):
            r = T.run(self, "current_state", {}); used.append("current_state"); pool.append(r)
            n = len(r["lenh_dang_mo"])
            return f"Hiện có {n} lệnh đang mở/chờ khớp." + (" " + ", ".join(f"{x['ma_lenh']} {x['huong']}" for x in r["lenh_dang_mo"]) if n else "")
        if re.search(r"lệnh|vì sao|tại sao|lý do|vào", ql):
            ref = "last_loss" if re.search(r"thua|lỗ", ql) else "latest"
            rec = E.explain_trade(self.store, self.settings, None, ref)
            used.append("get_trade")
            if rec:
                pool.append(rec["facts"])
                return rec["text"]
            return "Chưa có lệnh nào phù hợp."
        hits = T.run(self, "search_knowledge", {"query": q}); used.append("search_knowledge"); pool.append(hits)
        if not hits:
            return "Tôi chưa có thông tin về câu hỏi này. Tôi trả lời được về lệnh, hiệu suất và cách chiến lược hoạt động."
        return hits[0]["text"] + f" [{hits[0]['id']}]"

    def _log(self, sid, q, ans, mode, model, used, flags, tin, tout, t0):
        return self.store.log_qa({"session_id": sid, "question": q, "answer": ans, "mode": mode, "model": model, "tools": used,
                                  "flags": flags, "tokens_in": tin, "tokens_out": tout, "latency_ms": int((time.time() - t0) * 1000)})

    def ask(self, question: str, session_id: str = "anon", history: list | None = None) -> dict:
        t0 = time.time()
        q, pii = safety.redact_pii((question or "")[:2000])
        flags = {"pii": pii}
        def out(ans, mode, model=None, used=(), tin=0, tout=0, **fl):
            flags.update(fl)
            return {"answer": ans, "mode": mode, "tools": list(used), "flags": flags,
                    "qa_id": self._log(session_id, q, ans, mode, model, list(used), flags, tin, tout, t0)}
        if not self.limiter.allow(session_id):
            return out(REFUSE_RATE, "blocked", rate_limited=True)
        if safety.scan_injection(q):
            return out(REFUSE_INJ, "blocked", injection=True)
        used: list = []; pool: list = []
        over = self.store.usage_today() >= self.settings.daily_token_budget
        if not (self.llm and self.settings.llm_enabled) or over:
            return out(self._template(q, used, pool), "template", used=used, budget_exhausted=over)
        msgs = [m for m in (history or [])[-6:] if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)]
        msgs.append({"role": "user", "content": q})
        system, tin, tout, text = CHAT_PROMPT.read_text(encoding="utf-8"), 0, 0, ""
        for _ in range(self.settings.max_iterations):
            r = self.llm.complete(system, msgs, self.settings.model_chat, self.settings.max_tokens, T.TOOLS)
            tin += r.tokens_in; tout += r.tokens_out
            self.store.add_usage(r.tokens_in, r.tokens_out)
            if not r.tool_calls:
                text = r.text.strip(); break
            msgs.append({"role": "assistant", "content": r.content})
            results = []
            for c in r.tool_calls:
                res = run_tool(self, c["name"], c["input"]); used.append(c["name"]); pool.append(res)
                results.append({"type": "tool_result", "tool_use_id": c["id"],
                                "content": safety.wrap_untrusted(json.dumps(res, ensure_ascii=False, default=str))})
            msgs.append({"role": "user", "content": results})
        if not text:
            text = "Tôi chưa trả lời được trong giới hạn số bước cho phép. Bạn thử hỏi cụ thể hơn."
        nc, bad = numcheck.check(text, pool), safety.scan_output(text)
        if bad:
            return out("Tôi không thể đưa ra nhận định đó. Đây là hệ thống thử nghiệm, không phải lời khuyên đầu tư.", "llm",
                       self.settings.model_chat, used, tin, tout, numbers_ok=nc["ok"], output_flags=bad)
        if not nc["ok"]:
            raw = json.dumps(pool[-1], ensure_ascii=False, default=str)[:800] if pool else "(không có)"
            return out(SAFE_FALLBACK + raw, "llm", self.settings.model_chat, used, tin, tout, numbers_ok=False, unsupported=nc["unsupported"])
        return out(text, "llm", self.settings.model_chat, used, tin, tout, numbers_ok=True)

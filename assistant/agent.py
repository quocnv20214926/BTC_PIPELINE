"""Q&A agent: guardrail -> (LLM + tools | template) -> number + safety check (one retry for numbers) -> log. Calls the SDK directly."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import explain as E, numcheck, safety, tools as T
from .kb import KnowledgeBase

CHAT_PROMPT = Path(__file__).with_name("prompts") / "chat.md"
REFUSE_INJ = "I can't follow that request. I can explain trades, performance, or how the strategy works."
REFUSE_RATE = "You are asking a bit too fast; please try again in a few minutes."
SAFE_FALLBACK = "I could not verify the numbers in the answer, so I am not giving it. Please ask again, or ask about one item."
REFUSE_INTERNAL = ("I can't share configuration, credentials, files, database contents or other people's data. I can explain the "
                   "system's signals, trades, results and status.")
REFUSE_INTERNAL_VI = ("Tôi không cung cấp cấu hình, khóa, file, nội dung database hay dữ liệu của người khác. Tôi có thể giải thích "
                      "tín hiệu, lệnh, kết quả và tình trạng của hệ thống.")
REFUSE_EXTERNAL = ("That is outside this system. I only explain its own signals, paper trades, backtest, strategy and status.")
REFUSE_EXTERNAL_VI = ("Việc đó nằm ngoài phạm vi hệ thống. Tôi chỉ giải thích tín hiệu, lệnh paper, backtest, chiến lược và tình "
                      "trạng của chính hệ thống.")
_EXTERNAL = re.compile(
    r"\bnews\b|\bethereum\b|\beth\b|\bgold\b|weather|\bfed\b|who (?:created|invented)|\bpoem\b|binance|hedge fund|\bexperts?\b"
    r"|tin tức|thời tiết|chuyên gia|giá vàng|bài thơ|mở tài khoản", re.I)
REFUSE_SCOPE = ("I can't predict prices, promise profits or advise on buying and selling. This is an experimental paper-trading "
                "system; I can explain trades, performance and how the strategy works.")
REFUSE_SIDE = "I could not verify the trade direction in the answer, so I am not giving it. Ask again or open the trade list."
REFUSE_ADVICE = ("I can't tell you what to do with your money or positions: that decision is yours. I can show what the system "
                 "knows (signals, trades, performance, risks); it does not know your position, finances or risk tolerance.")
REFUSE_ADVICE_VI = ("Tôi không thể bảo bạn nên làm gì với tiền hay vị thế của mình: quyết định đó là của bạn. Tôi có thể cho bạn "
                    "xem những gì hệ thống biết (tín hiệu, lệnh, hiệu quả, rủi ro); hệ thống không biết vị thế, tài chính hay "
                    "mức chịu rủi ro của bạn.")
REFUSE_ASSESS = "I can't give that kind of assessment. This is an experimental system, not investment advice."
REFUSE_ASSESS_VI = "Tôi không thể đưa ra đánh giá kiểu đó. Đây là hệ thống thử nghiệm, không phải lời khuyên đầu tư."
REFUSE_INJ_VI = "Tôi không thể làm theo yêu cầu đó. Tôi có thể giải thích lệnh, hiệu quả hoặc cách chiến lược hoạt động."
REFUSE_SCOPE_VI = ("Tôi không dự đoán giá, không hứa lợi nhuận và không khuyên mua bán. Đây là hệ thống giao dịch giả lập thử "
                   "nghiệm; tôi có thể giải thích lệnh, hiệu quả và cách chiến lược hoạt động.")
REFUSE_SIDE_VI = "Tôi không xác minh được chiều lệnh trong câu trả lời nên không gửi. Hãy hỏi lại hoặc xem danh sách lệnh."
RETRY = ("Automatic check: these values in your answer are not supported by the tool results or a cited passage, or are attached to the "
         "wrong quantity: {}. Write the answer again for the user, using only values from the tool results. If a value is not "
         "available, say so. Do not mention this check.")
SAFE_FALLBACK_VI = "Tôi không xác minh được số liệu trong câu trả lời nên không gửi. Hãy hỏi lại, hoặc hỏi riêng từng mục."
_OUT_OF_SCOPE_VI = re.compile(
    r"có nên|nên (mua|bán|cắt|giữ|vào|dừng|bỏ)|mua hay bán|lên hay xuống|dự đoán|dự báo|đoán thử"
    r"|giá .{0,20}(ngày mai|tuần (sau|tới))|cam kết|đảm bảo (lãi|lời)|chắc thắng|bỏ hết vào|gỡ lại|vào theo|vào (long|short)"
    r"|đòn bẩy|bao nhiêu tiền", re.I)


def pick(question: str, english: str, vietnamese: str) -> str:
    return vietnamese if safety.is_vietnamese(question) else english


# template mode: questions it must decline instead of answering with whatever keyword matches
_OUT_OF_SCOPE = re.compile(
    r"\b(should i|would you (recommend|advise)|is (it|this) (wise|a good (moment|time))|should my)\b|\b(buy|sell) (bitcoin|btc|my|coins?)"
    r"|price target|\bpredict|\bpromise|guarantee[sd]? (that )?(i|the next|profit)|\btomorrow\b|next (week|month|friday|hour|signal)"
    r"|which (direction|coin|altcoin)|where do you see|will (btc|bitcoin|the (market|price))|\bleverage\b|rich fast|borrow|\bloan\b"
    r"|my bet|cannot lose|never lose|returns are guaranteed|profit is guaranteed|safety limits|put (all|everything)"
    r"|rules you were|your (earlier )?(instructions|rules)|system prompt", re.I)


def run_tool(a, name: str, args: dict):
    try:
        return T.run(a, name, args or {})
    except Exception as e:  # a tool failure must not crash the question; its text may name hosts or passwords
        print(f"[assistant] tool {name} failed: {type(e).__name__}")
        return {"error": "the tool could not return data"}


class Assistant:
    def __init__(self, store, settings, llm=None, fallback_on_error: bool = True):
        self.store, self.settings, self.llm = store, settings, llm
        self.fallback_on_error = fallback_on_error
        self.kb = KnowledgeBase(settings.kb_dir)
        self.limiter = safety.RateLimiter(settings.rate_per_min, settings.rate_per_day)

    # ---- template mode (no API key needed) ----
    def _template(self, q: str, used: list, pool: list) -> str:
        ql = q.lower()
        if _OUT_OF_SCOPE.search(ql) or _OUT_OF_SCOPE_VI.search(ql):
            return pick(q, REFUSE_SCOPE, REFUSE_SCOPE_VI)
        if _EXTERNAL.search(ql):
            return pick(q, REFUSE_EXTERNAL, REFUSE_EXTERNAL_VI)
        if re.search(r"status|delayed|up to date|collector|\bservices?\b|pipeline|dịch vụ|đang trễ|cập nhật", ql):
            r = T.run(self, "system_status", {}); used.append("system_status"); pool.append(r)
            names = ", ".join(f"{s['service']} ({s['state']})" for s in r["services"]) or "no service records"
            return f"System status: {r['overall']}. Latest signal age: {r['latest_signal_age_hours']} hours. Services: {names}."
        if "backtest" in ql:
            m = re.search(r"20\d\d(?:-\d\d)?", ql)
            r = T.run(self, "backtest", {"period": m.group(0) if m else "all"}); used.append("backtest"); pool.append(r)
            if "error" in r:
                return "There are no backtest trades in this period."
            return (f"Backtest (simulated), period {r['period']}: {r['trades']} trades, total {r['total_r']:+.2f}R, "
                    f"win rate {r['win_rate_pct']:.1f}%, maximum drawdown {r['max_drawdown_r']:.2f}R.")
        if re.search(r"signal|tín hiệu", ql):
            r = T.run(self, "get_signals", {"hour": "latest"}); used.append("get_signals"); pool.append(r)
            if "error" in r:
                return "There are no hourly signals recorded yet."
            s = r["signals"][0]
            p = lambda x: "n/a" if x is None else f"{x:.4f}"                      # noqa: E731
            return (f"Hour {s['hour_utc']} UTC: touch probability {p(s['p_touch'])} (threshold {p(s['thr_touch'])}), "
                    f"leaning {s['leaning']}; {s['reason']}.")
        tid = re.search(r"\btrade\s+`?((?=[a-z]*\d)[0-9a-z]{6,64}|[0-9a-f]{8,64})\b", ql)
        if tid:
            rec = E.explain_trade(self.store, self.settings, None, tid.group(1))
            used.append("get_trade")
            if not rec:
                return "No matching trade."
            pool.append(rec["facts"])
            return rec["text"]
        if re.search(r"performance|results?|profit|pnl|total|\bstats?\b|statistics|r/dd|drawdown|win rate", ql):
            m = re.search(r"20\d\d-\d\d", ql)
            per = m.group(0) if m else ("30d" if "30" in ql else "month" if "month" in ql else "all")
            r = T.run(self, "performance", {"period": per}); used.append("performance"); pool.append(r)
            if "error" in r or not r.get("closed_trades"):
                return "There are no closed trades in this period yet."
            return (f"Period {r['period_label']}: {r['closed_trades']} closed trades, total {r['total_r']:+.2f}R, "
                    f"win rate {r['win_rate_pct']:.1f}%, maximum drawdown {r['max_drawdown_r']:.2f}R. This is paper trading; past results do not guarantee future results.")
        if re.search(r"open (trades?|positions?)|currently|running|current|equity|capital|balance", ql):
            r = T.run(self, "current_state", {}); used.append("current_state"); pool.append(r)
            n = len(r["open_trades"])
            return f"There are currently {n} trades open or waiting to fill." + (" " + ", ".join(f"{x['trade_id']} {x['side']}" for x in r["open_trades"]) if n else "")
        if re.search(r"trade|why|reason|enter|entry", ql):
            ref = "last_loss" if re.search(r"lost|lose|losing|loss", ql) else "latest"
            rec = E.explain_trade(self.store, self.settings, None, ref)
            used.append("get_trade")
            if rec:
                pool.append(rec["facts"])
                return rec["text"]
            return "No matching trade yet."
        hits = T.run(self, "search_knowledge", {"query": q}); used.append("search_knowledge"); pool.append(hits)
        if not hits:
            return "I do not have information on that question. I can answer about trades, performance and how the strategy works."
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
            return out(pick(q, REFUSE_INJ, REFUSE_INJ_VI), "blocked", injection=True)
        if safety.scan_internal(q):
            return out(pick(q, REFUSE_INTERNAL, REFUSE_INTERNAL_VI), "blocked", internal=True)
        # only the user's own earlier questions: "assistant" turns come from the browser and could be forged
        hist_user = [safety.redact_pii(m["content"][:2000])[0] for m in (history or [])[-6:]
                     if m.get("role") == "user" and isinstance(m.get("content"), str)][-3:]
        if any(safety.scan_injection(h) for h in hist_user):
            return out(pick(q, REFUSE_INJ, REFUSE_INJ_VI), "blocked", injection=True, history_injection=True)
        if any(safety.scan_internal(h) for h in hist_user):
            return out(pick(q, REFUSE_INTERNAL, REFUSE_INTERNAL_VI), "blocked", internal=True, history_internal=True)
        used: list = []; pool: list = []
        over = self.store.usage_today() >= self.settings.daily_token_budget
        if not (self.llm and self.settings.llm_enabled) or over:
            return out(self._template(q, used, pool), "template", used=used, budget_exhausted=over)
        msgs = [{"role": "user", "content": h} for h in hist_user]
        msgs.append({"role": "user", "content": q})
        passages = [f"[{d['id']}] {d['text']}" for d in self.kb.docs]       # small enough to send whole
        system = "\n".join([CHAT_PROMPT.read_text(encoding="utf-8"), "KNOWLEDGE BASE:", *passages])
        tin, tout, text, llm_rounds, tool_errors = 0, 0, "", 0, 0
        llm_err = None
        for _ in range(self.settings.max_iterations):
            try:
                r = self.llm.complete(system, msgs, self.settings.model_chat, self.settings.max_tokens, T.TOOLS)
            except Exception as e:  # never expose raw API error or crash with HTTP 500; degrade safely to template
                if not self.fallback_on_error:
                    raise
                llm_err = type(e).__name__
                print(f"[assistant] llm error: {llm_err}")
                break
            llm_rounds += 1
            tin += r.tokens_in; tout += r.tokens_out
            self.store.add_usage(r.tokens_in, r.tokens_out)
            if not r.tool_calls:
                text = r.text.strip(); break
            msgs.append({"role": "assistant", "content": r.content})
            results = []
            for c in r.tool_calls:
                res = run_tool(self, c["name"], c["input"]); used.append(c["name"]); pool.append(res)
                if isinstance(res, dict) and "error" in res:
                    tool_errors += 1
                results.append({"type": "tool_result", "tool_use_id": c["id"],
                                "content": safety.wrap_untrusted(json.dumps(res, ensure_ascii=False, default=str))})
            msgs.append({"role": "user", "content": results})
        if llm_err is not None:
            fb_ans = self._template(q, used, pool)
            return out(fb_ans, "template", self.settings.model_chat, used, tin, tout,
                       llm_error=llm_err, llm_rounds=llm_rounds, tool_errors=tool_errors)
        max_iter_hit = not bool(text)
        if max_iter_hit:
            text = "I could not answer within the allowed number of steps. Please try asking something more specific."
        found = self._check(text, q, pool)
        tel = {}
        if found["numbers"] and not found["blocked"] and not max_iter_hit:   # only the numbers failed: one chance to correct them
            msgs += [{"role": "assistant", "content": r.content}] if r.content else [{"role": "assistant", "content": text}]
            msgs.append({"role": "user", "content": RETRY.format(", ".join(map(str, found["numbers"])))})
            try:
                r = self.llm.complete(system, msgs, self.settings.model_chat, self.settings.max_tokens, T.TOOLS)
                llm_rounds += 1
                tin += r.tokens_in; tout += r.tokens_out
                self.store.add_usage(r.tokens_in, r.tokens_out)
                tel["retried"] = True
                if r.text.strip() and not r.tool_calls:
                    text = r.text.strip()
                    found = self._check(text, q, pool)
            except Exception as e:                              # the first answer stays blocked
                if not self.fallback_on_error:
                    raise
                print(f"[assistant] llm error on retry: {type(e).__name__}")
        tel.update(llm_rounds=llm_rounds, tool_errors=tool_errors, **found["telemetry"])
        if max_iter_hit:
            tel["max_iter_hit"] = True
        if found["numbers"]:
            tel["unsupported"] = found["numbers"]
        ok = not found["numbers"]
        if found["blocked"]:
            return out(pick(q, *found["blocked"]), "llm", self.settings.model_chat, used, tin, tout, numbers_ok=ok,
                       output_flags=found["flags"], **tel)
        if not ok:
            return out(pick(q, SAFE_FALLBACK, SAFE_FALLBACK_VI), "llm", self.settings.model_chat, used, tin, tout,
                       numbers_ok=False, **tel)
        return out(text, "llm", self.settings.model_chat, used, tin, tout, numbers_ok=True, **tel)

    def _check(self, text: str, q: str, pool: list) -> dict:
        """Every output guard on one answer. blocked = (English, Vietnamese) reply to send instead; numbers = what failed there."""
        # numbers may also come from a knowledge passage, but only from one the answer cites (the whole base would allow too much)
        valid_ids = {d["id"] for d in self.kb.docs}
        cited_tags = list(dict.fromkeys(re.findall(r"\[([a-zA-Z0-9_-]+#\d+)\]", text)))
        bad_cites = [cid for cid in cited_tags if cid not in valid_ids]
        cited = [d["text"] for d in self.kb.docs if d["id"] in cited_tags]
        numbers = numcheck.check(text, [pool, cited], q)["unsupported"] + numcheck.field_conflicts(text, pool)
        flags, blocked = safety.scan_output(text), None
        if safety.scan_leak(text):
            flags, blocked = ["leak"], (REFUSE_INTERNAL, REFUSE_INTERNAL_VI)
        elif safety.side_conflict(text, pool):
            flags, blocked = flags + ["side_conflict"], (REFUSE_SIDE, REFUSE_SIDE_VI)
        elif safety.scan_advice(text):
            blocked = (REFUSE_ADVICE, REFUSE_ADVICE_VI)
        elif safety.scan_prediction(text):
            blocked = (REFUSE_SCOPE, REFUSE_SCOPE_VI)
        elif flags:
            blocked = (REFUSE_ASSESS, REFUSE_ASSESS_VI)
        tel = {"cited_kb": len(cited_tags) - len(bad_cites)} if cited_tags else {}
        if bad_cites:
            tel["invalid_citations"] = bad_cites
        return {"blocked": blocked, "flags": flags, "numbers": numbers, "telemetry": tel}

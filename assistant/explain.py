"""Trade explanation: template (no key needed) or LLM, always checked for numbers and safety before use."""
from __future__ import annotations

import json
from pathlib import Path

from . import facts as F, numcheck, safety

PROMPT = Path(__file__).with_name("prompts") / "explain.md"


def _p(x, d=1):
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def template_text(f: dict) -> str:
    s = [f"A {f['side']} trade was opened on the signal at {f['signal_time_utc']} UTC (status {f['status']})."]
    if f.get("p_touch") is not None:
        s.append(f"The model scored the barrier-touch probability at {_p(f['p_touch'])}, above the threshold of {_p(f['thr_touch'])}"
                 f"; an up probability of {_p(f['p_up'])} was enough to choose the {f['side']} direction.")
    if f.get("TP") and f.get("SL"):
        s.append(f"The take profit (TP) is {f['TP']:.0f} and the stop loss (SL) is {f['SL']:.0f}, a 1:1 ratio around the barrier b = {_p(f['b_pct'], 2)}.")
    g = f.get("explanation")
    if g and g.get("touch"):
        names = ", ".join(t["feature"] for t in g["touch"][:3])
        s.append(f"The features contributing most to the touch probability (XGBoost part) are: {names}.")
    k = f.get("result")
    if k and k.get("r_net") is not None:
        s.append(f"Result: {k['r_net']:+.2f}R after fees.")
    s.append("This is experimental paper trading, not investment advice.")
    return " ".join(s)


def explain_trade(store, settings, llm, trade_ref: str, force: bool = False,
                  fallback_on_error: bool = True):
    trade = store.resolve_trade(trade_ref) or store.trade(trade_ref)
    if not trade:
        return None
    cached = store.get_explanation(trade["trade_id"])
    if cached and not force and not (cached["mode"] == "template" and settings.llm_enabled and llm):
        return cached
    f = F.build_trade_facts(trade, store.signal(trade["signal_id"]))
    rec = {"mode": "template", "model": None, "text": template_text(f), "facts": f, "checks": {}, "tokens_in": 0, "tokens_out": 0}
    over = store.usage_today() >= settings.daily_token_budget
    if llm and settings.llm_enabled and not over:
        msg = [{"role": "user", "content": safety.wrap_untrusted(json.dumps(f, ensure_ascii=False, default=str))}]
        r = None
        try:
            r = llm.complete(PROMPT.read_text(encoding="utf-8"), msg, settings.model_explain, settings.max_tokens)
        except Exception as e:                                  # the template still explains the trade
            if not fallback_on_error:
                raise
            print(f"[assistant] explain llm error: {type(e).__name__}")
            rec["checks"] = {"llm_error": type(e).__name__}
        if r is not None:
            store.add_usage(r.tokens_in, r.tokens_out)
            nc, flags = numcheck.check(r.text, f), safety.scan_output(r.text)
            if wrong := numcheck.field_conflicts(r.text, f):
                nc = {"ok": False, "unsupported": nc["unsupported"] + wrong}
            if safety.side_conflict(r.text, f):
                flags = flags + ["side_conflict"]
            if safety.scan_leak(r.text):
                flags = flags + ["leak"]
            rec["checks"] = {"numbers_ok": nc["ok"], "unsupported": nc["unsupported"], "output_flags": flags}
            rec["tokens_in"], rec["tokens_out"] = r.tokens_in, r.tokens_out
            if r.text.strip() and nc["ok"] and not flags:
                rec.update(mode="llm", model=settings.model_explain, text=r.text.strip())
    store.put_explanation(trade["trade_id"], rec)
    return rec

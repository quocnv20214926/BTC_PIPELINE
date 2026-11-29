"""Giải thích lệnh: mẫu (không cần khoá) hoặc LLM, luôn kiểm số và an toàn trước khi dùng."""
from __future__ import annotations

import json
from pathlib import Path

from . import facts as F, numcheck, safety

PROMPT = Path(__file__).with_name("prompts") / "explain.md"


def _p(x, d=1):
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def template_text(f: dict) -> str:
    s = [f"Lệnh {f['huong']} mở theo tín hiệu lúc {f['thoi_diem_tin_hieu_utc']} UTC (trạng thái {f['trang_thai']})."]
    if f.get("xac_suat_cham") is not None:
        s.append(f"Mô hình chấm xác suất chạm biên là {_p(f['xac_suat_cham'])}, vượt ngưỡng {_p(f['nguong_cham'])}"
                 f"; xác suất giá lên {_p(f['xac_suat_len'])} đủ để chọn hướng {f['huong']}.")
    if f.get("TP") and f.get("SL"):
        s.append(f"Mục tiêu (TP) {f['TP']:.0f} và cắt lỗ (SL) {f['SL']:.0f}, tỉ lệ 1:1 theo biên b = {_p(f['b_pct'], 2)}.")
    g = f.get("giai_thich")
    if g and g.get("cham"):
        names = ", ".join(t["dac_trung"] for t in g["cham"][:3])
        s.append(f"Các đặc trưng đóng góp nhiều nhất vào xác suất chạm (phần XGBoost): {names}.")
    k = f.get("ket_qua")
    if k and k.get("R_rong") is not None:
        s.append(f"Kết quả: {k['R_rong']:+.2f}R sau phí.")
    s.append("Đây là paper-trading thử nghiệm, không phải lời khuyên đầu tư.")
    return " ".join(s)


def explain_trade(store, settings, llm, trade_ref: str, force: bool = False):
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
        r = llm.complete(PROMPT.read_text(encoding="utf-8"), msg, settings.model_explain, 600)
        store.add_usage(r.tokens_in, r.tokens_out)
        nc, flags = numcheck.check(r.text, f), safety.scan_output(r.text)
        rec["checks"] = {"numbers_ok": nc["ok"], "unsupported": nc["unsupported"], "output_flags": flags}
        rec["tokens_in"], rec["tokens_out"] = r.tokens_in, r.tokens_out
        if r.text.strip() and nc["ok"] and not flags:
            rec.update(mode="llm", model=settings.model_explain, text=r.text.strip())
    store.put_explanation(trade["trade_id"], rec)
    return rec

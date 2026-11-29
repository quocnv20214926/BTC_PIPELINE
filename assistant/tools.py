"""Công cụ chỉ-đọc cho agent. Mọi số trả về đều đã được tính sẵn, LLM chỉ diễn đạt lại."""
from __future__ import annotations

from . import facts as F, metrics, views
from .store import now_ms

TOOLS = [
    {"name": "get_trade", "description": "Lấy dữ kiện của một lệnh (lý do vào, xác suất, TP/SL, kết quả, đặc trưng đóng góp). ref: 'latest', 'last_loss' hoặc mã lệnh.",
     "input_schema": {"type": "object", "properties": {"ref": {"type": "string"}}, "required": ["ref"]}},
    {"name": "list_trades", "description": "Liệt kê lệnh gần đây (tối đa 20). status tuỳ chọn: OPEN, PENDING, TP, SL, TIMEOUT, ANOMALY, CANCELLED.",
     "input_schema": {"type": "object", "properties": {"limit": {"type": "integer"}, "status": {"type": "string"}}}},
    {"name": "performance", "description": "Thống kê hiệu suất đã đóng. period: all, 30d, month, ytd, hoặc YYYY-MM.",
     "input_schema": {"type": "object", "properties": {"period": {"type": "string"}}}},
    {"name": "current_state", "description": "Lệnh đang mở/chờ khớp và vốn paper hiện tại.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "search_knowledge", "description": "Tìm trong tài liệu chiến lược, kết quả kiểm chứng, rủi ro, thuật ngữ. Trả về đoạn có id để trích dẫn.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
]
READ_ONLY = {t["name"] for t in TOOLS}


def run(a, name: str, args: dict):
    st, cfg = a.store, a.settings
    if name == "get_trade":
        t = st.resolve_trade(args.get("ref", ""))
        if not t:
            return {"error": "không tìm thấy lệnh"}
        out = F.build_trade_facts(t, st.signal(t["signal_id"]))
        out["vi_the_pct_von"] = views._position_pct(t, cfg)      # giá trị vị thế / vốn (%), để nhà đầu tư chia khối lượng tương tự
        return out
    if name == "list_trades":
        n = max(1, min(int(args.get("limit") or 10), 20))
        sts = [args["status"].upper()] if args.get("status") else None
        return [{"ma_lenh": t["trade_id"][:8], "huong": t["side_name"], "trang_thai": t["status"], "R_rong": t.get("r_net"),
                 "gio_utc": F.ms_to_dt(t["hour_open_ms"]).strftime("%Y-%m-%d %H:%M")} for t in st.trades(sts, n)]
    if name == "performance":
        try:
            lo, hi, label = metrics.period_bounds(args.get("period") or "all", now_ms())
        except ValueError as e:
            return {"error": str(e)}
        out = metrics.performance(metrics.window(st.trades(), lo, hi), cfg.start_equity)
        out["giai_doan"] = label
        return out
    if name == "current_state":
        op = st.trades(["OPEN", "PENDING"])
        return {"von_paper": st.state().get("equity"),
                "lenh_dang_mo": [{"ma_lenh": t["trade_id"][:8], "huong": t["side_name"], "trang_thai": t["status"],
                                  "TP": t.get("tp"), "SL": t.get("sl")} for t in op]}
    if name == "search_knowledge":
        return a.kb.search(args.get("query", ""))
    return {"error": f"công cụ không tồn tại: {name}"}

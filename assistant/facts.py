"""Dựng 'sự thật' (facts) cho một lệnh từ dữ liệu đã tính sẵn. LLM chỉ được diễn đạt lại các số trong đây."""
from __future__ import annotations

from .store import ms_to_dt

# Mô tả ngắn các nhóm đặc trưng (khớp theo tiền tố/từ khoá trong tên). Đặc trưng lạ -> mô tả mặc định.
_GLOSS = [
    ("rv", "độ biến động thực hiện (realized volatility) của giá"),
    ("vol", "độ biến động / khối lượng giao dịch"),
    ("ret", "lợi suất giá trong khoảng thời gian tương ứng"),
    ("mom", "động lượng giá"),
    ("rsi", "chỉ báo RSI (quá mua / quá bán)"),
    ("atr", "biên độ dao động trung bình (ATR)"),
    ("funding", "funding rate của hợp đồng vĩnh cửu"),
    ("oi", "open interest (vị thế mở)"),
    ("basis", "chênh lệch giá futures so với spot"),
    ("taker", "áp lực mua/bán chủ động (taker)"),
    ("liq", "thanh lý vị thế"),
    ("ls_", "tỷ lệ vị thế long/short"),
    ("hour", "giờ trong ngày (hiệu ứng theo phiên)"),
    ("dow", "thứ trong tuần"),
    ("range", "biên độ nến"),
    ("ema", "đường trung bình động mũ (EMA)"),
    ("sma", "đường trung bình động (SMA)"),
]
DEFAULT_GLOSS = "đặc trưng đầu vào của mô hình (chưa có mô tả riêng)"


def gloss(name: str) -> str:
    n = (name or "").lower()
    for key, text in _GLOSS:
        if key in n:
            return text
    return DEFAULT_GLOSS


def _top(block: dict | None) -> list[dict]:
    if not block:
        return []
    return [{"dac_trung": t["feature"], "y_nghia": gloss(t["feature"]), "gia_tri": t.get("value"),
             "dong_gop": t.get("contrib"), "tac_dong": "đẩy lên" if (t.get("contrib") or 0) > 0 else "kéo xuống"}
            for t in block.get("top", [])]


def build_trade_facts(trade: dict, signal: dict | None) -> dict:
    sg = (signal or {}).get("signal") or {}
    dc = (signal or {}).get("decision") or {}
    ex = (signal or {}).get("explain")
    closed = trade.get("r_net") is not None
    f = {
        "ma_lenh": trade["trade_id"][:8],
        "huong": trade["side_name"],
        "trang_thai": trade["status"],
        "thoi_diem_tin_hieu_utc": ms_to_dt(trade["hour_open_ms"]).strftime("%Y-%m-%d %H:%M"),
        "gia_dong_cua": (signal or {}).get("close"),
        "xac_suat_cham": sg.get("p_touch"), "nguong_cham": sg.get("thr_touch"),
        "xac_suat_len": sg.get("p_up"), "do_tu_tin_huong": sg.get("conf"),
        "nguong_long": sg.get("thr_long"), "nguong_short": sg.get("thr_short"),
        "b_pct": trade.get("b_pct"),
        "TP": trade.get("tp") or dc.get("tp_ref"), "SL": trade.get("sl") or dc.get("sl_ref"),
        "gia_vao": trade.get("entry"), "vao_bang_limit_maker": trade.get("maker"),
        "rui_ro_moi_lenh": trade.get("risk_frac"),
        "luat": dc.get("rule"),
        "ket_qua": ({"gia_thoat": trade.get("exit_price"), "R_gop": trade.get("r_gross"), "R_rong": trade.get("r_net"),
                     "pct_tai_khoan": trade.get("pnl_pct")} if closed else None),
        "giai_thich": ({"cham": _top(ex.get("touch")), "huong": _top(ex.get("direction")),
                        "luu_y": ex.get("note")} if ex else None),
    }
    return f

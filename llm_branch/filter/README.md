# Bộ lọc tin cho nhánh LLM

Thiết kế: `docs/superpowers/specs/2026-11-26-news-filter-design.md`. Kế hoạch: `docs/superpowers/plans/2026-11-26-news-filter.md`.

```
python llm_branch/filter/run_filter.py                                       # chạy toàn bộ
python -m unittest discover -s llm_branch/filter -p "test_*.py" -v           # test
```

| Module | Việc |
|---|---|
| `items.py` | Bước A: gom Fed, FRED, CoinDesk thành một bảng chung; bỏ mục không phải tin; lọc phát biểu Fed theo chủ đề; rút gọn văn bản dài; gộp tin trùng |
| `categorize.py` | Xếp tin vào 18 nhóm bằng quy tắc dạng dữ liệu (`RULES`, `FRED_GROUPS`, `ALWAYS_KEEP`) |
| `impact.py` | Bước B: đo biến động BTC 4h sau tin so với mốc cùng giờ trong tuần (±4 tuần) trên năm 2024; tính CI bootstrap theo ngày, hiệu chỉnh Holm; ra trọng số nhóm |
| `digest.py` | Bản tin mỗi ngày D gồm tin trong [D − 7 ngày, D), chọn theo trọng số × mức giảm theo tuổi tin (bán rã 3 ngày) và giới hạn số tin/token |
| `run_filter.py` | Chạy nối các bước, ghi `historical_data/news_digest/` |

**Cách đọc `impact_2024.csv`:**
- **`impact`:** biến động 4h sau tin chia cho mốc cùng giờ. > 1 nghĩa là sau tin giá biến động mạnh hơn bình thường.
- **`ci_lo`, `ci_hi`:** khoảng tin cậy 95%. Nhóm được giữ khi `ci_lo` > 1.
- **`pre_ratio`:** biến động 4h trước tin. Nếu > `impact` thì nhóm là tin tường thuật (`reactive`): giá đã chạy trước rồi mới có tin. Nhóm này bị giảm một nửa trọng số và tối đa 5 tin mỗi bản tin.
- **`p_holm`:** p-value đã hiệu chỉnh cho việc kiểm định nhiều nhóm cùng lúc.
- **Nhóm luôn giữ** (Fed, FRED) không phụ thuộc phép đo; số liệu của các nhóm này chỉ để làm bằng chứng.

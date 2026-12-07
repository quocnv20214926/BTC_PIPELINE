# Tiêu chí đi tiếp sang test (gpt-5.6-luna)

Ghi ngày 2026-12-03, trước khi gọi bất kỳ ngày dev hay leak nào của model này (mới chỉ chạy `check_llm.py`).
Người soạn: Claude (đề xuất cho tác giả); tác giả có thể bỏ, nhưng không được sửa sau khi đã xem kết quả dev.

Chạy test (từ 2026-08-01) chỉ khi trên dev (2026-04-01 -> 2026-07-31), nhánh chính E1:
1. macro-F1 cao hơn baseline B0 tốt nhất trên dev, và
2. khoảng tin cậy 95% (bootstrap theo tuần) của chênh lệch macro-F1 đó không chứa 0.

Không đạt thì dừng ở dev, báo cáo đầy đủ mọi nhánh, và không kết luận gì về hiệu năng trên test.
Các nhánh E0, E2, E4, E5, E6 chỉ để phân tích, không dùng để chọn nhánh khác cho test.

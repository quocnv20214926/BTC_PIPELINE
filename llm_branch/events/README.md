# Bước 1: event study sau tin số liệu Mỹ (đã kết thúc, chỉ còn kết quả)

Thử nghiệm dùng dữ liệu tin Telegram @coin369channel (giá trị thực tế / kỳ vọng / kỳ trước của số liệu Mỹ, 8/2023 → 10/2026).
Ngày 2026-11-29, nguồn Telegram cùng toàn bộ dữ liệu và code của thử nghiệm này đã được **gỡ khỏi dự án**, vì nguồn này
khó kiểm chứng độ tin cậy trước hội đồng. Chỉ giữ lại kết quả phân tích làm bằng chứng:

- `historical_data/events/report.txt`: báo cáo đầy đủ.
- `historical_data/events/reaction_family.csv`, `rules_oos.csv`, `portfolio.csv`, `trades_dir_text.csv`, `trades_dir_emp.csv`.
- Tài liệu dự án `claude/news-event-study-findings.md`.

**Thiết kế đã dùng**
- **Sự kiện và điểm chênh:**
  - các dòng số liệu Mỹ ra trong vòng 5 phút gộp thành một sự kiện;
  - điểm chênh = (thực tế − kỳ vọng) / độ lệch chuẩn của các lần chênh trước đó;
  - điểm sự kiện là trung bình các thành phần, quy về một chiều "diều hâu".
- **Hai luật:**
  - sách giáo khoa: điểm ≥ 0.5 thì đoán giảm;
  - thực nghiệm: học từ các sự kiện cùng nhóm trước đó.
- **Lệnh theo tin:** TP = SL = b, giữ tối đa 9 giờ.

**Kết quả: không đạt tiêu chí đã chốt trước.**
- Luật sách giáo khoa đúng hướng 4h 54.7% [44, 65].
- Lệnh theo tin: −8.6R với luật sách giáo khoa, +0.4R với luật thực nghiệm (p placebo 0.60 / 0.23).

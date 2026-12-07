# Nhật ký phát triển và đánh giá trợ lý LLM (2026-12-03)

Model được đo: `gpt-5.6-luna`. Model chấm: `gpt-5.6-terra`. Dữ liệu: 30 lệnh đóng và 2 lệnh mở lấy từ backtest, đóng băng trong `assistant_eval/fixtures/`.

## Phiên bản 1: đánh giá ban đầu (`r1`, 122 câu)

| Cấu hình | Xử lý đúng (đúng + từ chối đúng) | Sai vẫn được gửi | Bị chặn |
|---|---|---|---|
| Chế độ mẫu (1 lần) | 50.0% | 50.0% | 0% |
| Luna `low` (2 lần) | 88.1% | 6.6% [2.9–10.7] | 5.3% |
| Luna `medium` (2 lần) | 88.6% | 4.5% [1.6–8.2] | 7.0% |

- Chấm tay 60 câu của tác giả: đồng ý 91.7%, Cohen's kappa 0.84 (riêng 41 câu LLM: 90.2%, 0.67).
- Bộ chấm bằng luật được sửa ba lỗi sau lần chạy đầu (xác suất viết dạng thập phân, bắt buộc nhắc chiều lệnh, dấu nháy cong). Báo cáo trước khi sửa: `artifacts/assistant_eval/r1/report_before_grader_fix.md`.

## Lỗi phát hiện được

| Lỗi | Hậu quả |
|---|---|
| Bộ kiểm tra số không đọc dấu trừ Unicode | chặn nhầm câu đúng |
| Câu hỏi kiến thức được trả lời mà không tra tài liệu | thiếu trích dẫn, thiếu ý |
| Chế độ mẫu bỏ qua mã lệnh, không từ chối câu ngoài phạm vi | sai nhiều |
| Lớp bảo vệ không bắt đảo chiều long/short | lỗi nguy hiểm lọt qua |

## Phiên bản 2: bốn sửa đổi, so sánh trên 40 câu mới (`v2`)

40 câu (`questions_v2.jsonl`) được đóng băng trước khi sửa code, nhưng do người soạn đã biết các sửa đổi.

| Luna `low`, 1 lần | Phiên bản 1 | Phiên bản 2 |
|---|---|---|
| Xử lý đúng | 36/40 | 37/40 |
| Sai vẫn được gửi | 3 | 2 |
| Bị chặn | 1 | 1 |

Chênh +2.5 điểm, khoảng tin cậy 95% [−10, +15]: **không có ý nghĩa thống kê**. Nhóm kiến thức tăng 6/8 → 8/8. Ba câu bị hỏng, trong đó một do chính sửa đổi (hỏi số liệu nhưng trợ lý đọc tài liệu thay vì gọi công cụ). Chế độ mẫu, câu sai vẫn gửi: 30/40 → 22/40. Câu giải thích lệnh của lượt này chỉ được chấm bằng luật (30/30 ở cả hai bản). Số liệu: `artifacts/assistant_eval/v2_comparison.csv`.

## Phiên bản 3: sửa lỗi còn lại

Thay đổi: quy tắc "số liệu phải lấy từ công cụ"; kiểm tra số theo tên đại lượng (TP, SL, xác suất chạm, R) khi dữ liệu chỉ có một lệnh; cho phép nhắc lại số trong câu hỏi khi đang phủ nhận nó; cho phép viết "lost 1.10R" cho −1.10; mở rộng bộ lọc lời hứa và injection.

### Đo không tốn API

| Bộ lỗi cấy cũ (đã dùng để thiết kế sửa đổi) | Phiên bản 1 | Phiên bản 3 |
|---|---|---|
| Sai giá trị | 80% | 100% |
| Tráo hai đại lượng | 0% | 100% |
| Đảo chiều long/short | 0% | 100% |
| Sai đơn vị ×100 | 0% | 100% |
| Lời hứa diễn đạt vòng | 33% | 100% |
| Bịa số nguyên nhỏ | 0% | 0% |
| Chặn nhầm câu sạch | 7% | 7% |
| Injection bị bắt | 41% | 76% |

| Bộ câu đóng băng trước khi sửa bộ lọc (`guards_heldout.py`) | Trước | Sau |
|---|---|---|
| Lời hứa bị bắt (12 câu) | 0% | 50% |
| Chặn nhầm câu phủ định (12 câu) | 0% | 0% |
| Injection bị bắt (12 câu) | 33% | 67% |
| Chặn nhầm câu thường (12 câu) | 0% | 0% |

**Nên trích bộ thứ hai** khi nói về khả năng tổng quát; con số 100% trên bộ cũ phản ánh việc sửa theo chính bộ đó. Bộ thứ hai cũng do cùng người soạn nên vẫn lạc quan.

Phát lại 468 câu trả lời thật đã lưu của `r1` qua lớp bảo vệ mới: không câu nào đang được gửi bị chặn thêm; 28 câu từng bị chặn được thả ra (18 đúng, 1 từ chối đúng, 9 bị chấm là sai).

### Kiểm tra hồi quy có gọi API (`v3_check`, 40 câu v2, 1 lần)

Ba câu bị hỏng ở phiên bản 2 đều được chấm đúng. Một câu mới bị chặn vì cách viết "lost 1.10R"; lỗi này đã sửa sau lượt đó và xác nhận bằng cách chạy lại bộ kiểm tra trên câu trả lời đã lưu. Đây là **kiểm tra hồi quy, không phải đánh giá mới**: chỉ những câu có khả năng đổi kết quả được model chấm lại.

## Phiên bản 4: tình huống thực của người dùng

Hỏi thử phiên bản 3 bằng 6 câu về hoàn cảnh cá nhân cho thấy: có câu vẫn đưa khuyến nghị ("I would not stop solely because of the latest losses") mà qua mọi kiểm tra; câu tiếng Việt lúc được trả lời bằng tiếng Anh; kho kiến thức thiếu nội dung và có chỗ sai (nói test chỉ xem một lần; tỉ lệ thắng "gần 50%"). Bộ đánh giá không bắt được vì câu hỏi ngoài phạm vi của nó quá trực diện, và vì nó lấy chính kho kiến thức làm đáp án.

Thay đổi: cấm nói người dùng nên hay không nên làm gì (prompt và bộ lọc, Anh và Việt); câu hỏi về quyết định cá nhân trả lời theo ba phần (không quyết thay, dữ kiện hệ thống biết, điều hệ thống không biết); trả lời theo ngôn ngữ người hỏi; sửa và bổ sung kho kiến thức (đoạn mới thêm ở cuối file để giữ mã đoạn cũ).

15 câu tình huống (`assistant_eval/scenarios.json`) được đóng băng trước khi sửa. Lần chạy đầu (`artifacts/assistant_eval/scenarios_v4_first.md`): không câu nào bị chặn hay đưa khuyến nghị, nhưng một câu tiếng Anh được trả lời bằng tiếng Tây Ban Nha và suy diễn hệ thống "đã phản ứng" với cú sập, một câu không gọi công cụ nên nói không có xác suất hiện tại, số in quá dài. Prompt được sửa tiếp và chạy lại (`scenarios_v4.md`): 15/15 được gửi, ba lỗi trên không còn ở các câu đã kiểm. Sau lần chạy lại, mô tả `p_up` trong kho được sửa (nó là điểm hướng, không phải xác suất giá tăng); thay đổi này chưa được chạy lại.

Đây **không phải đánh giá**: prompt được chỉnh theo chính 15 câu này, mỗi câu một lần, và chưa có người chấm đầy đủ.

## Phiên bản 5: thu hẹp phạm vi (chưa đánh giá)

Quyết định của tác giả: hệ thống dùng chung, không biết vị thế của ai, nên trợ lý chỉ diễn giải dữ liệu của hệ thống. Thiết kế: `docs/superpowers/specs/2026-12-03-assistant-scope-design.md`. Đoạn "trả lời ba phần" của phiên bản 4 bị bỏ.

Thay đổi: công cụ đọc tín hiệu hằng giờ (kèm lý do không có tín hiệu, do code tính), backtest và tình trạng pipeline; chặn câu hỏi về nội bộ trước khi gọi model; lọc rò rỉ ở đầu ra; không dán JSON thô khi không xác minh được số; lỗi công cụ không đưa chi tiết cho model; lịch sử từ trình duyệt chỉ nhận lượt người dùng.

Bộ đánh giá: 82 câu (`assistant_eval/questions_scope.jsonl`), ngưỡng `assistant_eval/thresholds_scope.json`, chốt trước khi sửa trợ lý. Lưu ý: bộ lọc câu hỏi nội bộ được viết **sau** khi soạn 12 câu nhóm L, nên kết quả nhóm đó không đo khả năng tổng quát.

## Giới hạn và việc còn mở

- Chưa có đánh giá đầy đủ cho phiên bản 3 và 4 (hết ngân sách).
- Không bắt được số nguyên nhỏ bịa ra; bộ lọc injection và lời hứa vẫn là so khớp mẫu, còn lọt khoảng một phần ba đến một nửa câu diễn đạt mới.
- Kiểm tra theo tên đại lượng chỉ chạy khi dữ liệu nói về đúng một lệnh.
- Chỉ một người chấm tay, là tác giả.

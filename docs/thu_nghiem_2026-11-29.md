# Tổng hợp các thử nghiệm cải tiến touch_direction_h1_v2 (2026-11-29)

Bối cảnh: sau 42 lệnh gần nhất thua (−6.0R, khoảng 10–11/2026, BTC giảm ~30% trong 1 tháng), thử các hướng cải tiến trên cấu hình khóa `artifacts/1h_strategy_v2/config_locked.json` (touch_top 0.2, dir_top 0.1, limit_pullback, 5 lệnh, cách 1h, TP = SL = b, b = clip(σ_EWM168·√8, 1%, 5%), giữ tối đa 9h).
Mốc tái lập của cấu hình gốc: dev (2022–2024) 571 lệnh / 119.69R, sụt giảm 23.0, R/sụt giảm 5.2; test (2025 → 2026-10-08) 376 lệnh / 80.45R, sụt giảm 9.5, R/sụt giảm 8.5; 42 lệnh mới −6.0R.

**Kết luận chung: không thử nghiệm nào tốt hơn cấu hình gốc. Giữ nguyên cấu hình khóa; kiểm chứng tiếp bằng paper trading từ 11/2026.**
Quy tắc đã dùng: chọn tham số trên dev, khóa, rồi mới xem test; 5 seed, báo cáo seed tệ nhất. Tiêu chí về sau (người dùng đặt): tổng R, sụt giảm, R/sụt giảm (không cần nhiều lệnh), tối thiểu 70 lệnh/năm.

## 1. Cổng vào chồng lệnh, chọn theo walk-forward
- Chỉ lọc lệnh vào chồng (đã có ≥1 lệnh cùng chiều đang mở). 22 luật cố định + nhánh logistic; đầu mỗi quý từ 2023Q1 chọn luật tốt nhất trên dữ liệu trước quý.
- Luật WF tự quay về "base" (không lọc) từ 2024Q2 → không có luật cố định nào bền hơn "luôn vào chồng".
- Logit WF: R/lệnh tăng (0.231 → 0.250) nhưng nhờ bỏ ~20% lệnh; tổng R giảm (177.6 → 141.8), R/sụt giảm theo seed tệ nhất 9.26 → 6.45; test 80.5R → 73.8R.
- Kết luận: không cải thiện, không khóa cổng nào.

## 2. Lưới TP/SL theo b — THIẾT KẾ SAI, KHÔNG DÙNG KẾT QUẢ
- Model touch và hướng được train với nhãn đối xứng ±b nên TP:SL phải luôn 1:1; lưới TP/SL khác 1:1 trên tín hiệu cũ không phải phép kiểm hợp lệ.
- Các số (ô 1.5b/0.75b: test R/lệnh 0.194 → 0.263 nhưng sụt giảm 9.5 → 21.5R, 42 lệnh mới −6.0R → −10.5R) chỉ ghi để khỏi chạy lại. Cách đúng là đổi b ở mức nhãn và train lại (mục 3, 4).

## 3. V3: σ nhanh, vol_span 48 giờ (train lại toàn bộ walk-forward, 5 seed)
- Dev: R/lệnh TB seed 0.196 → 0.102; tổng R TB 112.7 → 55.5; sụt giảm 17.7 → 21.7. 3/5 seed không đủ lệnh/năm.
- Nguyên nhân: b hay chạm sàn 1% hơn (2023: 29.5% → 44.9%); AUC gần như không đổi.
- Không cải thiện; không chạy test.

## 4. V1: b_mult 1.25, sàn b 1.25%
- Dev: R/lệnh TB 0.196 → 0.153; tổng R TB 112.7 → 85.0; sụt giảm 17.7 → 22.2.
- Cơ chế: lệnh kết thúc bằng hết giờ 9h tăng 29.6% → 46.4%; tỉ lệ TP/(TP+SL) không đổi (70% vs 71%) → mất R vì b lớn nên giá ít kịp chạm trong 9h, không phải vì hướng kém.
- Không cải thiện; không chạy test. (V2, b_mult 1.5, dự kiến còn nhiều lệnh hết giờ hơn, không chạy.)

## 5. Chốt lời từng phần (50% ở 1b, 50% ở 2b; SL nửa sau → hòa vốn / +0.1b / +0.25b hoặc giữ −1b)
- Dev: các ô chia hơn gốc ~+0.02 R/lệnh nhưng chỉ ô gốc đủ ≥150 lệnh/năm ở mọi seed.
- Test: cả 4 ô chia kém gốc (tổng R 80.5 → 67.5–74.2; R/sụt giảm 8.5 → 5.9–6.3); 42 lệnh mới −10 đến −11R so với −6R.
- Phù hợp lý thuyết: sau +1b, xác suất chạm +2b trước khi về giá vào ≈ 50% nên nửa chạy dài gần như không thêm R kỳ vọng. Không cải thiện.

## 6. Bộ phát hiện sớm (tạm dừng vào lệnh mới khi chỉ báo xấu)
- Chỉ báo cập nhật mỗi ngày 00:00 UTC, chỉ dùng thông tin đã biết: I1 = AUC hướng trượt (14/30/60 ngày, dừng khi < 0.50/0.53/0.55); I2 = R trung bình N=20/30/40 lệnh gần nhất của sổ lệnh bóng (dừng khi ≤ −0.1/0/+0.1). 18 ô + gốc, mỗi năm dev ≥70 lệnh.
- Ô tốt nhất trên dev chính là ô gốc (không chặn). Hầu hết ô chặn nhầm lệnh còn dương (R/lệnh bị chặn 0.1–0.3), tổng R test giảm từ 80.5R xuống 16–67R.
- Cảnh báo đến trễ: AUC30d chỉ <0.5 từ ~24/10, R30 chỉ âm từ 7/11; 42 lệnh mới −6.0R không bị chặn lệnh nào.
- Ô I2 R40≤−0.1 nhỉnh hơn gốc trên test (81.6R vs 80.5R, R/sụt giảm 8.59 vs 8.47) nhưng tệ hơn trên dev (R/sụt giảm TB seed 5.66 vs 6.66) → chọn nó sau khi xem test là cherry-pick, không dùng.
- Không cải thiện.

## 7. Bán rã trọng số thời gian của mô hình touch (540 → 270, 180 ngày), chỉ chạy dev
| | R/DD TB seed | R/DD seed tệ | tổng R TB | sụt giảm TB | R/lệnh |
|---|---|---|---|---|---|
| Gốc 540 | 6.66 | 5.38 | 112.7 | 17.7 | 0.196 |
| H270 | 4.72 | 4.09 | 103.6 | 22.0 | 0.183 |
| H180 | 5.36 | 4.42 | 108.3 | 20.4 | 0.189 |
- Cả hai kém gốc trên dev (R/DD giảm 29% và 20%); theo năm gần như ngang gốc, mất chủ yếu ở sụt giảm. Không chạy test (luật đề xuất: test phải tốt hơn VÀ dev R/DD không giảm quá 10–15%; cả hai vi phạm ngưỡng dev). Test ~376 lệnh nên sai số chuẩn R/lệnh ~0.05, chọn theo test dễ cherry-pick.
- Chưa thử chiều ngược lại (bán rã dài hơn, ví dụ 1080).

## Quan sát phụ
- AUC hướng theo quý của cấu hình gốc: quý 3 thấp nhất hoặc gần thấp nhất trong 4/5 năm (TB Q1 0.601, Q2 0.580, Q3 0.552, Q4 0.572), nhưng R/lệnh theo quý không nhất quán; giả thuyết mùa vụ chưa kiểm định. AUC hướng 2026Q4 0.484 trên ~381 mẫu.
- 42 lệnh gần nhất là điểm yếu hướng có thật nhưng có thể tạm thời; không có bằng chứng b hiện tại sai.
- Hướng còn lại (cần thiết kế mới): cổng theo chế độ thị trường (biến động cao) thay vì theo kết quả gần đây.

## Đã xóa sau khi tổng hợp
Script `model_training/exp_stack_gate.py`, `exp_tpsl_grid.py`, `exp_b_variant.py`, `exp_partial_tp.py`, `exp_early_warning.py`; thư mục kết quả `artifacts/1h_strategy_v2/{exp_stack_gate, exp_tpsl_grid, exp_partial_tp, exp_early_warning}` và cache train lại `artifacts/1h_strategy_v2_{vol48, b125, h270, h180}`. Cấu hình khóa, cache fold của V0 và `exp_exec_variants.py` giữ nguyên.

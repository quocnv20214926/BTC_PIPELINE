# So sánh cách gán nhãn: nến H1 (production) và CUSUM

Câu hỏi: với **cùng model và cùng quy trình** của chiến lược `touch_direction_h1_v2`, thay cách lấy mẫu / gán nhãn từ
nến H1 sang CUSUM (bộ lọc CUSUM → CUSUM bar → dự đoán K bar tiếp theo) có tốt hơn không?

Thư mục này không sửa file nào của `model_training/` hay `pipeline/`. Mọi bước train, ngưỡng, chọn tham số và mô phỏng
lệnh đều gọi đúng các hàm production trong `model_training/strategy_h1.py`. Phần thay đổi chỉ là dữ liệu đầu vào và
4 điểm nối nhỏ (`experiment.arm_patches`), được kiểm thử trong `test_cusum.py`.

## Ba nhánh

| Nhánh | Mẫu | Feature | Nhãn (3 lớp: không chạm / chạm +b trước / chạm −b trước) | Giữ lệnh tối đa |
|---|---|---|---|---|
| **A_time_h1** (mốc, = production) | mọi giờ (24 / ngày) | trên nến H1 | ±b trong 8 nến H1 | 9h |
| **B_cusum_event_h1** | chỉ giờ có sự kiện CUSUM (~64% số giờ, ~16.6 / ngày) | trên nến H1 (như A) | như A (8h) | 9h |
| **C_cusum_bar** | mỗi CUSUM bar (~24 / ngày) | cùng code, tính trên CUSUM bar | ±b trong K = 8 CUSUM bar tới | tới hết bar thứ K+1 |

- **A → B** chỉ đổi việc *lấy mẫu nào* (bộ lọc CUSUM của López de Prado).
- **B → C** đổi *đơn vị bar*: feature, nhãn và thời gian giữ lệnh tính theo CUSUM bar.
- **C so với A** là câu hỏi chính. B cho biết khác biệt (nếu có) đến từ bộ lọc hay từ đồng hồ bar.

b ở cả ba nhánh cùng công thức production: b = clip(σ · √H, 1%, 5%). σ là EWM 168 bar của lợi suất bar, H = 8.
A và B tính σ trên nến 1h, C tính trên CUSUM bar.

## CUSUM (`cusum.py`)

- **Bộ lọc:** CUSUM đối xứng theo AFML snippet 2.4 (`getTEvents`), áp lên log close của nến 5m.
  - s⁺ = max(0, s⁺ + r), s⁻ = min(0, s⁻ + r).
  - Khi vượt ngưỡng thì ghi một sự kiện và đặt lại phía vừa vượt.
- **Ngưỡng động, chỉ dùng quá khứ:** h_i = h_mult · √12 · σ5_(i−1), trong đó σ5 là EWM 1 tuần của lợi suất 5m.
  - Không tính return qua chỗ hở dữ liệu.
  - Sau chỗ hở thì đặt lại phần tích luỹ.
- **CUSUM bar:** gộp các nến 5m giữa hai sự kiện liên tiếp thành một bar (OHLCV, taker, trades).
  - Bar đóng đúng lúc nến 5m có sự kiện đóng.
  - Quy ước `timestamp = lúc đóng − 60 phút`, để mọi phép tính "timestamp + 60′ = lúc quyết định" của code production
    (funding, bảng vị thế, mô phỏng lệnh) đúng mà không phải sửa code.
- **Không tham số nào của CUSUM được chọn bằng kết quả giao dịch:**
  - h_mult hiệu chỉnh tự động để có **24 bar/ngày** (đúng mật độ H1) trên dữ liệu **trước 2021-07-01**. Mốc này nằm
    trước validation của fold dev đầu tiên (2022Q1), và việc hiệu chỉnh chỉ dùng giá, không dùng nhãn. Kết quả hiện tại:
    h_mult 0.891, bar trung bình đúng 60 phút.
  - K = round(8h / thời lượng TB của một bar) = **8**. Như vậy K bar dài trung bình 8h, như nhãn H1.
- **Mật độ theo năm** (bar / ngày): 2021: 23.8 · 2022: 22.0 · 2023: 20.7 · 2024: 24.7 · 2025: 24.6 · 2026: 24.2.
  `cs.bar_report` in đầy đủ.

## Những gì giữ giống hệt giữa các nhánh

- Dữ liệu và giai đoạn: dev là walk-forward theo quý 2022Q1–2024Q4, test là 2025Q1 → hết dữ liệu.
- Chia fold: train bằng nhãn kết thúc trước Q − 2 quý; 2 quý validation, nửa đầu để dừng sớm, nửa sau để hiệu chỉnh.
- Model và siêu tham số: touch XGBoost (trọng số thời gian, temperature scaling); Direction 3 lớp, gộp 0.5 XGBoost +
  0.5 LSTM. Config đọc thẳng từ `artifacts/1h_strategy_v2/config_locked.json`.
- 5 seed giống nhau.
- Cửa sổ ngưỡng trượt tính theo **ngày**: touch 14 ngày, Direction 90 ngày. Cỡ tối thiểu của cửa sổ đổi theo mật độ mẫu
  của từng nhánh, đều là 50% số mẫu kỳ vọng.
- Lưới tham số giao dịch, điểm chọn (0.5 TB năm + 0.5 năm kém, điểm vùng) và số lệnh/năm tối thiểu.
- Như production: chọn tham số trên dự báo dev của Direction XGBoost, sau đó đánh giá bằng Direction gộp.
- Phí, luật vào lệnh (limit lùi 0.05b, chờ 10′), TP = SL = 1b, tối đa 5 lệnh, cách nhau ≥ 1 **giờ**, rủi ro 1%/lệnh.
- Bộ mô phỏng của C là bản sao `_simulate` của production, chỉ khác thời gian giữ của từng lệnh. Test chứng minh nó
  cho kết quả **trùng từng lệnh** với production khi thời gian giữ cố định.

## Tiêu chí đánh giá (đặt trước khi chạy)

Mọi so sánh dùng **test** với config **khoá trên dev**. Không xem test khi chọn bất kỳ tham số nào.

1. **Chính** (quy tắc đang dùng cho mọi giả thuyết của dự án): ở mức chọn ≥ 150 lệnh/năm, nhánh X **tốt hơn A** nếu
   **TB R/lệnh của 5 seed tăng VÀ seed tệ nhất tăng**. Nếu cả hai cùng giảm thì X **kém hơn**. Các trường hợp còn lại
   là không kết luận được. Dải seed hẹp hơn là điểm cộng nhưng không bắt buộc.
2. **Phụ, để đánh giá độ chắc chắn:**
   - Cùng phép so ở mức ≥ 300 lệnh/năm.
   - Bootstrap **ghép cặp theo ngày lịch**: khối 20 ngày, hai nhánh lấy cùng các ngày, nên giữ được chế độ thị trường
     chung. Báo CI 95% và P(chênh > 0) của R/lệnh ensemble và TB seed.
   - Từng năm và từng quý, DD, số quý âm, tỉ lệ LONG.
3. **Chỉ để chẩn đoán, không dùng để kết luận:**
   - AUC: mỗi nhánh đo trên tập mẫu của chính nó nên không so trực tiếp được.
   - Đường R/lệnh theo số lệnh/năm trên test (`grid_test_reference.csv`).
   - Áp đúng ô tham số đã khoá của A cho B và C (`eval_with_cell`).
   - Tương quan lãi/lỗ theo ngày giữa các nhánh.
4. **Kiểm tra bộ khung:** nhánh A chạy lại toàn bộ quy trình production từ đầu. Ô khoá và kết quả test phải trùng
   `artifacts/1h_strategy_v2` (`ex.check_reproduction`). Nếu không trùng, đừng đọc tiếp kết quả so sánh.

## Cách chạy (trên máy Windows, từ thư mục gốc BTC_PIPELINE)

```bash
python -m unittest cusum_compare.test_cusum -v       # khoảng 5 giây, không train
jupyter lab cusum_compare/run_compare.ipynb
```

- **`MODE = "fast"`:** Direction chỉ dùng XGBoost. Nên chạy trước để kiểm tra (nhanh hơn nhiều, không cần GPU).
- **`MODE = "full"`:** Direction gộp XGBoost + LSTM như production. Đây là kết quả dùng để kết luận.
- **Cache:** nhánh A chép cache fold của production nên gần như không phải train lại. B và C train mới; mọi fold được
  cache ở `artifacts/cusum_compare/<nhánh>/folds`, chạy lại sẽ tiếp tục từ chỗ dừng.
- **Kết quả** nằm ở `artifacts/cusum_compare/<nhánh>/<mode>/`:

| File | Nội dung |
|---|---|
| `config_locked_<mức>.json` | config đã khoá |
| `grid_dev_<mức>.csv`, `nested_<mức>.csv` | lưới dev và kiểm tra chọn lồng nhau theo năm |
| `seeds_dev_<mức>.csv`, `seeds_test_<mức>.csv` | bảng seed |
| `test_<mức>/` | lệnh, vốn, theo năm, theo quý |
| `trades_test_<mức>.pkl` | lệnh từng seed, dùng cho bootstrap |
| `P_dev.pkl`, `P_test.pkl` | dự báo |
| `auc_*.csv` | AUC theo quý |
| `grid_test_reference.csv` | toàn bộ lưới trên test, chỉ để tham khảo |
| `run.json` | tóm tắt lần chạy |

`ex.compare()` chỉ đọc các file này, nên chạy lại phần so sánh không cần train lại.

## Giới hạn đã biết và câu trả lời sẵn cho phản biện

- **"C khác A nhiều thứ cùng lúc."** Đúng, và đó là lý do có B. A → B chỉ đổi cách lấy mẫu. B → C chỉ đổi đồng hồ bar.
  Model, quy trình và luật lệnh giữ nguyên ở mọi nhánh.
- **"Ngưỡng CUSUM / K được chọn để C thắng."** Không: h_mult hiệu chỉnh theo mật độ bar trên dữ liệu trước mọi tập
  đánh giá, và K suy ra từ thời lượng bar. Không có tham số CUSUM nào trong lưới chọn.
- **"C có nhiều hoặc ít dữ liệu hơn."** C có số mẫu gần bằng A (52.4k so với 54.2k), do cố ý hiệu chỉnh 24 bar/ngày.
  B ít hơn (~64%), đó là bản chất của việc lọc mẫu.
- **"Thời gian nhãn của C khác 8h."** Trung bình khoảng 8h (7.8–9.3h tuỳ năm), trung vị 6.4–7.8h, p5 khoảng 2.5h,
  p95 khoảng 15–21h. Đây là ý nghĩa của "dự đoán K bar": đồng hồ chạy theo biến động chứ không theo giờ. Bảng
  `data_report` in đầy đủ.
- **"LSTM của C bị che chuỗi."** Chuỗi 24 bar của C được phép trải tối đa 92h (A: 23h). Đã kiểm tra trên dữ liệu thật:
  100% vị trí trong chuỗi hợp lệ.
- **Không dùng trọng số độ độc nhất của nhãn** (AFML chương 4) và **không dùng meta-labeling**, ở mọi nhánh, để giữ
  "cùng model". Đây có thể là bước tiếp theo nếu C hứa hẹn.
- **Test 2025–2026 đã được xem nhiều lần** với cấu hình của A. Mọi nhánh đều chọn tham số chỉ trên dev nên vẫn công
  bằng giữa các nhánh, nhưng kiểm chứng cuối cùng vẫn là paper trading.
- **Có 2 nhánh × 2 mức lệnh**, nên có nhiều phép so sánh. Hãy đọc CI bootstrap, đừng chỉ nhìn một con số.
- **C chưa có trong pipeline live.** Muốn chạy live phải thêm phần dựng CUSUM bar (máy trạng thái đơn giản trên nến 5m)
  vào `strategy_live`.

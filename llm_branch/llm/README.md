# Thử nghiệm LLM: dự đoán chế độ thị trường BTC 7 ngày

Mỗi ngày D lúc 00:00 UTC, LLM đọc thông tin của 7 ngày trước D và dự đoán chế độ thị trường của 7 ngày tới: up, down hoặc unclear.

**Nhãn thật**
- z = log(C[D+7]/C[D]) / sigma7.
- sigma7 = độ lệch chuẩn lợi suất ngày của 30 ngày tính đến D, nhân √7.
- up nếu z > 0.5, down nếu z < −0.5, còn lại là unclear.

**Model** (xem `config.py`)

| Model | Vai trò | Bỏ (rò rỉ) | dev | test |
|---|---|---|---|---|
| claude-haiku-4-5-20251001 | chính | trước 2025-09-01 | 2025-09-01 → 2025-12-31 | từ 2026-01-01 |
| claude-haiku-5-5 | đối chiếu | trước 2026-08-01 | — | từ 2026-08-01 |

Lý do chia như vậy: `check_llm.py` cho thấy Haiku 5.5 nhớ giá BTC năm 2025 với sai số dưới 0.5%, còn Haiku 4.5 thì không nhớ.

## Các nhánh

| Mã | Đầu vào |
|---|---|
| B0 | Không dùng LLM: luôn đoán nhãn phổ biến nhất / theo chiều 7 ngày qua / theo tổng hướng tín hiệu XGBoost H1 7 ngày qua |
| E0 | Chỉ thống kê giá, dạng %, không có mức giá |
| E1 | Bản tin chính thức Fed + FRED (`historical_data/news_digest/h4/official`) — **nhánh chính** |
| E2 | E1 + 40 tin CoinDesk (đã bỏ bài sửa muộn; tối đa 8 tin mỗi nhóm) |
| E3 | E1 + 40 tin Telegram @coin369channel. **Nguồn Telegram đã gỡ khỏi dự án ngày 2026-11-29**; chỉ còn kết quả đã chạy (`historical_data/llm/runs/<model>/E3.jsonl`), không chạy lại được |
| E4 | E1 + thống kê giá |
| E5 | E1, xáo thứ tự tin, gọi 3 lần |
| E6 | E1, mọi ngày tháng đổi thành ngày tương đối (D-k, T-m) |
| E7 | E1 chạy trên giai đoạn leak (`--split leak`) |

## Thứ tự chạy (từ gốc BTC_PIPELINE, đã bật .venv)

```
pip install anthropic pyarrow
python -m unittest discover -s llm_branch/llm -p "test_*.py"

# 1. Xem prompt mẫu và ước lượng token, không gọi API
python llm_branch/llm/run_llm.py --arm all --split dev --dry-run

# 2. Giai đoạn dev: chỉnh prompt ở bước này (đổi prompts.PROMPT_VERSION khi sửa prompt)
python llm_branch/llm/run_llm.py --arm all --split dev
python llm_branch/llm/run_llm.py --arm E1 --split leak          # E7
python llm_branch/llm/evaluate.py
python llm_branch/llm/gate.py --arm E1 --split dev

# 3. Chốt prompt, rồi chạy test MỘT lần
python llm_branch/llm/run_llm.py --arm all --split test
python llm_branch/llm/evaluate.py
python llm_branch/llm/gate.py --arm E1 --split test
python llm_branch/llm/gate.py --arm E1 --split test --unclear cap

# 4. Đối chiếu Haiku 5.5 trên đoạn chung từ 2026-08
python llm_branch/llm/run_llm.py --arm E1 --split test --model claude-haiku-5-5
python llm_branch/llm/run_llm.py --arm E1 --split leak --model claude-haiku-5-5   # rò rỉ rõ của model mới
python llm_branch/llm/evaluate.py --model claude-haiku-5-5
python llm_branch/llm/evaluate.py                                               # in thêm so sánh E1 4.5 với 5.5
```

`run_llm.py` có thể chạy lại bất cứ lúc nào: ngày nào đã có kết quả (cùng ngày, cùng lần gọi, cùng prompt) thì bỏ qua. Bị lỗi mạng giữa chừng thì chạy lại đúng lệnh cũ.

Tuỳ chọn hay dùng:
- `--limit 5`: chỉ chạy 5 ngày đầu, để thử.
- `--workers 4`: số lời gọi song song.

## Kết quả

Tất cả nằm trong `historical_data/llm/`:
- `runs/<model>/<nhánh>.jsonl`: câu trả lời gốc của từng lời gọi, kèm prompt_sha và số token.
- `eval/<model>/report.txt`:
  - chỉ số theo giai đoạn: accuracy, macro-F1, Brier, tỉ lệ đúng hướng, CI 95% bootstrap theo tuần;
  - so sánh cặp trên cùng ngày;
  - E7 (leak so với test);
  - so sánh Haiku 4.5 với 5.5.
- `eval/<model>/gate_<nhánh>_<giai đoạn>_<unclear>.txt`: backtest XGBoost với luật "LLM ngược chiều thì tối đa 1 lệnh". So với ba mốc: không lọc, oracle (lọc bằng nhãn thật) và 1000 lần placebo (xáo nhận định LLM theo tuần).

## Lưu ý

- **Không xem kết quả test trước khi chốt prompt.** Chỉ chỉnh prompt ở giai đoạn dev.
- **Tín hiệu XGBoost chỉ có đến 2026-10-08.** Đây là giới hạn của `walkforward_signals.csv`. Vì vậy gate ở giai đoạn test chỉ gồm 2026-01 → 2026-10.
- **Số liệu FRED trong bản tin đang là bản cũ.** NFP 01/2025 sai, và 4 chuỗi chưa có mức thay đổi. Sau khi chạy lại `collect_fred.py` và `run_filter.py`, prompt sẽ khác nên `prompt_sha` cũng đổi. Khi đó các ngày đó sẽ được gọi lại; kết quả cũ vẫn nằm trong file nhưng có `prompt_sha` khác.

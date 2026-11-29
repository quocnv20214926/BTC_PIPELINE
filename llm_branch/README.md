# Nhánh LLM: nhận định xu hướng 7 ngày (đang thử nghiệm nguồn tin)

**Mục tiêu của nhánh:**
- Mỗi ngày lúc 00:00 UTC, LLM đọc tin uy tín của 7 ngày trước và nhận định xu hướng BTC 7 ngày tới: tăng, giảm hoặc không rõ.
- Nếu tín hiệu H1 (touch + Direction) cùng chiều với nhận định thì giao dịch bình thường, tối đa 5 lệnh.
- Nếu ngược chiều thì giới hạn còn tối đa 1 lệnh.

**Thứ tự triển khai:**
1. Lấy tin từ nguồn uy tín: nguồn chính thức (Fed, số liệu kinh tế Mỹ) và một hãng tin chuyên nghiệp (Benzinga).
2. Chạy nhánh LLM trên các nguồn này.
3. ~~Thay nguồn tin bằng kênh Telegram @coin369channel để so sánh.~~ Đã chạy (nhánh E3), sau đó **gỡ nguồn Telegram khỏi dự án ngày 2026-11-29** vì khó kiểm chứng độ tin cậy; chỉ giữ kết quả phân tích làm bằng chứng (`historical_data/llm/runs/*/E3.jsonl`, `historical_data/events/`, `artifacts/news/clean_report.txt`).

## Bước hiện tại: thử nguồn tin (`sources/`)

| Script | Nguồn | Nội dung | Cần key |
|---|---|---|---|
| `collect_fed.py` | federalreserve.gov | Thông cáo FOMC, biên bản FOMC, phát biểu, điều trần (toàn văn) | không |
| `collect_fred.py` | FRED / ALFRED (Fed St. Louis) | 12 số liệu Mỹ (CPI, PCE, NFP...), **bản công bố lần đầu + ngày công bố** | `FRED_API_KEY` |
| `collect_alpaca.py` | Benzinga qua Alpaca | Tin crypto (gắn mã BTCUSD, ETHUSD) và tin thị trường chung | `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY` |
| `collect_coindesk.py` | CoinDesk (trang lưu trữ công khai) | Tin crypto: tiêu đề, mô tả ngắn, giờ đăng chính xác. Không lưu toàn văn | không |
| `check_sources.py` | — | Tóm tắt số tin theo quý, tin/ngày, tỉ lệ có toàn văn, tin mẫu | — |

**Lấy key (miễn phí):**
- **FRED:** https://fred.stlouisfed.org/docs/api/api_key.html
- **Alpaca:** đăng ký tài khoản ở https://alpaca.markets. Tài khoản paper trading là đủ; key nằm trên dashboard.
- Thêm các dòng sau vào `.env`:

```
FRED_API_KEY=...
ALPACA_API_KEY_ID=...
ALPACA_API_SECRET_KEY=...
```

**Chạy từ gốc BTC_PIPELINE.** Chạy lại sẽ tiếp tục từ chỗ đã dừng.

```
python llm_branch/sources/collect_fed.py --start 2024-01-01
python llm_branch/sources/collect_fred.py --start 2023-06-01
python llm_branch/sources/collect_coindesk.py --start 2024-01-01     # 1-2 giờ
python llm_branch/sources/collect_alpaca.py --start 2024-01-01       # nếu tạo được tài khoản Alpaca
python llm_branch/sources/check_sources.py
```

Dữ liệu được ghi vào `historical_data/news_sources/<nguồn>/` (đã có trong `.gitignore`). Báo cáo của `check_sources.py` nằm ở `historical_data/news_sources/check_report.txt`.

## Chống nhìn tương lai: `avail_utc`
Mỗi bản ghi có `avail_utc`, là thời điểm sớm nhất tin chắc chắn đã công khai. LLM chỉ được đọc tin có `avail_utc` trước lúc ra nhận định. Khi không biết giờ chính xác, lấy giờ muộn.

| Loại | avail_utc |
|---|---|
| FOMC statement | 14:00 giờ New York ngày họp |
| Biên bản FOMC | 14:00 giờ New York, ngày họp + 21 ngày (URL mang ngày họp, nhưng biên bản công bố 3 tuần sau) |
| Phát biểu, điều trần, thông cáo khác của Fed | 23:59 giờ New York cùng ngày (không biết giờ chính xác) |
| Số liệu FRED | Ngày công bố lần đầu (từ ALFRED) + giờ công bố thường lệ: 08:30, riêng UMich và JOLTS 10:00 giờ New York |
| Benzinga | `created_at`. Tin sửa sau hơn 10 phút được đánh dấu `edited_late` |

## Giới hạn đã biết
- **FRED không có số dự báo (consensus)**, nên chưa tính được mức bất ngờ so với dự báo. Tạm thời dùng thay đổi so với kỳ trước.
- **Script Fed đọc trang HTML.** Nếu Fed đổi cấu trúc trang, script in rõ trang nào lỗi để sửa.
- **Alpha Vantage đã bị bỏ**: tin lịch sử (NEWS_SENTIMENT) là endpoint trả phí.
- **Alpaca** chưa dùng được vì không xác thực được email; CoinDesk là nguồn tin chuyên nghiệp thay thế. Mức độ phủ tin của Benzinga chưa được kiểm tra thực tế. `check_sources.py` dùng để quyết định giữ nguồn này hay thay bằng nguồn khác (ví dụ GDELT).

## Bộ lọc tin (`filter/`)
Chọn tin quan trọng của 7 ngày trước mỗi ngày D, rồi gom thành bản tin `historical_data/news_digest/official/<D>.md` cho LLM:
- **Bước A:** làm sạch và phân nhóm theo quy tắc.
- **Bước B:** gán trọng số cho từng nhóm theo tác động thật lên giá BTC, đo trên năm 2024.

Chạy: `python llm_branch/filter/run_filter.py`. Chi tiết: `filter/README.md`.

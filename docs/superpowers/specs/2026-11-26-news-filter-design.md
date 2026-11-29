# Thiết kế: bộ lọc tin cho nhánh LLM (2026-11-26)

## 1. Mục đích
Nhánh LLM chạy mỗi ngày lúc 00:00 UTC. LLM đọc tin uy tín của 7 ngày trước và nhận định xu hướng BTC 7 ngày tới: tăng, giảm hoặc không rõ. Nhận định này giới hạn chiến lược H1: tín hiệu H1 ngược chiều với nhận định thì chỉ được tối đa 1 lệnh, thay vì 5.

Bộ lọc tin là bước nằm giữa dữ liệu thô và LLM. Mỗi ngày D, nó chọn từ ba nguồn (Fed, FRED, CoinDesk) những tin đáng đọc trong cửa sổ [D − 7 ngày, D), rồi gom thành **một bản tin (digest)** gửi cho LLM.

**Lý do cần bộ lọc** (không phải để tiết kiệm chi phí: mỗi cửa sổ 7 ngày chưa lọc chỉ khoảng 25–40 nghìn token):
- **Bỏ nhiễu:** bài ý kiến, cập nhật chỉ số, tin altcoin, tin trùng.
- **Trả lời hội đồng:** mỗi tin được chọn vì một lý do giải thích được và kiểm chứng được. Yêu cầu của người dùng: lọc theo **mức tác động thật** của tin, tránh chọn tin chỉ tình cờ trùng với biến động giá.

## 2. Mục tiêu, không làm, và những gì không được xảy ra
**Mục tiêu**
- Bản tin mỗi ngày gọn (khoảng 8–15 nghìn token), ưu tiên tin có tác động đã được chứng minh trên dữ liệu.
- Mỗi tin trong bản tin có kèm lý do được chọn: nhóm tin, trọng số, nguồn.
- Có bảng bằng chứng (mục 4) để đưa vào đồ án: nhóm tin nào làm BTC biến động bất thường, có kiểm định thống kê.
- Thiết kế dùng lại được cho kênh Telegram sau này: chỉ cần thêm bộ phân nhóm tiếng Việt.

**Không làm (trong phần này)**
- Không gọi LLM, kể cả LLM nhỏ để chấm điểm.
- Không dự báo hướng và không gán nhãn tăng/giảm. Bộ lọc chỉ đo độ lớn tác động; hướng là việc của LLM.
- Không đánh giá kết quả giao dịch. Phần đó làm sau khi có nhận định của LLM.

**Không được xảy ra (nếu xảy ra thì coi như thất bại, dù code vẫn chạy)**
- **Nhìn tương lai.** Bản tin ngày D chỉ dùng tin có `avail_utc < D`. Trọng số các nhóm tin chỉ được đo trên giai đoạn hiệu chỉnh (mục 4), không bao giờ dùng giá sau giai đoạn này.
- **Giữ nhầm nhóm tin chỉ tường thuật giá vừa xảy ra** (kiểu "Bitcoin drops to $92K") chỉ vì sau tin đó giá vẫn còn biến động.
- **Gọi một nhóm là "có tác động" chỉ vì tin của nó ra vào giờ thị trường Mỹ**, giờ vốn biến động mạnh. Phải so với cùng khung giờ trong tuần.

## 3. Bước A: làm sạch và phân nhóm (theo quy tắc)

**Fed**
- Luôn giữ thông cáo FOMC (`press_monetary` có "FOMC statement") và biên bản FOMC.
- Phát biểu và điều trần: chỉ giữ của Chủ tịch, Phó Chủ tịch và các Thống đốc, với tiêu đề về kinh tế hoặc chính sách tiền tệ (outlook, inflation, monetary policy, labor market, economy). Bỏ các bài về giám sát ngân hàng, ngân hàng cộng đồng, lời chào mừng sự kiện.
- Thông cáo khác (biên bản họp lãi suất chiết khấu...): nhóm riêng. Bước B quyết định giữ hay bỏ.
- Rút gọn văn bản dài:
  - thông cáo FOMC: giữ nguyên;
  - biên bản FOMC: chỉ lấy phần nhận định kinh tế và quyết định chính sách, tối đa khoảng 2.000 từ;
  - phát biểu: khoảng 800 từ đầu.

**FRED**
- Giữ cả 12 chỉ số.
- Mỗi lần công bố viết thành một dòng: tên, kỳ, giá trị, thay đổi so với kỳ trước, và thay đổi của kỳ trước nữa. Ví dụ: "CPI tháng 10/2026: +0.35% m/m (tháng trước +0.65%)".
- Mọi con số là **bản công bố lần đầu** (ALFRED, `output_type=4`). Thay đổi của kỳ trước nữa lấy từ dòng công bố trước đó trong cùng tệp, cũng là số công bố lần đầu. Như vậy LLM chỉ thấy những gì thị trường biết vào ngày D, không bị số điều chỉnh về sau làm rò rỉ tương lai.

**CoinDesk**
- Bỏ các mục `opinion`, `coindesk-indices`, `consensus-*`, `learn`, `web3`, `consensus-magazine`.
- Bỏ các tiêu đề "CoinDesk 20 Performance Update" và tin tài trợ.
- Gộp tin trùng: hai tiêu đề trong vòng 24h có độ trùng từ (Jaccard trên từ, sau khi bỏ từ dừng) ≥ 0.6 thì giữ tin đến trước.

**Phân nhóm**
Mỗi tin được gán đúng một nhóm theo quy tắc từ khoá. Quy tắc áp theo thứ tự ưu tiên, nhóm đầu tiên khớp được chọn.

| Nhóm | Nguồn | Ví dụ |
|---|---|---|
| fomc_decision | Fed | Thông cáo FOMC |
| fomc_minutes | Fed | Biên bản FOMC |
| fed_speech_chair | Fed | Phát biểu/điều trần của Chủ tịch |
| fed_speech_other | Fed | Phát biểu của Phó Chủ tịch, Thống đốc về kinh tế |
| fed_other | Fed | Thông cáo khác |
| us_inflation | FRED | CPI, core CPI, PCE, core PCE, PPI |
| us_labor | FRED | NFP, thất nghiệp, đơn trợ cấp, JOLTS |
| us_activity | FRED | Bán lẻ, GDP, UMich |
| cd_etf_flows | CoinDesk | ETF, dòng tiền, BlackRock, IBIT |
| cd_macro_fed | CoinDesk | Fed, lãi suất, lạm phát, Powell, Treasury, DXY |
| cd_regulation | CoinDesk | SEC, CFTC, luật, quy định, Quốc hội, stablecoin bill |
| cd_geopolitics_trade | CoinDesk | thuế quan, chiến tranh, trừng phạt, Trump (chính sách) |
| cd_institutional | CoinDesk | quỹ, doanh nghiệp mua BTC (Strategy/MicroStrategy...), ngân hàng |
| cd_exchange_security | CoinDesk | sàn, hack, phá sản, thanh lý lớn |
| cd_market_report | CoinDesk | tường thuật giá: "drops to", "rises", "hits", Daybook, First Mover |
| cd_derivatives_onchain | CoinDesk | funding, options, open interest, on-chain, miners |
| cd_altcoin_only | CoinDesk | chỉ nói về altcoin, không nhắc BTC hay thị trường chung |
| cd_other | CoinDesk | còn lại |

Danh sách từ khoá đầy đủ nằm trong code. Bảng thống kê nhóm (mục 4) cho phép kiểm tra lại cách phân nhóm.

## 4. Bước B: đo tác động thật để gán trọng số nhóm

**Giai đoạn hiệu chỉnh:** 2024-01-01 → 2024-12-31. Chỉ dùng giai đoạn này. Các giai đoạn sau để dành cho dev và test của nhánh LLM, nên không bị đụng tới.

**Độ chính xác của `avail_utc`** (đã kiểm tra trên dữ liệu ngày 26/11):
- **FRED:** ngày công bố lần đầu lấy từ ALFRED, cộng giờ công bố thực tế (08:30 ET; UMich và JOLTS 10:00 ET). Đây là giờ thật, không phải nửa đêm.
- **CoinDesk:** giờ đăng gốc (`published`), đọc được ở 100% số bài. Cờ `edited_late` chỉ cho biết ngày sửa đổi muộn hơn, không ảnh hưởng `avail_utc`.
- **Fed:** thông cáo có giờ ghi trên văn bản. Biên bản FOMC: ngày họp + 21 ngày, 14:00 ET. Phát biểu: 23:59 ET (không biết giờ thật).
- **Xử lý trong phép đo:** phát biểu Fed không có giờ thật nên không đo với cửa sổ 4h. Nhóm này chỉ được báo cáo `post_24h` tính từ đầu ngày hôm sau, và luôn được giữ vì là nguồn chính thức.

**Thước đo tác động, cho mỗi tin tại thời điểm t = `avail_utc`, dùng nến 5m:**
- **post:** |log(P(t + 4h) / P(t))| / σ_4h(t). Trong đó σ_4h(t) là độ lệch chuẩn lợi suất 4h, ước lượng từ lợi suất 5m của 7 ngày trước t: σ_5m · √48.
- **pre:** cùng công thức trên [t − 4h, t]. Dùng để nhận ra tin tường thuật giá đã xảy ra.
- **post_24h:** như post nhưng với 24h. Chỉ báo cáo, không dùng để chọn.

**Mốc so sánh để tránh "trùng hợp":**
- Với mỗi tin, lấy các thời điểm cùng thứ trong tuần và cùng giờ (theo phút) trong ±4 tuần, bỏ những thời điểm có tin cùng nhóm trong ±4h.
- Tính post/pre của các thời điểm đó. Mốc của tin là trung bình của chúng. Cách này loại bỏ việc tin ra đúng giờ thị trường Mỹ vốn đã biến động mạnh.

**Chỉ số của mỗi nhóm:**
- `impact` = TB(post của tin) / TB(post mốc).
- `pre_ratio` = TB(pre của tin) / TB(pre mốc).
- CI 95% của `impact`: bootstrap theo khối ngày (lấy lại theo ngày, 2.000 lần).

**Luật gán trọng số nhóm (đặt trước):**
- **Nhóm được giữ** khi cận dưới CI của `impact` > 1, tức sau tin, giá biến động lớn hơn mốc cùng giờ một cách có ý nghĩa.
- **Tin tường thuật:** nhóm có `pre_ratio` > `impact`, tức biến động xảy ra trước tin nhiều hơn sau tin, được đánh dấu tường thuật. *(Quyết định của Claude.)* Nhóm tường thuật vẫn phải qua luật giữ nhóm (cận dưới CI > 1) trước. Nếu qua, nhóm bị giới hạn tối đa 5 tin cho **cả bản tin** (không phải mỗi ngày), và trọng số giảm một nửa (0.5 × `impact`).
- **Nhóm có dưới 30 tin** trong giai đoạn hiệu chỉnh: không đủ dữ liệu để đo. Nhóm Fed/FRED loại này vẫn được giữ, vì là nguồn chính thức; nhóm CoinDesk thì bị bỏ.
- **Trọng số** = `impact` của nhóm (nhóm bị bỏ có trọng số 0).
- **Nguồn chính thức luôn được giữ**, vì là nguồn gốc của thông tin. Chỉ số của chúng vẫn được báo cáo để làm bằng chứng. Nhóm "luôn giữ" gồm: fomc_decision, fomc_minutes, fed_speech_chair, fed_speech_other, us_inflation, us_labor, us_activity. *(Quyết định của Claude.)* `fed_other` (các thông cáo khác, ví dụ biên bản họp lãi suất chiết khấu) không nằm trong nhóm luôn giữ: nhóm này phải qua luật giữ nhóm như CoinDesk.
- **Kiểm định nhiều nhóm cùng lúc** (khoảng 18 nhóm): báo cáo thêm p-value đã hiệu chỉnh Holm. Luật giữ nhóm dùng CI chưa hiệu chỉnh, nhưng trong bảng có đánh dấu nhóm nào còn ý nghĩa sau hiệu chỉnh.

## 5. Bản tin hằng ngày

- **Đầu vào:** ngày D. Lấy các tin có D − 7 ngày ≤ `avail_utc` < D.
- **Điểm của mỗi tin:** trọng số nhóm × 0.5^(tuổi tin tính bằng ngày / 3). Tin mới quan trọng hơn, chu kỳ bán rã 3 ngày.
- **Chọn tin:**
  - lấy tất cả tin thuộc các nhóm luôn giữ (Fed, FRED), cộng `fed_other` nếu nhóm này qua luật giữ;
  - lấy tin CoinDesk theo điểm từ cao xuống;
  - mỗi nhóm CoinDesk tối đa 8 tin, tổng CoinDesk tối đa 40 tin;
  - dừng khi bản tin đạt khoảng 12.000 token, ước lượng 1 token ≈ 4 ký tự.
- **Bố cục bản tin (markdown):** sắp theo thời gian trong từng phần.
  1. Quyết định và phát biểu của Fed
  2. Số liệu kinh tế Mỹ
  3. Tin crypto
  
  Mỗi tin có ngày giờ UTC, nguồn và nhóm.
- **Ghi ra:** `historical_data/news_digest/official/<YYYY-MM-DD>.md`, kèm `<YYYY-MM-DD>.json` liệt kê các tin được chọn, điểm và lý do.

## 6. Thành phần code (thư mục `llm_branch/filter/`)
- `items.py`: đọc ba nguồn thành một bảng chung (id, source, kind, avail_utc, title, text, url), áp các quy tắc làm sạch và gộp trùng của bước A.
- `categorize.py`: các quy tắc phân nhóm (bảng ở mục 3) dưới dạng dữ liệu, để thêm bản tiếng Việt cho Telegram sau này.
- `impact.py`: đo tác động và mốc so sánh trên nến 5m (`historical_data/BTCUSDT_5m_all.csv`), bootstrap CI, ghi `historical_data/news_digest/impact_2024.csv` và bảng trọng số `weights.json`.
- `digest.py`: tạo bản tin cho một ngày hoặc một khoảng ngày.
- `run_filter.ipynb`: chạy tuần tự; hiển thị bảng tác động theo nhóm, bản tin mẫu, và số tin/token mỗi ngày.
- Test (`test_filter.py`):
  - bản tin ngày D không chứa tin có `avail_utc ≥ D`;
  - mốc so sánh đúng cùng giờ trong tuần;
  - với dữ liệu giả, tin "có tác động" và tin "tường thuật" bị nhận đúng;
  - gộp tin trùng đúng.

## 7. Phần để người làm tự quyết
- Danh sách từ khoá chi tiết của từng nhóm.
- Cách cắt biên bản FOMC theo tiêu đề mục.
- Định dạng chính xác của bản tin.
- Xử lý biên: nến thiếu, tin rơi vào chỗ hở dữ liệu thì bỏ khỏi phép đo.

## 8. Các lựa chọn đã cân nhắc
- **(A) Chỉ dùng quy tắc:** đơn giản, nhưng không có bằng chứng cho mức "quan trọng".
- **(B) Chỉ đo tác động:** có bằng chứng, nhưng không xử lý được nhiễu cấu trúc (mục ý kiến, tin trùng) và các nguồn chính thức có ít mẫu.
- **(C) LLM nhỏ chấm điểm:** linh hoạt, nhưng thêm một LLM cũng bị vấn đề nhìn tương lai, và khó giải thích.
- **Đã chọn: A + B.** A làm sạch và phân nhóm. B đo tác động thật trên năm 2024 để gán trọng số. Nguồn chính thức luôn được giữ.

## 9. Các quyết định Claude tự chốt (người dùng kiểm tra khi đọc)
- **Nhóm tường thuật giá:** "qua luật rồi mới giới hạn". Nhóm phải có cận dưới CI > 1 mới được giữ, sau đó tối đa 5 tin cho cả bản tin, trọng số giảm một nửa.
- **`fed_other` không được giữ tự động.** Nhóm này phải qua luật giữ nhóm như tin CoinDesk.
- **Phát biểu Fed không có giờ thật** nên không đo cửa sổ 4h, chỉ báo cáo cửa sổ 24h tính từ ngày hôm sau, và vẫn luôn được giữ.
- **Các thông số của bản tin:** cửa sổ 4h, mốc so sánh ±4 tuần, chu kỳ bán rã 3 ngày, tối đa 40 tin CoinDesk (8 tin mỗi nhóm), khoảng 12.000 token. Có thể chỉnh sau khi xem bản tin mẫu, vì bước này không dùng dữ liệu test.

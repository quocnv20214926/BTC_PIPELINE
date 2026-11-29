# Bộ lọc tin cho nhánh LLM: kế hoạch triển khai

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tạo bản tin hằng ngày (cửa sổ 7 ngày) từ Fed, FRED và CoinDesk, chọn tin theo quy tắc (bước A) và theo tác động đo trên giá BTC năm 2024 (bước B).

**Architecture:**
- Bốn module trong `llm_branch/filter/`:
  - `items.py`: gom ba nguồn thành một bảng chung và làm sạch;
  - `categorize.py`: phân nhóm bằng quy tắc dạng dữ liệu;
  - `impact.py`: đo tác động so với mốc cùng giờ trong tuần, tính trọng số nhóm;
  - `digest.py`: chọn tin và viết bản tin.
- Script `run_filter.py` nối các bước và ghi kết quả.
- Chỉ dùng pandas/numpy. Không gọi LLM.

**Tech Stack:** Python 3.10+, pandas, numpy, unittest (như `cusum_compare/`).

**Spec:** `docs/superpowers/specs/2026-11-26-news-filter-design.md`

## Global Constraints
- **Không nhìn tương lai:** bản tin ngày D chỉ dùng tin có `D − 7 ngày ≤ avail_utc < D`. Trọng số nhóm chỉ đo trên giai đoạn 2024-01-01 → 2024-12-31.
- **Thước đo:** `post = |log P(t+4h) − log P(t)| / σ_4h(t)`, với `σ_4h = std(lợi suất 5m của 7 ngày trước t) · √48`. `pre` tính tương tự trên [t−4h, t]. `post_24h` dùng 24h và σ·√288.
- **Mốc so sánh:** cùng thứ trong tuần, cùng phút, trong ±4 tuần (±1…±4 tuần, tối đa 8 điểm). Bỏ các điểm có tin cùng nhóm trong ±4h. Cần ít nhất 2 điểm mốc, nếu không thì bỏ tin khỏi phép đo.
- **Chỉ số nhóm:**
  - `impact` = TB(post) / TB(post mốc); `pre_ratio` tương tự cho pre;
  - CI 95% bằng bootstrap theo ngày, 2000 lần, seed 0;
  - p-value một phía (H0: impact ≤ 1) từ bootstrap, hiệu chỉnh Holm.
- **Luật giữ nhóm:**
  - giữ khi `ci_lo > 1`;
  - `reactive` khi `pre_ratio > impact`;
  - nhóm có dưới 30 tin: CoinDesk thì bỏ, nhóm luôn giữ thì vẫn giữ;
  - `weight = impact`; nhóm reactive được giữ thì `weight = 0.5·impact`; nhóm bị bỏ thì `weight = 0`.
- **Nhóm luôn giữ:** fomc_decision, fomc_minutes, fed_speech_chair, fed_speech_other, us_inflation, us_labor, us_activity. Trọng số dùng cho xếp hạng = max(impact đo được, 1.0).
- **Phát biểu Fed** (avail 23:59 ET, không có giờ thật): không đo post/pre 4h. Chỉ đo post_24h tính từ 00:00 UTC ngày hôm sau, để báo cáo.
- **Bản tin:**
  - điểm = weight × 0.5^(tuổi tin theo ngày / 3);
  - CoinDesk tối đa 40 tin, mỗi nhóm tối đa 8; nhóm reactive tối đa 5 cho cả bản tin;
  - ngân sách khoảng 12.000 token, ước lượng 1 token ≈ 4 ký tự.
- **Bước A, CoinDesk:**
  - bỏ các mục `opinion`, `coindesk-indices`, `learn`, `web3`, `consensus-magazine` và mọi mục bắt đầu bằng `consensus-`;
  - bỏ tiêu đề chứa "CoinDesk 20 Performance Update" hoặc "Sponsored";
  - gộp tin trùng: Jaccard trên tập từ (chữ thường, bỏ từ dừng) ≥ 0.6, trong vòng 24h, giữ tin đến trước.
- **Bước A, Fed:**
  - rút gọn: thông cáo FOMC giữ nguyên; biên bản FOMC lấy từ "Participants' Views on Current Conditions" (nếu có) và tối đa 2000 từ; phát biểu và điều trần tối đa 800 từ;
  - phát biểu và điều trần chỉ giữ của Chair, Vice Chair, Governor khi tiêu đề có: economic outlook, outlook, inflation, monetary policy, labor market, economy, interest rate, policy rate;
  - bỏ các tiêu đề có: supervision, community bank, welcoming remarks, opening remarks.
- **Đường dẫn:** đọc `historical_data/news_sources/{fed/fed_docs.jsonl, fred/us_releases.csv, coindesk/articles.jsonl}` và `historical_data/BTCUSDT_5m_all.csv`; ghi vào `historical_data/news_digest/`.
- **Commit:** không commit git trừ khi người dùng yêu cầu. Mỗi task kết thúc bằng việc chép file lên máy người dùng và kiểm tra bằng `grep`, vì lần ghi đầu thường không cập nhật nội dung.

## Review Focus
1. **Tin có `avail_utc` đúng bằng D** (00:00 UTC): không được vào bản tin ngày D. Kiểm thử ở Task 4.
2. **Ngày không có tin CoinDesk nào trong cửa sổ:** bản tin vẫn được tạo, chỉ gồm Fed và FRED, không báo lỗi. Kiểm thử ở Task 4.
3. **Tin rơi vào chỗ thiếu nến 5m**, hoặc nến trước/sau không đủ 4h: tin bị bỏ khỏi phép đo, không báo lỗi, và được đếm trong cột `dropped`. Kiểm thử ở Task 3.
4. **Tin ở đầu hoặc cuối dữ liệu giá, mốc ±4 tuần nằm ngoài dữ liệu:** dùng các điểm mốc còn lại; nếu dưới 2 điểm thì bỏ tin. Kiểm thử ở Task 3.
5. **Hai tiêu đề CoinDesk gần giống nhau cách nhau hơn 24h:** không bị gộp. Kiểm thử ở Task 1.

---

### Task 1: Bảng tin chung và bước A (`items.py`)

**Files:**
- Create: `llm_branch/filter/items.py`
- Test: `llm_branch/filter/test_filter.py`

**Interfaces:**
- Produces:
  - `load_items(src_dir: Path) -> pd.DataFrame`: các cột `id, source ('fed'|'fred'|'coindesk'), kind, section, avail_utc (datetime64[ns, UTC]), title, text, url, speaker_role`. Với FRED, `text` là dòng mô tả từ `fred_line`. Với CoinDesk, `text` là summary.
  - `clean(items: pd.DataFrame) -> pd.DataFrame`: áp quy tắc A trong Global Constraints, kể cả gộp tin trùng.
  - `fed_role(title: str) -> str | None`: trả về `'chair' | 'vice_chair' | 'governor' | None`. "Vice Chair for Supervision" tính là `'vice_chair'`.
  - `condense(kind: str, text: str) -> str`
  - `fred_line(name, period, value, change, change_kind, prev_change) -> str`
  - `jaccard(a: str, b: str) -> float`

- [ ] **Step 1: Viết các test lỗi trong `test_filter.py`**
  - `test_fed_role`: "Speech by Chair Powell on ..." → `'chair'`; "Speech by Vice Chair Jefferson ..." → `'vice_chair'`; "Speech by Governor Waller ..." → `'governor'`.
  - `test_clean_drops_coindesk_sections`: các dòng có section `opinion` và `consensus-toronto-2025-coverage`, cùng tiêu đề "CoinDesk 20 Performance Update: ...", đều bị bỏ; dòng section `markets` được giữ.
  - `test_clean_fed_speech_topics`: "Speech by Governor Waller on the economic outlook" được giữ; "Speech by Vice Chair for Supervision Bowman on modernizing banking supervision" và "Welcoming remarks by Governor Waller" bị bỏ.
  - `test_dedupe_within_24h`: "Bitcoin drops to $92,000 as holders sell" lúc 10:00 và "Bitcoin drops to $92,000 as long-term holders sell" lúc 15:00 cùng ngày chỉ còn tin 10:00.
  - `test_dedupe_not_after_24h`: hai tiêu đề như trên nhưng cách nhau 30h thì giữ cả hai. *(Review Focus 5)*
  - `test_condense_minutes`: văn bản có 5000 từ trước "Participants' Views on Current Conditions" → kết quả bắt đầu bằng cụm đó và ≤ 2000 từ. Phát biểu 3000 từ → 800 từ.
  - `test_fred_line`: `fred_line("CPI (SA)", "2026-10-01", 337.476, 0.3503, "pct", 0.6485)` == `"CPI (SA) 2026-10: +0.35% so với kỳ trước (kỳ trước: +0.65%)"`. Với `change_kind="level"`, giá trị in ra là giá trị gốc, không có phần thay đổi.

- [ ] **Step 2: Chạy test, xác nhận lỗi**
  Run: `python -m unittest discover -s llm_branch/filter -p "test_*.py" -v`
  Expected: FAIL / ImportError `items`.

- [ ] **Step 3: Viết `items.py`** theo Interfaces và Global Constraints.
  - `load_items` đọc `avail_utc` bằng `pd.to_datetime(..., utc=True, format="ISO8601")`.
  - `id` = `f"{source}:{url or series_id+period}"`.
  - FRED: `prev_change` là `change` của dòng trước cùng `series_id`, sắp theo `release_date`.
  - Từ dừng: một danh sách nhỏ tiếng Anh viết sẵn trong module (the, a, an, as, to, of, in, on, for, and, is, are, at, by, with).

- [ ] **Step 4: Chạy test, xác nhận đạt**
  Run: lệnh ở Step 2. Expected: các test của Task 1 PASS.

- [ ] **Step 5: Chép lên máy người dùng và kiểm tra**
  `device_commit_files`, rồi `grep -c "def load_items" llm_branch/filter/items.py` == 1.

### Task 2: Phân nhóm (`categorize.py`)

**Files:**
- Create: `llm_branch/filter/categorize.py`
- Test: thêm vào `llm_branch/filter/test_filter.py`

**Interfaces:**
- Consumes: bảng từ `clean()`, gồm các cột `source, kind, title, text, speaker_role, url`.
- Produces:
  - `RULES: list[tuple[str, str, str]]`: (category, source, regex trên `title + " " + text[:300]`), áp theo thứ tự, nhóm đầu tiên khớp được chọn.
  - `ALWAYS_KEEP: frozenset[str]`
  - `categorize(items: pd.DataFrame) -> pd.Series` (tên các nhóm trong bảng ở mục 3 của spec).
  - Fed: theo `kind` và `speaker_role`; `fomc_decision` khi `kind=='press_monetary'` và tiêu đề có "FOMC statement".
  - FRED: theo `series_id` trong `url`/`id`. us_inflation = {CPIAUCSL, CPILFESL, PCEPI, PCEPILFE, PPIFIS}; us_labor = {PAYEMS, UNRATE, ICSA, JTSJOL}; us_activity = {RSAFS, GDPC1, UMCSENT}.

- [ ] **Step 1: Viết các test lỗi**
  - `test_categorize_fed`: "Federal Reserve issues FOMC statement" → `fomc_decision`; `kind='fomc_minutes'` → `fomc_minutes`; role chair → `fed_speech_chair`; role governor → `fed_speech_other`; "Minutes of the Board's discount rate meetings" → `fed_other`.
  - `test_categorize_fred`: id chứa `CPILFESL` → `us_inflation`; `ICSA` → `us_labor`; `GDPC1` → `us_activity`.
  - `test_categorize_coindesk`:
    - "Bitcoin ETFs See $500M Inflows as BlackRock's IBIT Leads" → `cd_etf_flows`;
    - "Powell Signals Rate Cut as Inflation Cools" → `cd_macro_fed`;
    - "SEC Sues Exchange Over Unregistered Securities" → `cd_regulation`;
    - "Trump Tariffs Rattle Crypto Markets" → `cd_geopolitics_trade`;
    - "Strategy Buys 10,000 BTC" → `cd_institutional`;
    - "Bybit Hacked for $1.4B" → `cd_exchange_security`;
    - "Bitcoin Drops to $92,000 as Long-Term Holders Take Profit" → `cd_market_report`;
    - "Bitcoin Funding Rates Flip Negative" → `cd_derivatives_onchain`;
    - "Solana Memecoin Surges 300%" → `cd_altcoin_only`;
    - "Crypto Startup Hires New CMO" → `cd_other`.
  - `test_always_keep`: `ALWAYS_KEEP` đúng bằng 7 nhóm trong Global Constraints.

- [ ] **Step 2: Chạy test, xác nhận lỗi.** Expected: FAIL.

- [ ] **Step 3: Viết `categorize.py`.**
  Thứ tự các quy tắc CoinDesk: etf_flows → macro_fed → regulation → geopolitics_trade → exchange_security → institutional → derivatives_onchain → market_report → altcoin_only → other. Như vậy tin vĩ mô hay ETF có nhắc giá vẫn không bị xếp vào nhóm tường thuật. `altcoin_only` khớp khi có tên altcoin (ether, ETH, solana, SOL, XRP, dogecoin, memecoin, cardano, …) và không có bitcoin/BTC/crypto market. Từ khoá còn lại do người làm chọn.

- [ ] **Step 4: Chạy test, xác nhận đạt.**

- [ ] **Step 5: Chép lên máy người dùng và kiểm tra bằng grep `ALWAYS_KEEP`.**

### Task 3: Đo tác động và trọng số (`impact.py`)

**Files:**
- Create: `llm_branch/filter/impact.py`
- Test: thêm vào `llm_branch/filter/test_filter.py`

**Interfaces:**
- Consumes: bảng đã có cột `category` (Task 2) và `ALWAYS_KEEP`.
- Produces:
  - `load_prices(csv_5m: Path, start, end) -> pd.Series`: log close, index là open time UTC theo lưới 5 phút. Nến thiếu là NaN, không nội suy.
  - `event_stats(logc: pd.Series, times: pd.DatetimeIndex, horizon_h: int = 4) -> pd.DataFrame`: cột `pre, post`. Dòng NaN khi thiếu dữ liệu trong [t−7d−4h, t+horizon] hoặc σ không tính được.
  - `baseline_times(t: pd.Timestamp, weeks: int = 4) -> list[pd.Timestamp]`
  - `group_impact(items: pd.DataFrame, logc: pd.Series, start: str, end: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame`. Mỗi nhóm một dòng, các cột: `category, n, dropped, impact, ci_lo, ci_hi, pre_ratio, reactive, p_one_sided, p_holm, post24_ratio, keep, weight`.
  - `save_weights(tbl, path)` và `load_weights(path) -> dict[str, dict]` (theo nhóm: weight, keep, reactive).

- [ ] **Step 1: Viết các test lỗi** (giá giả: random walk 5m trong 120 ngày, seed cố định)
  - `test_event_stats_known_jump`: chèn bước nhảy +5σ ngay sau t → `post` > 4. Bước nhảy ngay trước t → `pre` > 4 và `post` < 2.
  - `test_event_stats_gap_dropped`: xoá 1h nến sau t → dòng NaN. Trong `group_impact`, tin đó được tính vào `dropped`. *(Review Focus 3)*
  - `test_baseline_same_slot`: với t = thứ Tư 13:30 UTC, mọi điểm mốc đều là thứ Tư 13:30, cách t bội số của 7 ngày, tối đa 8 điểm.
  - `test_baseline_edge_of_data`: tin ở ngày thứ 10 của dữ liệu thì chỉ còn các mốc +1…+4 tuần. Tin có dưới 2 mốc nằm trong dữ liệu thì bị bỏ. *(Review Focus 4)*
  - `test_group_rules`: dữ liệu giả có ba nhóm:
    - nhóm "news" (40 tin, mỗi tin có bước nhảy sau t) → `keep=True`, `reactive=False`, `ci_lo > 1`, `weight == impact`;
    - nhóm "report" (40 tin, bước nhảy trước t và một bước nhỏ hơn sau t) → `reactive=True`, và nếu được giữ thì `weight == 0.5*impact`;
    - nhóm "noise" (40 tin ngẫu nhiên) → `keep=False`, `weight == 0`.
  - `test_small_group`: nhóm CoinDesk 10 tin → `keep=False`. Nhóm `us_labor` 10 tin → `keep=True`, `weight >= 1.0`.

- [ ] **Step 2: Chạy test, xác nhận lỗi.**

- [ ] **Step 3: Viết `impact.py`.**
  - Bootstrap: lấy lại các ngày (ngày UTC của tin) có hoàn lại. Tỉ số tính trên tổng post / tổng post mốc của các tin trong những ngày được lấy.
  - `p_one_sided` = tỉ lệ lần bootstrap có tỉ số ≤ 1. Holm hiệu chỉnh trên các nhóm có n ≥ 30.
  - Phát biểu Fed (`fed_speech_*`) chỉ có `post24_ratio`, đo từ 00:00 UTC ngày hôm sau (`horizon_h=24`, σ·√288). `impact` để NaN, nhóm giữ nhờ `ALWAYS_KEEP`, `weight = 1.0`.

- [ ] **Step 4: Chạy test, xác nhận đạt.**

- [ ] **Step 5: Chép lên máy người dùng và kiểm tra bằng grep `def group_impact`.**

### Task 4: Bản tin hằng ngày (`digest.py`)

**Files:**
- Create: `llm_branch/filter/digest.py`
- Test: thêm vào `llm_branch/filter/test_filter.py`

**Interfaces:**
- Consumes: bảng có `category`, và `weights: dict` từ `load_weights`.
- Produces:
  - `build_digest(items, weights, day: pd.Timestamp, budget_tokens=12000, max_cd=40, max_per_cat=8, max_reactive=5, half_life_days=3.0) -> tuple[str, pd.DataFrame]`: trả về markdown và bảng tin được chọn (các cột `id, category, score, avail_utc, title`).
  - `write_range(items, weights, start: str, end: str, out_dir: Path) -> pd.DataFrame`: ghi `<YYYY-MM-DD>.md` và `.json` cho mỗi ngày; trả về bảng thống kê mỗi ngày (`day, n_fed, n_fred, n_cd, approx_tokens`).
  - Ba phần markdown theo thứ tự, tiêu đề đúng như sau: `## Fed`, `## Số liệu kinh tế Mỹ`, `## Tin crypto (CoinDesk)`. Mỗi tin một khối: `- [YYYY-MM-DD HH:MM UTC] (nhóm) Tiêu đề` cùng phần text đã rút gọn ở dòng dưới.

- [ ] **Step 1: Viết các test lỗi**
  - `test_window_excludes_D`: tin lúc D 00:00:00 UTC không có trong bản tin ngày D. Tin lúc D − 1 phút thì có. Tin lúc D − 7 ngày − 1 phút thì không. *(Review Focus 1)*
  - `test_no_coindesk_day`: cửa sổ chỉ có 1 tin FRED và 1 tin Fed → markdown có hai phần Fed và Số liệu, phần CoinDesk ghi "(không có tin)", không báo lỗi. *(Review Focus 2)*
  - `test_caps`: 100 tin CoinDesk cùng nhóm có weight > 0 → chọn đúng 8. 100 tin trải trên 10 nhóm → tổng ≤ 40. Nhóm reactive → ≤ 5.
  - `test_weight_zero_excluded`: tin thuộc nhóm có weight 0 không được chọn.
  - `test_budget`: các tin dài vượt ngân sách → `len(markdown)/4 <= budget_tokens * 1.05`. Tin Fed/FRED được thêm trước tin CoinDesk.
  - `test_recency`: hai tin cùng nhóm, tin 1 ngày tuổi có điểm > tin 6 ngày tuổi, đúng tỉ lệ 0.5^(5/3).

- [ ] **Step 2: Chạy test, xác nhận lỗi.**

- [ ] **Step 3: Viết `digest.py`.**

- [ ] **Step 4: Chạy test, xác nhận đạt.** Toàn bộ file test phải PASS.

- [ ] **Step 5: Chép lên máy người dùng và kiểm tra bằng grep `def build_digest`.**

### Task 5: Chạy trên dữ liệu thật (`run_filter.py`)

**Files:**
- Create: `llm_branch/filter/run_filter.py`, `llm_branch/filter/README.md`
- Modify: `llm_branch/README.md` (thêm một đoạn về bộ lọc)

**Interfaces:**
- Consumes: mọi hàm ở Task 1–4.
- Produces:
  - CLI: `python llm_branch/filter/run_filter.py --calib-start 2024-01-01 --calib-end 2025-01-01 --digest-start 2024-02-01 --digest-end 2026-11-27`.
  - Ghi vào `historical_data/news_digest/`:
    - `impact_2024.csv` (bảng nhóm), `weights.json`;
    - `items_categorized.parquet`, nếu không có pyarrow thì `.csv`;
    - `official/<day>.md|json`, `digest_stats.csv`;
    - `filter_report.txt`: số tin trước và sau bước A theo nguồn; số tin theo nhóm; bảng tác động; thống kê token mỗi ngày (TB, p95, max).

- [ ] **Step 1: Viết `run_filter.py` và README** theo Interfaces. README ghi lệnh chạy, các file ra, và cách đọc bảng tác động.

- [ ] **Step 2: Chạy trên máy ảo của thiết bị** (dữ liệu nằm ở đó).
  Run: `cd ~/mnt/BTC_PIPELINE && python3 llm_branch/filter/run_filter.py`
  Expected:
  - chạy xong không lỗi;
  - `impact_2024.csv` có đủ 18 nhóm;
  - các nhóm Fed/FRED có `keep=True`;
  - `cd_market_report` có `pre_ratio` được báo cáo;
  - `approx_tokens` TB của bản tin ≤ 12.600.

- [ ] **Step 3: Kiểm tra kết quả bằng mắt**
  - Đọc `filter_report.txt` và 3 bản tin mẫu: một ngày có FOMC, một ngày có CPI, một ngày cuối tuần.
  - Xác nhận không có tin nào có `avail_utc ≥ day`: chạy một đoạn Python ngắn trên các file `.json`, kết quả phải là 0 vi phạm.

- [ ] **Step 4: Chép lên máy người dùng, kiểm tra grep, và báo kết quả cho người dùng** bằng bảng tác động theo nhóm.

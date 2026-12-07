# News filter for the LLM branch: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a daily digest (7-day window) from Fed, FRED, and CoinDesk, selecting news by rules (step A) and by impact measured on 2024 BTC prices (step B).

**Architecture:**
- Four modules in `llm_branch/filter/`:
  - `items.py`: merges the three sources into one shared table and cleans it;
  - `categorize.py`: categorizes with data-driven rules;
  - `impact.py`: measures impact against the same-time-of-week baseline and computes category weights;
  - `digest.py`: selects news and writes the digest.
- The script `run_filter.py` chains the steps and writes the results.
- Only pandas/numpy. No LLM calls.

**Tech Stack:** Python 3.10+, pandas, numpy, unittest (as in `cusum_compare/`).

**Spec:** `docs/superpowers/specs/2026-11-26-news-filter-design.md`

## Global Constraints
- **No look-ahead:** the digest for day D only uses news with `D − 7 days ≤ avail_utc < D`. Category weights are measured only on the period 2024-01-01 → 2024-12-31.
- **Measures:** `post = |log P(t+4h) − log P(t)| / σ_4h(t)`, with `σ_4h = std(5m returns of the 7 days before t) · √48`. `pre` is computed similarly on [t−4h, t]. `post_24h` uses 24h and σ·√288.
- **Baseline:** same day of week, same minute, within ±4 weeks (±1…±4 weeks, at most 8 points). Drop points that have same-category news within ±4h. At least 2 baseline points are required, otherwise the item is dropped from the measurement.
- **Category metrics:**
  - `impact` = mean(post) / mean(baseline post); `pre_ratio` is similar for pre;
  - 95% CI by day-level bootstrap, 2000 resamples, seed 0;
  - one-sided p-value (H0: impact ≤ 1) from the bootstrap, Holm-adjusted.
- **Category keep rule:**
  - keep when `ci_lo > 1`;
  - `reactive` when `pre_ratio > impact`;
  - categories with fewer than 30 items: dropped for CoinDesk, still kept for always-keep categories;
  - `weight = impact`; a kept reactive category gets `weight = 0.5·impact`; a dropped category gets `weight = 0`.
- **Always-keep categories:** fomc_decision, fomc_minutes, fed_speech_chair, fed_speech_other, us_inflation, us_labor, us_activity. The weight used for ranking = max(measured impact, 1.0).
- **Fed speeches** (avail 23:59 ET, no real time): no 4h post/pre measurement. Only post_24h, counted from 00:00 UTC of the next day, is measured, for reporting.
- **Digest:**
  - score = weight × 0.5^(item age in days / 3);
  - CoinDesk at most 40 items, at most 8 per category; reactive categories at most 5 for the whole digest;
  - budget about 12,000 tokens, estimating 1 token ≈ 4 characters.
- **Step A, CoinDesk:**
  - drop the `opinion`, `coindesk-indices`, `learn`, `web3`, `consensus-magazine` sections and every section starting with `consensus-`;
  - drop headlines containing "CoinDesk 20 Performance Update" or "Sponsored";
  - merge duplicates: Jaccard over word sets (lowercase, stop words removed) ≥ 0.6, within 24h, keep the earlier item.
- **Step A, Fed:**
  - shortening: keep the FOMC statement in full; take FOMC minutes from "Participants' Views on Current Conditions" (if present) and at most 2000 words; speeches and testimony at most 800 words;
  - keep speeches and testimony only from the Chair, Vice Chair, and Governors when the title contains: economic outlook, outlook, inflation, monetary policy, labor market, economy, interest rate, policy rate;
  - drop titles containing: supervision, community bank, welcoming remarks, opening remarks.
- **Paths:** read `historical_data/news_sources/{fed/fed_docs.jsonl, fred/us_releases.csv, coindesk/articles.jsonl}` and `historical_data/BTCUSDT_5m_all.csv`; write to `historical_data/news_digest/`.
- **Commit:** do not git commit unless the user asks. Each task ends by copying the file to the user's machine and checking with `grep`, because the first write often does not update the content.

## Review Focus
1. **News with `avail_utc` exactly equal to D** (00:00 UTC): must not enter the digest for day D. Tested in Task 4.
2. **A day with no CoinDesk news in the window:** the digest is still produced, with only Fed and FRED, without an error. Tested in Task 4.
3. **News falling in a missing 5m candle gap**, or with fewer than 4h of candles before/after: the item is dropped from the measurement, without an error, and counted in the `dropped` column. Tested in Task 3.
4. **News at the start or end of the price data, with ±4-week baselines outside the data:** use the remaining baseline points; if fewer than 2, drop the item. Tested in Task 3.
5. **Two nearly identical CoinDesk headlines more than 24h apart:** not merged. Tested in Task 1.

---

### Task 1: Shared news table and step A (`items.py`)

**Files:**
- Create: `llm_branch/filter/items.py`
- Test: `llm_branch/filter/test_filter.py`

**Interfaces:**
- Produces:
  - `load_items(src_dir: Path) -> pd.DataFrame`: columns `id, source ('fed'|'fred'|'coindesk'), kind, section, avail_utc (datetime64[ns, UTC]), title, text, url, speaker_role`. For FRED, `text` is the description line from `fred_line`. For CoinDesk, `text` is the summary.
  - `clean(items: pd.DataFrame) -> pd.DataFrame`: applies the step A rules in Global Constraints, including duplicate merging.
  - `fed_role(title: str) -> str | None`: returns `'chair' | 'vice_chair' | 'governor' | None`. "Vice Chair for Supervision" counts as `'vice_chair'`.
  - `condense(kind: str, text: str) -> str`
  - `fred_line(name, period, value, change, change_kind, prev_change) -> str`
  - `jaccard(a: str, b: str) -> float`

- [ ] **Step 1: Write the failing tests in `test_filter.py`**
  - `test_fed_role`: "Speech by Chair Powell on ..." → `'chair'`; "Speech by Vice Chair Jefferson ..." → `'vice_chair'`; "Speech by Governor Waller ..." → `'governor'`.
  - `test_clean_drops_coindesk_sections`: rows with sections `opinion` and `consensus-toronto-2025-coverage`, and the headline "CoinDesk 20 Performance Update: ...", are all dropped; a row with section `markets` is kept.
  - `test_clean_fed_speech_topics`: "Speech by Governor Waller on the economic outlook" is kept; "Speech by Vice Chair for Supervision Bowman on modernizing banking supervision" and "Welcoming remarks by Governor Waller" are dropped.
  - `test_dedupe_within_24h`: "Bitcoin drops to $92,000 as holders sell" at 10:00 and "Bitcoin drops to $92,000 as long-term holders sell" at 15:00 on the same day leave only the 10:00 item.
  - `test_dedupe_not_after_24h`: the same two headlines 30h apart keep both. *(Review Focus 5)*
  - `test_condense_minutes`: text with 5000 words before "Participants' Views on Current Conditions" → the result starts with that phrase and is ≤ 2000 words. A 3000-word speech → 800 words.
  - `test_fred_line`: `fred_line("CPI (SA)", "2026-10-01", 337.476, 0.3503, "pct", 0.6485)` == `"CPI (SA) 2026-10: +0.35% vs previous period (previous: +0.65%)"`. With `change_kind="level"`, the printed value is the raw value, with no change part.

- [ ] **Step 2: Run the tests, confirm they fail**
  Run: `python -m unittest discover -s llm_branch/filter -p "test_*.py" -v`
  Expected: FAIL / ImportError `items`.

- [ ] **Step 3: Write `items.py`** following Interfaces and Global Constraints.
  - `load_items` reads `avail_utc` with `pd.to_datetime(..., utc=True, format="ISO8601")`.
  - `id` = `f"{source}:{url or series_id+period}"`.
  - FRED: `prev_change` is the `change` of the previous row with the same `series_id`, sorted by `release_date`.
  - Stop words: a small English list written into the module (the, a, an, as, to, of, in, on, for, and, is, are, at, by, with).

- [ ] **Step 4: Run the tests, confirm they pass**
  Run: the command from Step 2. Expected: the Task 1 tests PASS.

- [ ] **Step 5: Copy to the user's machine and check**
  `device_commit_files`, then `grep -c "def load_items" llm_branch/filter/items.py` == 1.

### Task 2: Categorization (`categorize.py`)

**Files:**
- Create: `llm_branch/filter/categorize.py`
- Test: append to `llm_branch/filter/test_filter.py`

**Interfaces:**
- Consumes: the table from `clean()`, with columns `source, kind, title, text, speaker_role, url`.
- Produces:
  - `RULES: list[tuple[str, str, str]]`: (category, source, regex over `title + " " + text[:300]`), applied in order, the first matching category is chosen.
  - `ALWAYS_KEEP: frozenset[str]`
  - `categorize(items: pd.DataFrame) -> pd.Series` (category names as in the table in section 3 of the spec).
  - Fed: by `kind` and `speaker_role`; `fomc_decision` when `kind=='press_monetary'` and the title contains "FOMC statement".
  - FRED: by `series_id` in `url`/`id`. us_inflation = {CPIAUCSL, CPILFESL, PCEPI, PCEPILFE, PPIFIS}; us_labor = {PAYEMS, UNRATE, ICSA, JTSJOL}; us_activity = {RSAFS, GDPC1, UMCSENT}.

- [ ] **Step 1: Write the failing tests**
  - `test_categorize_fed`: "Federal Reserve issues FOMC statement" → `fomc_decision`; `kind='fomc_minutes'` → `fomc_minutes`; role chair → `fed_speech_chair`; role governor → `fed_speech_other`; "Minutes of the Board's discount rate meetings" → `fed_other`.
  - `test_categorize_fred`: id containing `CPILFESL` → `us_inflation`; `ICSA` → `us_labor`; `GDPC1` → `us_activity`.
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
  - `test_always_keep`: `ALWAYS_KEEP` is exactly the 7 categories in Global Constraints.

- [ ] **Step 2: Run the tests, confirm they fail.** Expected: FAIL.

- [ ] **Step 3: Write `categorize.py`.**
  Order of the CoinDesk rules: etf_flows → macro_fed → regulation → geopolitics_trade → exchange_security → institutional → derivatives_onchain → market_report → altcoin_only → other. This way macro or ETF news that mentions price is still not placed in the reporting category. `altcoin_only` matches when an altcoin name is present (ether, ETH, solana, SOL, XRP, dogecoin, memecoin, cardano, …) and there is no bitcoin/BTC/crypto market. The remaining keywords are left to the implementer.

- [ ] **Step 4: Run the tests, confirm they pass.**

- [ ] **Step 5: Copy to the user's machine and check with grep for `ALWAYS_KEEP`.**

### Task 3: Impact measurement and weights (`impact.py`)

**Files:**
- Create: `llm_branch/filter/impact.py`
- Test: append to `llm_branch/filter/test_filter.py`

**Interfaces:**
- Consumes: a table that already has the `category` column (Task 2) and `ALWAYS_KEEP`.
- Produces:
  - `load_prices(csv_5m: Path, start, end) -> pd.Series`: log close, indexed by UTC open time on a 5-minute grid. Missing candles are NaN, not interpolated.
  - `event_stats(logc: pd.Series, times: pd.DatetimeIndex, horizon_h: int = 4) -> pd.DataFrame`: columns `pre, post`. A row is NaN when data is missing in [t−7d−4h, t+horizon] or σ cannot be computed.
  - `baseline_times(t: pd.Timestamp, weeks: int = 4) -> list[pd.Timestamp]`
  - `group_impact(items: pd.DataFrame, logc: pd.Series, start: str, end: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame`. One row per category, columns: `category, n, dropped, impact, ci_lo, ci_hi, pre_ratio, reactive, p_one_sided, p_holm, post24_ratio, keep, weight`.
  - `save_weights(tbl, path)` and `load_weights(path) -> dict[str, dict]` (per category: weight, keep, reactive).

- [ ] **Step 1: Write the failing tests** (synthetic prices: a 5m random walk over 120 days, fixed seed)
  - `test_event_stats_known_jump`: insert a +5σ step right after t → `post` > 4. A step right before t → `pre` > 4 and `post` < 2.
  - `test_event_stats_gap_dropped`: delete 1h of candles after t → a NaN row. In `group_impact`, that item is counted in `dropped`. *(Review Focus 3)*
  - `test_baseline_same_slot`: for t = Wednesday 13:30 UTC, every baseline point is Wednesday 13:30, a multiple of 7 days from t, at most 8 points.
  - `test_baseline_edge_of_data`: an item on day 10 of the data only has the +1…+4 week baselines left. An item with fewer than 2 baselines inside the data is dropped. *(Review Focus 4)*
  - `test_group_rules`: synthetic data with three categories:
    - category "news" (40 items, each with a step after t) → `keep=True`, `reactive=False`, `ci_lo > 1`, `weight == impact`;
    - category "report" (40 items, a step before t and a smaller step after t) → `reactive=True`, and if kept then `weight == 0.5*impact`;
    - category "noise" (40 random items) → `keep=False`, `weight == 0`.
  - `test_small_group`: a CoinDesk category with 10 items → `keep=False`. A `us_labor` category with 10 items → `keep=True`, `weight >= 1.0`.

- [ ] **Step 2: Run the tests, confirm they fail.**

- [ ] **Step 3: Write `impact.py`.**
  - Bootstrap: resample days (the UTC day of the item) with replacement. The ratio is computed as the sum of post / the sum of baseline post over the items in the resampled days.
  - `p_one_sided` = the fraction of bootstrap draws with ratio ≤ 1. Holm adjustment over categories with n ≥ 30.
  - Fed speeches (`fed_speech_*`) only have `post24_ratio`, measured from 00:00 UTC of the next day (`horizon_h=24`, σ·√288). `impact` stays NaN, the category is kept through `ALWAYS_KEEP`, `weight = 1.0`.

- [ ] **Step 4: Run the tests, confirm they pass.**

- [ ] **Step 5: Copy to the user's machine and check with grep for `def group_impact`.**

### Task 4: Daily digest (`digest.py`)

**Files:**
- Create: `llm_branch/filter/digest.py`
- Test: append to `llm_branch/filter/test_filter.py`

**Interfaces:**
- Consumes: a table with `category`, and `weights: dict` from `load_weights`.
- Produces:
  - `build_digest(items, weights, day: pd.Timestamp, budget_tokens=12000, max_cd=40, max_per_cat=8, max_reactive=5, half_life_days=3.0) -> tuple[str, pd.DataFrame]`: returns the markdown and a table of selected items (columns `id, category, score, avail_utc, title`).
  - `write_range(items, weights, start: str, end: str, out_dir: Path) -> pd.DataFrame`: writes `<YYYY-MM-DD>.md` and `.json` for each day; returns a per-day statistics table (`day, n_fed, n_fred, n_cd, approx_tokens`).
  - Three markdown sections in order, with exactly these headings: `## Fed`, `## US economic data`, `## Crypto news (CoinDesk)`. One block per item: `- [YYYY-MM-DD HH:MM UTC] (category) Title` followed by the shortened text on the next line.

- [ ] **Step 1: Write the failing tests**
  - `test_window_excludes_D`: an item at D 00:00:00 UTC is not in the digest for day D. An item at D − 1 minute is. An item at D − 7 days − 1 minute is not. *(Review Focus 1)*
  - `test_no_coindesk_day`: a window with only 1 FRED item and 1 Fed item → the markdown has the Fed and economic data sections, the CoinDesk section says "(no news)", with no error. *(Review Focus 2)*
  - `test_caps`: 100 CoinDesk items in the same category with weight > 0 → exactly 8 selected. 100 items spread over 10 categories → total ≤ 40. A reactive category → ≤ 5.
  - `test_weight_zero_excluded`: items in a category with weight 0 are not selected.
  - `test_budget`: long items exceeding the budget → `len(markdown)/4 <= budget_tokens * 1.05`. Fed/FRED items are added before CoinDesk items.
  - `test_recency`: two items in the same category, the 1-day-old item has a higher score than the 6-day-old item, in exactly the ratio 0.5^(5/3).

- [ ] **Step 2: Run the tests, confirm they fail.**

- [ ] **Step 3: Write `digest.py`.**

- [ ] **Step 4: Run the tests, confirm they pass.** The whole test file must PASS.

- [ ] **Step 5: Copy to the user's machine and check with grep for `def build_digest`.**

### Task 5: Run on real data (`run_filter.py`)

**Files:**
- Create: `llm_branch/filter/run_filter.py`, `llm_branch/filter/README.md`
- Modify: `llm_branch/README.md` (add a paragraph about the filter)

**Interfaces:**
- Consumes: all functions from Tasks 1–4.
- Produces:
  - CLI: `python llm_branch/filter/run_filter.py --calib-start 2024-01-01 --calib-end 2025-01-01 --digest-start 2024-02-01 --digest-end 2026-11-27`.
  - Writes to `historical_data/news_digest/`:
    - `impact_2024.csv` (category table), `weights.json`;
    - `items_categorized.parquet`, or `.csv` if pyarrow is unavailable;
    - `official/<day>.md|json`, `digest_stats.csv`;
    - `filter_report.txt`: item counts before and after step A by source; item counts by category; the impact table; per-day token statistics (mean, p95, max).

- [ ] **Step 1: Write `run_filter.py` and the README** following Interfaces. The README documents the run command, the output files, and how to read the impact table.

- [ ] **Step 2: Run in the device VM** (the data is there).
  Run: `cd ~/mnt/BTC_PIPELINE && python3 llm_branch/filter/run_filter.py`
  Expected:
  - finishes without error;
  - `impact_2024.csv` has all 18 categories;
  - the Fed/FRED categories have `keep=True`;
  - `cd_market_report` has `pre_ratio` reported;
  - the mean `approx_tokens` of the digests is ≤ 12,600.

- [ ] **Step 3: Inspect the results by eye**
  - Read `filter_report.txt` and 3 sample digests: a day with an FOMC release, a day with CPI, and a weekend day.
  - Confirm that no item has `avail_utc ≥ day`: run a short Python snippet over the `.json` files; the result must be 0 violations.

- [ ] **Step 4: Copy to the user's machine, check with grep, and report the results to the user** with the impact table by category.

# Design: news filter for the LLM branch (2026-11-26)

## 1. Purpose
The LLM branch runs every day at 00:00 UTC. The LLM reads reputable news from the previous 7 days and gives a view on the BTC trend for the next 7 days: up, down, or unclear. This view constrains the H1 strategy: an H1 signal opposing the view is allowed at most 1 trade instead of 5.

The news filter is the step between the raw data and the LLM. For each day D, it selects, from three sources (Fed, FRED, CoinDesk), the news worth reading in the window [D − 7 days, D), then assembles it into **one digest** sent to the LLM.

**Why a filter is needed** (not to save cost: an unfiltered 7-day window is only about 25–40 thousand tokens):
- **Remove noise:** opinion pieces, index updates, altcoin news, duplicates.
- **Answer the committee:** every item is selected for an explainable, verifiable reason. The user's requirement: filter by the **real impact** of the news, avoiding picking news that merely happens to coincide with price moves.

## 2. Goals, non-goals, and what must not happen
**Goals**
- A compact daily digest (about 8–15 thousand tokens) that prioritizes news with impact proven on data.
- Each item in the digest carries the reason it was selected: category, weight, source.
- An evidence table (section 4) for the thesis: which news categories make BTC move abnormally, with statistical tests.
- A design reusable for the Telegram channel later: only a Vietnamese-language categorizer needs to be added.

**Non-goals (in this part)**
- No LLM calls, not even a small LLM for scoring.
- No direction forecasting and no up/down labeling. The filter only measures the magnitude of impact; direction is the LLM's job.
- No evaluation of trading results. That is done later, once the LLM's views are available.

**What must not happen (if it does, it counts as a failure even though the code runs)**
- **Look-ahead.** The digest for day D only uses news with `avail_utc < D`. Category weights are measured only on the calibration period (section 4), never using prices after this period.
- **Keeping a category that merely reports a price move that just happened** (such as "Bitcoin drops to $92K") only because price stays volatile after the news.
- **Calling a category "impactful" only because its news comes out during US market hours**, which are naturally volatile. It must be compared against the same time slot in other weeks.

## 3. Step A: cleaning and categorization (rule-based)

**Fed**
- Always keep the FOMC statement (`press_monetary` containing "FOMC statement") and the FOMC minutes.
- Speeches and testimony: keep only those of the Chair, Vice Chair, and Governors, with titles about the economy or monetary policy (outlook, inflation, monetary policy, labor market, economy). Drop items on bank supervision, community banks, and event welcome remarks.
- Other releases (discount rate meeting minutes, ...): a separate category. Step B decides whether to keep or drop it.
- Shorten long texts:
  - FOMC statement: keep in full;
  - FOMC minutes: take only the economic assessment and policy decision sections, at most about 2,000 words;
  - speeches: the first ~800 words.

**FRED**
- Keep all 12 indicators.
- Write each release as one line: name, period, value, change versus the previous period, and the change of the period before that. Example: "CPI Oct 2026: +0.35% m/m (previous month +0.65%)".
- All figures are **first releases** (ALFRED, `output_type=4`). The change for the period before last comes from the previous release line in the same file, also a first-release figure. This way the LLM only sees what the market knew on day D, with no leakage of the future through later revisions.

**CoinDesk**
- Drop the `opinion`, `coindesk-indices`, `consensus-*`, `learn`, `web3`, and `consensus-magazine` sections.
- Drop "CoinDesk 20 Performance Update" headlines and sponsored news.
- Merge duplicates: two headlines within 24h with word overlap (Jaccard over words, after removing stop words) ≥ 0.6 keep the earlier item.

**Categorization**
Each item is assigned exactly one category by keyword rules. Rules are applied in priority order; the first matching category is chosen.

| Category | Source | Examples |
|---|---|---|
| fomc_decision | Fed | FOMC statement |
| fomc_minutes | Fed | FOMC minutes |
| fed_speech_chair | Fed | Chair's speeches/testimony |
| fed_speech_other | Fed | Vice Chair and Governors' speeches on the economy |
| fed_other | Fed | Other releases |
| us_inflation | FRED | CPI, core CPI, PCE, core PCE, PPI |
| us_labor | FRED | NFP, unemployment, jobless claims, JOLTS |
| us_activity | FRED | Retail sales, GDP, UMich |
| cd_etf_flows | CoinDesk | ETF, fund flows, BlackRock, IBIT |
| cd_macro_fed | CoinDesk | Fed, interest rates, inflation, Powell, Treasury, DXY |
| cd_regulation | CoinDesk | SEC, CFTC, laws, regulation, Congress, stablecoin bill |
| cd_geopolitics_trade | CoinDesk | tariffs, war, sanctions, Trump (policy) |
| cd_institutional | CoinDesk | funds, companies buying BTC (Strategy/MicroStrategy...), banks |
| cd_exchange_security | CoinDesk | exchanges, hacks, bankruptcies, large liquidations |
| cd_market_report | CoinDesk | price reports: "drops to", "rises", "hits", Daybook, First Mover |
| cd_derivatives_onchain | CoinDesk | funding, options, open interest, on-chain, miners |
| cd_altcoin_only | CoinDesk | only about altcoins, no mention of BTC or the broad market |
| cd_other | CoinDesk | everything else |

The full keyword list is in the code. The category statistics table (section 4) allows the categorization to be re-checked.

## 4. Step B: measuring real impact to assign category weights

**Calibration period:** 2024-01-01 → 2024-12-31. Only this period is used. Later periods are reserved for the dev and test of the LLM branch, so they are not touched.

**Accuracy of `avail_utc`** (checked on data as of 26 Nov):
- **FRED:** the first-release date comes from ALFRED, plus the actual release time (08:30 ET; UMich and JOLTS 10:00 ET). This is the real time, not midnight.
- **CoinDesk:** the original publication time (`published`), readable for 100% of articles. The `edited_late` flag only indicates that the edit date is later; it does not affect `avail_utc`.
- **Fed:** statements have a time written in the document. FOMC minutes: meeting date + 21 days, 14:00 ET. Speeches: 23:59 ET (the real time is unknown).
- **Handling in the measurement:** Fed speeches have no real time, so they are not measured with the 4h window. This category is only reported as `post_24h`, counted from the start of the next day, and is always kept because it is an official source.

**Impact measures, for each item at time t = `avail_utc`, using 5m candles:**
- **post:** |log(P(t + 4h) / P(t))| / σ_4h(t). Here σ_4h(t) is the standard deviation of 4h returns, estimated from the 5m returns of the 7 days before t: σ_5m · √48.
- **pre:** the same formula over [t − 4h, t]. Used to recognize news reporting a price move that has already happened.
- **post_24h:** like post but with 24h. Reported only, not used for selection.

**Baseline to avoid "coincidence":**
- For each item, take the moments with the same day of week and the same time of day (to the minute) within ±4 weeks, excluding moments with same-category news within ±4h.
- Compute post/pre at those moments. The item's baseline is their average. This removes the effect of news landing exactly in US market hours, which are already volatile.

**Metrics for each category:**
- `impact` = mean(post of items) / mean(post of baseline).
- `pre_ratio` = mean(pre of items) / mean(pre of baseline).
- 95% CI of `impact`: bootstrap by day blocks (resampling days, 2,000 times).

**Category weighting rule (set in advance):**
- **A category is kept** when the lower CI bound of `impact` > 1, i.e., after the news, price moves significantly more than the same-time baseline.
- **Reporting news:** a category with `pre_ratio` > `impact`, i.e., the move happens more before the news than after it, is flagged as reporting. *(Claude's decision.)* A reporting category must still pass the category-keeping rule first (lower CI bound > 1). If it passes, the category is capped at 5 items for the **whole digest** (not per day), and its weight is halved (0.5 × `impact`).
- **A category with fewer than 30 items** in the calibration period: not enough data to measure. Fed/FRED categories of this kind are still kept because they are official sources; CoinDesk categories are dropped.
- **Weight** = the category's `impact` (dropped categories have weight 0).
- **Official sources are always kept**, because they are the origin of the information. Their metrics are still reported as evidence. The "always keep" categories are: fomc_decision, fomc_minutes, fed_speech_chair, fed_speech_other, us_inflation, us_labor, us_activity. *(Claude's decision.)* `fed_other` (other releases, e.g., discount rate meeting minutes) is not in the always-keep group: this category must pass the category-keeping rule like CoinDesk.
- **Testing many categories at once** (about 18 categories): additionally report Holm-adjusted p-values. The keep rule uses the unadjusted CI, but the table marks which categories remain significant after adjustment.

## 5. Daily digest

- **Input:** day D. Take the items with D − 7 days ≤ `avail_utc` < D.
- **Score of each item:** category weight × 0.5^(item age in days / 3). Newer news matters more, with a 3-day half-life.
- **Item selection:**
  - take all items in the always-keep categories (Fed, FRED), plus `fed_other` if that category passes the keep rule;
  - take CoinDesk items by score, from highest to lowest;
  - at most 8 items per CoinDesk category, at most 40 CoinDesk items in total;
  - stop when the digest reaches about 12,000 tokens, estimating 1 token ≈ 4 characters.
- **Digest layout (markdown):** ordered by time within each section.
  1. Fed decisions and speeches
  2. US economic data
  3. Crypto news
  
  Each item has its UTC date and time, source, and category.
- **Output:** `historical_data/news_digest/official/<YYYY-MM-DD>.md`, together with `<YYYY-MM-DD>.json` listing the selected items, scores, and reasons.

## 6. Code components (directory `llm_branch/filter/`)
- `items.py`: reads the three sources into one shared table (id, source, kind, avail_utc, title, text, url), applying the step A cleaning and de-duplication rules.
- `categorize.py`: the categorization rules (table in section 3) as data, so a Vietnamese version for Telegram can be added later.
- `impact.py`: measures impact and the baseline on 5m candles (`historical_data/BTCUSDT_5m_all.csv`), bootstrap CI, writes `historical_data/news_digest/impact_2024.csv` and the weights table `weights.json`.
- `digest.py`: builds the digest for one day or a range of days.
- `run_filter.ipynb`: runs the steps in order; shows the impact table by category, a sample digest, and the number of items/tokens per day.
- Tests (`test_filter.py`):
  - the digest for day D contains no item with `avail_utc ≥ D`;
  - the baseline is correctly the same time of the week;
  - with synthetic data, "impactful" and "reporting" items are correctly identified;
  - duplicate merging is correct.

## 7. Left to the implementer's discretion
- The detailed keyword list for each category.
- How to cut the FOMC minutes by section heading.
- The exact digest format.
- Edge handling: missing candles; news falling in a data gap is excluded from the measurement.

## 8. Options considered
- **(A) Rules only:** simple, but no evidence for the level of "importance".
- **(B) Impact measurement only:** has evidence, but cannot handle structural noise (opinion sections, duplicate news), and official sources have few samples.
- **(C) A small LLM for scoring:** flexible, but adding another LLM also has the look-ahead problem, and is hard to explain.
- **Chosen: A + B.** A cleans and categorizes. B measures real impact on 2024 to assign weights. Official sources are always kept.

## 9. Decisions Claude made on its own (the user to review while reading)
- **Price-reporting categories:** "pass the rule first, then cap". A category must have a lower CI bound > 1 to be kept, then at most 5 items for the whole digest, with its weight halved.
- **`fed_other` is not kept automatically.** This category must pass the keep rule like CoinDesk news.
- **Fed speeches have no real time**, so the 4h window is not measured; only the 24h window counted from the next day is reported, and they are still always kept.
- **Digest parameters:** 4h window, ±4-week baseline, 3-day half-life, at most 40 CoinDesk items (8 per category), about 12,000 tokens. These can be adjusted after viewing a sample digest, since this step does not use test data.

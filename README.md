# BTC H1 Strategy Pipeline

A real-time research system for **BTCUSDT perpetual futures** (Binance USD-M). Every hour it runs a two-model strategy:
- a **touch** model predicts whether price will move ±b within 8 hours;
- a **Direction** model uses price action and positioning data (open interest, long/short ratios, premium index) to choose the side.

Signals are tracked as **paper trades** by an executor that reproduces the backtest exactly. Results go to Telegram and Grafana.

> Research project and live **forward test**: the system never places real orders. Backtest numbers are out-of-sample (2025–2026, parameters locked on 2022–2024). The live paper record is the final test.

---

## Strategy `touch_direction_h1_v2` (`model_training/strategy_h1.py`)

| Step | Rule |
|---|---|
| Barrier | b = clip(σ₁ₕ·√8, 1%, 5%) |
| Touch model | XGBoost on 92 lean features (`modelv2.py`: windows 4/8/12/24, ZigZag 0.75%, last 5 legs, 5 pivot levels, rvol, seasonality). Predicts P(price touches +b or −b within 8 h from the next open). Time-decay weights (half-life 540 days) and temperature calibration. Passes when p_touch is in the top 20% of the previous 14 days. |
| Direction model | Blend 0.5·XGBoost + 0.5·LSTM (24-bar sequence; exported to ONNX, run with onnxruntime in the container, no torch), per seed. 3-class labels on **all** hours: no touch, +b first, −b first (8 h). 37 features: 20 directional (returns, taker flow, funding, pivots) + 17 positioning (open interest, long/short ratios, premium). Score p_up = 0.5 + 0.5·(P(up) − P(down)), the expected R of a 1:1 trade. Passes when the score is in the top 5% per side, among the touch-filtered hours of the previous 90 days (balanced long/short thresholds). |
| Entry | Limit 0.05b better than the open of the decision bar. Waits 10 min, then goes in at market. |
| Exit | TP = SL = 1b, each trade with its own levels. A bar that hits both counts as SL. Maximum hold is 9 h. |
| Portfolio | At most 5 concurrent trades (pending ones count), at least 1 h apart. Risk is 1% of equity per trade, compounded. Fees: maker 0.02% / taker 0.05%, charged in R. |

### Validation
- **Walk-forward by quarter from 2022Q1, 5-seed ensemble.**
  - The model for quarter Q trains on labels ending before Q − 2 quarters.
  - Those 2 quarters are for early stopping (first half) and calibration (second half).
- **Selection:** trading parameters are chosen on dev only (2022–2024). The score is mean and worst yearly R, averaged over neighbouring grid cells, with ≥ 150 trades per year. The config is then locked.
- **Out-of-sample 2025 → 2026-10:**
  - 376 trades, **+0.214 R/trade** after fees (2025: 0.178, 2026: 0.254), total +80.5 R, equity ×2.15;
  - seeds individually 0.194 on average (worst 0.174);
  - max drawdown 9.5 R (≈ 9.25% of equity), win rate 61.4%, 49% long;
  - about 22% of trades time out (TP 54%, SL 24%).
  - Direction is a 50/50 blend of XGBoost and LSTM (5 seeds each); touch is XGBoost.
- **Caveats:**
  - Variants differ by about the noise of grid selection.
  - At ≥ 300 trades/year this configuration is much weaker (0.03 R).
  - 2025Q3 was negative.
  - Experiment findings and rejected hypotheses are kept in the project docs; raw evidence is in `artifacts/h1_experiments/` and `artifacts/1h_strategy_v2/exp_*`.
- **Retrain every quarter.** The live bundle holds the model of the quarter containing the last training bar, plus 90 days of its own predictions (for the rolling thresholds). The worker warns when the bundle is stale.

## Architecture

```mermaid
flowchart LR
    B[Binance REST / WebSocket] --> C[collector]
    C -->|market.raw.v1| K[(Kafka)]
    K --> W[writer]
    W --> P[(PostgreSQL)]
    P --> S[strategy-h1<br/>signal + paper executor]
    S -->|signal_events, strategy_trades, outbox| P
    P --> T[telegram bot]
    P --> G[Grafana]
    P --> O[publisher] -->|signals.model.v1| K
```

| Service | Role |
|---|---|
| `collector` | REST backfill/recovery (28 days) + WebSocket candles. On 5m it collects candles, open interest, global account ratio, top-trader position ratio, top-trader **account** ratio, taker ratio and the **premium index**; funding is also collected. |
| `writer` | Validates and stores immutable events (`raw_events` → `observations`); idempotent. |
| `strategy-h1` | At each hour close: waits for the last 5m positioning row, then rebuilds features exactly as in training (see below) and writes `signal_events`. It also manages paper trades in `strategy_trades`: limit / market entry, TP/SL on 1m candles (5m when 1m is missing), 9 h timeout, and compounding equity in `strategy_state`. |
| `telegram` | Trade opened / closed / skipped messages, daily summary, health alerts, `/status`, `/last`. |
| `public-site` | Public track-record page (results in % of account, every trade incl. losses, hourly signal log with a SHA-256 hash chain). Writes `artifacts/public/` and, if configured, pushes it to a GitHub repo served by GitHub Pages / Vercel / Cloudflare Pages; the commit history is a public timestamp record. |
| `grafana` | Pipeline health, hourly probabilities, open trades, closed trades, paper equity, cumulative R. |

### Live = backtest (verified)
- **Features:**
  - 1h candles are aggregated from 5m candles with the same function used in training (`strategy_h1.aggregate_1h`), over 200 days of history (≥ 180 days gives identical features).
  - The positioning table is rebuilt from REST rows with the same function that rebuilds the training table from data.binance.vision (`positioning_data.align`). That rebuild matches the training table exactly on every model column.
  - Live probabilities match walk-forward probabilities to within 1e-6. This is checked with the pinned Docker library versions in `historical_tests/test_strategy_live.py`.
- **Time convention of positioning data** (verified against klines): from 2024-03-04 a metric row stamped T describes [T, T+5m) and is known at T+5m. REST timestamps are assumed to equal data.binance.vision `create_time` (`POSITIONING_TS_SHIFT_MS=0`). Verify this with `python -m pipeline check-positioning`.
- **Thresholds:** live thresholds use the bundle's stored prediction history plus the hourly predictions already written to `signal_events` (same `bundle_id`). This makes them identical to walk-forward.
- **Executor:** `pipeline/strategy_exec.py`, replayed over the walk-forward signals on 5m candles, reproduces `strategy_h1.simulate` + `select_trades` trade by trade (limit and market modes, |ΔR| < 1e-13).
  - Live default `STRATEGY_FILL_BARS=1m` fills and tracks on 1m candles after the decision, which is more realistic.
  - The difference from the backtest reference price is stored per trade as `slippage_r`.

## Quick start

```bash
# 1. History + model (on the host)
python collect_historical.py --timeframes 5m 1h
python collect_positioning.py                    # data.binance.vision metrics + premium -> BTCUSDT_positioning_5m.csv
jupyter lab model_training/train_strategy_h1.ipynb   # writes artifacts/1h_strategy_v2/models_final.zip (rerun each quarter; pickle-free bundle, `python model_training/convert_bundle.py` converts an old .joblib)

# 2. Configuration
cp .env.example .env                             # set POSTGRES_PASSWORD, TELEGRAM_BOT_TOKEN
docker compose run --rm telegram python -m pipeline telegram-setup   # prints your TELEGRAM_CHAT_ID

# 3. Run
docker compose up -d --build
docker compose run --rm cli                      # pipeline status (incl. paper trades and equity)
docker compose run --rm cli python -m pipeline check-positioning   # after ~2 days of collection
```

Grafana: http://localhost:3000 · Kafka UI: http://localhost:8080

The model bundle is stored in a portable format: XGBoost JSON with the config as a dict. It loads with any XGBoost 3.x and scikit-learn version, so the container does not need the training environment's exact library versions.

## Tests

```bash
python -m unittest historical_tests.test_strategy_live historical_tests.test_telegram \
    historical_tests.test_new_sources historical_tests.test_validation historical_tests.test_timeframes
# The live-pipeline test needs TEST_DATABASE_URL (an empty PostgreSQL database) + historical_data:
# it writes 28 days of REST-shaped events through the real validation/storage path, runs the worker hour by hour,
# and checks probabilities against the bundle history, signals against walk-forward and every paper trade against
# an independent replay. Needs artifacts/1h_strategy_v2 from the training notebook.
python -m unittest historical_tests.test_build_windows     # also needs TEST_DATABASE_URL
```

Notes for deployment:
- The writer only builds `feature_sets` for the last `FEATURE_SETS_DAYS` days (default 3); set `BUILD_FEATURE_SETS=0` to turn them off (the H1 worker reads `observations` directly).
- Containers run as a non-root user (UID/GID 1000, `--build-arg APP_UID=...`). On Linux, `./artifacts` must be writable by it: `sudo chown -R 1000:1000 artifacts` once.
- The assistant ignores `X-Forwarded-For` unless `ASSISTANT_TRUSTED_PROXIES` is set (1 behind Tailscale Funnel / one reverse proxy).

## Project structure

```
pipeline/              collector, writer, publisher, strategy_live (H1 worker), strategy_exec (paper executor), telegram bot, public site
model_training/        strategy_h1.py + train_strategy_h1.ipynb - touch + Direction strategy (production: train, select, bundle, live)
                       modelv2.py                               - candles, labels, touch features
                       positioning_data.py                      - positioning table (training and live)
artifacts/             1h_strategy_v2/ (live bundle + backtest), h1_experiments/ (evidence), news/
collect_historical.py  klines + funding from Binance REST
collect_positioning.py open interest / long-short ratios / premium index from data.binance.vision
historical_tests/      unit and integration tests
sql/schema.sql         database schema
monitoring/            Grafana provisioning and dashboard
```

## Disclaimer

Research and education only. The system does not place orders, and nothing here is investment advice.

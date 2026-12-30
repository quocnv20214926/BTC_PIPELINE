# Developing and Evaluating a Real-Time Bitcoin Trading Decision-Support System Using Local AI Models and Large Language Models

Graduation thesis project. The repository contains the full system, from data collection to evaluation. It is a **decision-support** system for **BTCUSDT perpetual futures** (Binance USD-M): it produces and explains trading signals and tracks them as paper trades; it never places real orders.

| Thesis component | Where it lives |
|---|---|
| **Local AI models** (run on the user's own machine, no cloud inference) | Two-model strategy: a **touch** model (XGBoost) and a **Direction** model (XGBoost + LSTM, exported to ONNX); `model_training/`, `pipeline/strategy_live.py` |
| **Real-time system** | Binance → Kafka → PostgreSQL → hourly signal worker + paper executor → Telegram, Grafana, public track-record page; `pipeline/`, `compose.yaml` |
| **Large Language Models** | Web assistant that explains each signal and answers questions about results, with a number checker and a no-LLM template mode (`assistant/`); experimental LLM branches for 7-day market-regime prediction and news filtering (`llm_branch/`) |
| **Evaluation** | Leak-free walk-forward validation, locked selection on dev, baselines with block bootstrap, live = backtest checks (`model_training/exp_*.py`, `historical_tests/`) |

Every hour the system runs a two-model strategy:

- a **touch** model predicts whether price will move ±b within the next 8 hours;
- a **Direction** model uses price action and positioning data (open interest, long/short ratios, premium index) to choose the side.

Signals are tracked as **paper trades** by an executor that reproduces the backtest exactly. Results go to Telegram, Grafana, a public track-record page and a web assistant.

> Research project and live **forward test**: the system never places real orders. Backtest numbers cover 2025 → 2026-10; trading parameters were locked on 2022–2024 (see "Honest reading of the results" for what that does and does not guarantee). The live paper record is the final test.

---

## Strategy `touch_direction_h1_v2` (`model_training/strategy_h1.py`)

| Step | Rule |
|---|---|
| Barrier b | b = clip(σ₁ₕ·√8, 1%, 5%) |
| Touch model | XGBoost on 92 features (`modelv2.py`: windows 4/8/12/24, ZigZag 0.75%, last 5 legs, 5 pivot levels, rvol, seasonality). Predicts P(price touches +b or −b within 8 h from the next open). Time-decay weights (half-life 540 days) and temperature calibration. Passes when p_touch is in the **top 20%** of the previous 14 days. |
| Direction model | Blend of 0.5·XGBoost + 0.5·LSTM (24-bar sequence; exported to ONNX and run with onnxruntime in the container, no torch), per seed. 3-class labels on **all** hours: no touch, +b first, −b first (8 h). 37 features: 20 directional (returns, taker flow, funding, pivots) + 17 positioning (open interest, long/short ratios, premium). Score p_up = 0.5 + 0.5·(P(up) − P(down)). Passes when the score is in the top 5% per side (10% total, balanced long/short) among the touch-filtered hours of the previous 90 days. |
| Entry | Limit order 0.05b better than the open of the decision bar. Waits 10 minutes, then enters at market. |
| Exit | TP = SL = 1b, each trade with its own levels. A bar that hits both counts as SL. Maximum hold is 8 h, the horizon of the labels. |
| Portfolio | At most 5 concurrent trades (pending ones count), at least 1 h apart. Risk is 1% of equity per trade, compounded. Fees: maker 0.02% / taker 0.05%, charged in R. |

### Validation

- **Walk-forward by quarter from 2022Q1, 5-seed ensemble.** The model for quarter Q trains on labels ending before Q − 2 quarters; those 2 quarters are used for early stopping (first half) and calibration (second half).
- **Selection:** trading parameters are chosen on dev only (2022–2024). The score is the mean and worst yearly R, averaged over neighbouring grid cells, with ≥ 150 trades per year. The configuration is then **locked**.
- **Validation period 2025 → 2026-10-08** (walk-forward; labelled `test` in the result files; the model blend was selected on it, so it is *not* a clean one-shot estimate):
  - 380 trades, **+0.207 R/trade** after fees (2025: 0.185, 2026: 0.232), total +78.6 R, equity ×2.11;
  - seeds individually average 0.189 (worst 0.171);
  - max drawdown 9.5 R (≈ 9.25% of equity), win rate 61.1%, 50% long;
  - about 25% of trades time out (TP 52%, SL 23%).
- **Caveats:** variants differ by about the noise of the grid selection; with ≥ 300 trades/year the result per trade is lower (0.163 R, 682 trades to 2026-11-04); 2025Q3 was negative.

#### Honest reading of the results (known limitations)

1. **Three roles of the data.** *Dev* (2022–2024) selects the trading parameters. *Validation* (2025 → 2026-10-08, labelled `test` in code and result files) selects the direction blend: of 12 blends, `raw | XGB 0.50 + LSTM 0.50` has the highest five-seed mean (0.189) and best worst seed (0.171) there, giving **+0.207 R/trade** (380 trades). The blend ranked first on dev, `z | XGB + LSTM + TabM (1/3)`, is level with it on dev and gives +0.170 (395 trades) on validation; all 12 blends are positive there (+0.149 to +0.207). Validation results may therefore be optimistic. *Test* (2026-10-08 → 2026-12-16, `backtest_recent.py`) gives **+0.078 R/trade** after fees and funding over 66 trades: positive, but too few trades to confirm an edge. It did not select the models, thresholds or entry rules; a few rejected variants were also evaluated on it, and the holding limit was set equal to the label horizon (8 h) on 2026-12-29. Live paper trading is the only evaluation of the complete final configuration on new data.
2. **Statistical power is low.** With ~380 trades the standard error of R/trade is about 0.05, so differences below ~0.1 R are within noise. The advantage over momentum and Logistic Regression is not statistically significant (the 95% bootstrap interval contains 0). The claim of this project is the *procedure* (leak-free walk-forward, locked selection, baselines, live = backtest), not a proven profitable model.
3. **Long/short balance holds on average, not within a regime.** Over the validation period 51.6% of the 432 signals are long, but by month the split is almost always one-sided (e.g. 2025-03…05 and 2026-03/04 ≈ 100% long; 2025-01/02/08/11 and 2026-06 ≈ 100% short); in 46 of 82 rolling 44-day windows one side has ≥ 80% of the trades. The thresholds are per-side quantiles of the *previous* 90 days, so they balance the lagged distribution, not the current regime: the direction score behaves like a momentum signal (consistent with the baseline table above), and the share of touch-passed hours with p_up > 0.5 swings between 9% and 92% month to month. The recent live window (Oct–Nov 2026: 40 short / 2 long, −6.7 R) is a one-sided stretch of this kind, not a malfunction.
4. **Frozen vs. walk-forward.** `artifacts/1h_strategy_v2/test_frozen` (one model trained before 2025 and never retrained) gives 366 trades, +0.199 R/trade, +72.8 R; the walk-forward run (quarterly retraining, the procedure used live) gives 380 trades, +0.207, +78.6 R. Both are valid and measure different things; the walk-forward figure is the headline because it matches the live procedure.
5. **`cusum_compare` arm A.** In `fast` mode the direction blend is disabled (XGB only), so its validation result (393 trades, +0.197) is *not* the production figure; only `full` mode reproduces production (`check_reproduction`).
6. **Costs not modelled.** Fees are included (maker 0.02% / taker 0.05%); slippage beyond the 1m-bar fill assumption and funding payments are not. About 70% of the trades are maker fills, so limit-order fill realism is the most important open assumption.
- **Retrain every quarter.** The live bundle holds the model of the quarter containing the last training bar, plus 90 days of its own predictions (for the rolling thresholds). The worker warns when the bundle is stale.

### Baseline comparison (Chapter 4, `model_training/exp_baselines.py`)

Same executor and same touch 20% / direction 10% gates; only the direction score is replaced by a simple rule (mode A: the ML touch model is kept).

| Group | Dev R/trade | Validation R/trade | Validation total R | Validation max DD (R) |
|---|---|---|---|---|
| **ML (strategy)** | 0.200 | 0.207 | 78.6 | 9.5 |
| Random side (real signal hours, 100 seeds) | −0.059 | −0.066 | −25.3 | 36.2 |
| Momentum `ret_12` | 0.157 | 0.128 | 47.0 | 30.0 |
| Mean-reversion `−close_loc` | −0.106 | −0.087 | −28.1 | 31.0 |
| Positioning `−acct_ls_z7d` | 0.087 | 0.029 | 8.9 | 25.2 |
| Logistic Regression (walk-forward) | 0.115 | 0.117 | 44.8 | 14.6 |
| Buy & Hold BTC (validation period) | | equity ×0.88, DD 53.9% | | |

ML clearly beats random, mean-reversion and positioning rules. Against momentum and Logistic Regression the difference favours ML, but the 95% block-bootstrap confidence interval (7-day blocks) still contains 0. Details: `artifacts/1h_strategy_v2/exp_baselines/`.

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
    P --> A[assistant<br/>web assistant]
    P --> O[publisher] -->|signals.model.v1| K
```

| Service | Role |
|---|---|
| `collector` | REST backfill/recovery (28 days) + WebSocket candles. On 5m it collects candles, open interest, global account ratio, top-trader position ratio, top-trader **account** ratio, taker ratio and the **premium index**; funding is also collected. |
| `writer` | Validates and stores immutable events (`raw_events` → `observations`); idempotent. Builds `feature_sets` only for the last `FEATURE_SETS_DAYS` days. |
| `strategy-h1` | At each hour close: waits for the last 5m positioning row, rebuilds features exactly as in training and writes `signal_events`. It also manages paper trades in `strategy_trades`: limit / market entry, TP/SL on 1m candles (5m when 1m is missing), 9 h timeout, and compounding equity in `strategy_state`. |
| `telegram` | Trade opened / closed / skipped messages, daily summary, health alerts, `/status`, `/last`. |
| `assistant` | Web assistant (FastAPI, port 8001, localhost only, read-only API): explains signals, draws charts, checks the numbers it quotes. It uses OpenAI `gpt-5.6-luna`. Without `OPENAI_API_KEY` it runs in template mode and makes no LLM calls. |
| `public-site` | Public track-record page (results in % of account, every trade including losses, hourly signal log with a SHA-256 hash chain). Writes `artifacts/public/` and, if configured, pushes it to a GitHub repo served by GitHub Pages / Vercel / Cloudflare Pages; the commit history is a public timestamp record. |
| `grafana` | Pipeline health, hourly probabilities, open trades, closed trades, paper equity, cumulative R. |

### Live = backtest (verified)

- **Features:** 1h candles are aggregated from 5m candles with the same function used in training (`strategy_h1.aggregate_1h`) over 200 days of history (≥ 180 days gives identical features). The positioning table is rebuilt from REST rows with the same function that rebuilds the training table from data.binance.vision (`positioning_data.align`); it matches the training table on every model column.
- **Probabilities:** live probabilities match walk-forward probabilities to within 1e-6, checked with the pinned Docker library versions in `historical_tests/test_strategy_live.py`.
- **Time convention of positioning data** (verified against klines): from 2024-03-04 a metric row stamped T describes [T, T+5m) and is known at T+5m. REST timestamps are assumed to equal data.binance.vision `create_time` (`POSITIONING_TS_SHIFT_MS=0`); verify with `python -m pipeline check-positioning`.
- **Thresholds:** live thresholds use the bundle's stored prediction history plus the hourly predictions already written to `signal_events` (same `bundle_id`), which makes them identical to walk-forward.
- **Executor:** `pipeline/strategy_exec.py`, replayed over the walk-forward signals on 5m candles, reproduces `strategy_h1.simulate` + `select_trades` trade by trade (limit and market modes, |ΔR| < 1e-13). The live default `STRATEGY_FILL_BARS=1m` fills and tracks on 1m candles after the decision, which is more realistic; the difference from the backtest reference price is stored per trade as `slippage_r`.

## Quick start

```bash
# 1. History + model (on the host)
python collect_historical.py                     # 5m klines + funding (strategy_h1 aggregates 1h from 5m)
python collect_positioning.py                    # data.binance.vision metrics + premium -> BTCUSDT_positioning_5m.csv
jupyter lab model_training/train_strategy_h1.ipynb   # writes artifacts/1h_strategy_v2/models_final.zip (rerun each quarter)
python model_training/convert_bundle.py          # only if you still have an old .joblib bundle: converts it to the pickle-free zip

# 2. Configuration
cp .env.example .env                             # set POSTGRES_PASSWORD, TELEGRAM_BOT_TOKEN (and OPENAI_API_KEY for the LLM assistant)
docker compose run --rm telegram python -m pipeline telegram-setup   # prints your TELEGRAM_CHAT_ID

# 3. Run
docker compose up -d --build
docker compose run --rm cli                      # pipeline status (incl. paper trades and equity)
docker compose run --rm cli python -m pipeline check-positioning   # after ~2 days of collection
```

Grafana: http://localhost:3000 · Kafka UI: http://localhost:8080 · Assistant: http://localhost:8001

The model bundle (`models_final.zip`) is stored in a portable, pickle-free format: XGBoost JSON + ONNX + the config as a dict. It loads with any XGBoost 3.x and scikit-learn version, so the container does not need the training environment's exact library versions. An old `.joblib` bundle is still read through `resolve_bundle` (with a warning).

## Re-running the experiments

All experiments read the fold cache in `artifacts/1h_strategy_v2/folds/` (produced by the training notebook) and write their results to `artifacts/1h_strategy_v2/exp_*/`. Run them from the project root:

```bash
python model_training/exp_baselines.py   # Chapter 4 baselines (random, momentum, mean-reversion, flow, LR, buy & hold)
python model_training/exp_dir_top.py     # raise the direction gate from 10% to 15% / 20%
python model_training/exp_dir_union.py   # union with direction-only signals
python model_training/exp_gate_union.py  # union with the direction -> touch gate order
python model_training/backtest_recent.py # backtest on the most recent period
```

Common rules: select on dev (2022–2024), lock, then look at validation (called `test` in these experiments) once; 5-seed ensemble and report the worst seed; TP:SL stays 1:1. Findings and rejected hypotheses are kept in the project docs; raw evidence is in `artifacts/h1_experiments/` and `artifacts/1h_strategy_v2/exp_*`.

## Tests

```bash
python -m unittest historical_tests.test_strategy_live historical_tests.test_telegram \
    historical_tests.test_new_sources historical_tests.test_validation historical_tests.test_timeframes
python -m unittest historical_tests.test_build_windows historical_tests.test_bundle_io
python -m unittest historical_tests.test_assistant_server historical_tests.test_explain
```

`test_strategy_live` and `test_build_windows` need `TEST_DATABASE_URL` (an empty PostgreSQL database) and `historical_data`. The live test writes 28 days of REST-shaped events through the real validation/storage path, runs the worker hour by hour, and checks probabilities against the bundle history, signals against walk-forward, and every paper trade against an independent replay. It needs `artifacts/1h_strategy_v2` from the training notebook.

## Deployment notes

- `BUILD_FEATURE_SETS` defaults to `0` because the H1 worker reads `observations` directly; set `BUILD_FEATURE_SETS=1` (with `FEATURE_SETS_DAYS=3`) only if downstream consumers need `feature_sets`.
- Containers run as a non-root user (UID/GID 1000, `--build-arg APP_UID=...`). On Linux, `./artifacts` must be writable by it: run `sudo chown -R 1000:1000 artifacts` once.
- The assistant ignores `X-Forwarded-For` unless `ASSISTANT_TRUSTED_PROXIES` is set (1 behind Tailscale Funnel or one reverse proxy).
- Database dumps (`*.dump`, `*.sql.gz`), `.env` and the fold cache are not committed to git.

## Project structure

```
pipeline/              collector, writer, publisher, strategy_live (H1 worker), strategy_exec (paper executor), telegram bot, public site
assistant/             web assistant (agent, tools, number checker, charts, web UI, knowledge base)
llm_branch/            experimental LLM branch: 7-day market-regime prediction (evaluate.py compares against the B0 baselines)
model_training/        strategy_h1.py + train_strategy_h1.ipynb - touch + Direction strategy (train, select, bundle, live)
                       modelv2.py            - candles, labels, touch features
                       positioning_data.py   - positioning table (training and live)
                       nn_models.py          - LSTM / neural models, ONNX export
                       bundle_io.py          - pickle-free bundle read/write
                       exp_*.py              - experiments (baselines, direction gate, signal unions, TP/SL, ...)
artifacts/             1h_strategy_v2/ (live bundle + backtest + exp_*), h1_experiments/ (evidence), news/
collect_historical.py  klines + funding from Binance REST
collect_positioning.py open interest / long-short ratios / premium index from data.binance.vision
historical_tests/      unit and integration tests
sql/schema.sql         database schema
monitoring/            Grafana provisioning and dashboard
```

## Disclaimer

For research and education only. The system does not place orders, and nothing here is investment advice.

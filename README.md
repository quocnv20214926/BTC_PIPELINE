# Real-time Bitcoin trading decision support with local AI models and an LLM assistant

Graduation thesis project. Every hour the system collects **BTCUSDT perpetual futures** data from Binance, two local models decide whether there is a long or short signal, the signal is followed as a **paper trade**, and an LLM assistant explains the results. It never places real orders.

```mermaid
flowchart LR
    B[Binance REST / WebSocket] --> C[collector] --> K[(Kafka)] --> W[writer] --> P[(PostgreSQL)]
    P <--> S[strategy-h1<br/>signals + paper trades]
    P --> T[Telegram bot]
    P --> G[Grafana]
    P --> A[LLM assistant]
    P --> O[public results page]
```

## Folders

| Folder | Content |
|---|---|
| [`data_collection/`](data_collection) | Downloads the history used for training |
| [`model_training/`](model_training) | The strategy: features, labels, training, backtest, live bundle |
| [`experiments/`](experiments) | Every experiment reported in the thesis, including the rejected ones |
| [`pipeline/`](pipeline) | The live system: collection, storage, hourly signals, paper trades, Telegram, public page |
| [`assistant/`](assistant) | The LLM assistant and its web page |
| [`assistant_eval/`](assistant_eval) | Evaluation of the assistant and its guards |
| [`llm_branch/`](llm_branch) | Experiment: a 7-day outlook from news by an LLM (not used live) |
| [`system_eval/`](system_eval) | Measurements of the running system: latency, order fills, live = offline |
| [`tests/`](tests) | Automated tests |
| [`sql/`](sql), [`monitoring/`](monitoring) | Database schema, Grafana dashboards |
| [`artifacts/`](artifacts) | The live model bundle and the saved results |

## The strategy in short

| Step | Rule |
|---|---|
| Barrier b | b = σ of 1h returns · √8, kept between 1% and 5% |
| Touch model | XGBoost, 92 features: will the price move ±b within 8 hours? Must be in the top 20% of the last 14 days |
| Direction model | 50% XGBoost + 50% LSTM, 37 features: up or down? Must be in the top 5% of its side over the last 90 days |
| Entry | Limit order 0.05·b better than the open; after 10 minutes, market order |
| Exit | Take profit = stop loss = 1b; closed after 8 hours at the latest |
| Portfolio | At most 5 trades, 1% of equity at risk per trade. Loss at the stop = 1 R |

## Results

| Period | Role | Trades | R per trade | Total R |
|---|---|---|---|---|
| 2022–2024 | Development: chooses the trading parameters | 575 | +0.200 | +115.2 |
| 2025 → 8 Oct 2026 | Validation: chooses the direction blend (named `test` in code and files) | 380 | +0.207 | +78.6 |
| 8 Oct → 16 Dec 2026 | Test: live bundle on later data | 66 | +0.076 | +5.0 |

Results are after trading fees. All model predictions are walk-forward: each quarter is predicted by models trained on earlier data only.

- The validation figure may be optimistic, because the direction blend was chosen on it.
- The test period has too few trades to confirm an edge.
- The advantage over a momentum rule and logistic regression is not statistically significant.

## Run

Python 3.12, from the project root. Every command in the folder READMEs also starts from here.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests            # tests; those that need a database or the history are skipped
python experiments/demo_replay.py               # offline demo of one traded and one rejected hour
```

Live system (Docker):

```bash
cp .env.example .env                            # set POSTGRES_PASSWORD; Telegram and OpenAI keys are optional
docker compose up -d --build
docker compose run --rm cli                     # status of the pipeline
```

Assistant: http://localhost:8001 · Grafana: http://localhost:3000 · Kafka UI: http://localhost:8080

Training again from the raw data:

```bash
python data_collection/collect_historical.py
python data_collection/collect_positioning.py
jupyter lab model_training/train_strategy_h1.ipynb
```

For research and education only; nothing here is investment advice.

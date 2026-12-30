# Pipeline

The live system. Each file runs as one service of `compose.yaml` through `python -m pipeline <command>`.

| File | Command | Purpose |
|---|---|---|
| `collector.py` | `collect` | Candles by WebSocket; open interest, ratios, premium and funding by REST; fills gaps after a restart |
| `kafka_io.py` | `init` | Kafka topics and sender |
| `workers.py` | `write`, `publish` | Kafka → PostgreSQL; signals → Kafka |
| `core.py`, `storage.py` | | Message format and validation; database access |
| `strategy_live.py` | `strategy-h1` | Each hour: same features as in training → models → thresholds → signal; then follows the paper trades |
| `strategy_exec.py` | | Paper trade rules (entry, take profit, stop loss, 8-hour limit), same as in the backtest |
| `realistic_exec.py` | | Optional (`STRATEGY_REALISTIC_EXEC=1`): fills from the real order book, real funding payments |
| `telegram_bot.py` | `telegram` | Messages for opened, closed and skipped trades; `/status`, `/last` |
| `public_site.py` | `public-site` | Public results page with a hash chain of all signals |

```bash
docker compose up -d --build
docker compose run --rm cli                                        # status
docker compose run --rm cli python -m pipeline check-positioning   # live timestamps against the training data
```

Settings are explained in `.env.example`. Without `OPENAI_API_KEY` the assistant answers from templates; without a Telegram token no messages are sent.

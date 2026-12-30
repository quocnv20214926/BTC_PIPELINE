# Data collection

Downloads the history used for training. The live system does not need these scripts: it collects its own data (`pipeline/`).

| File | Output in `historical_data/` |
|---|---|
| `collect_historical.py` | 5-minute candles and funding rates from the Binance REST API |
| `collect_positioning.py` | Open interest, long/short ratios and premium index from data.binance.vision, aligned to the 5-minute candles |
| `collect_symbol.py` | The same inputs for another contract (default ETHUSDT), used by `experiments/exp_generalize.py` |

```bash
python data_collection/collect_historical.py
python data_collection/collect_positioning.py
```

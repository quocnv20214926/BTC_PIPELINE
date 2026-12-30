# Artifacts

The live model bundle and the saved results cited in the thesis. Git ignores this folder except this file.

| Path | Content |
|---|---|
| `1h_strategy_v2/models_final.zip` | Live bundle: five XGBoost and five LSTM (ONNX) seeds, 90 days of predictions |
| `1h_strategy_v2/config_locked.json` | Locked trading parameters |
| `1h_strategy_v2/{dev,test_walkforward,test_frozen}/` | Trades and summaries: development; validation, retrained each quarter; validation with one fixed model |
| `1h_strategy_v2/walkforward_signals.csv`, `backtest_trades.csv` | Hourly predictions and trades of the validation period |
| `1h_strategy_v2/recent/` | Test period, 8 Oct – 16 Dec 2026 |
| `1h_strategy_v2/exp_*/`, `compare_models/` | Results of `experiments/` |
| `ethusdt_h1_v2/` | The locked strategy on ETHUSDT |
| `cusum_compare/` | Hourly against CUSUM samples |
| `assistant_eval/` | `r1`: benchmark with hand grades; `g1`: guards on and off |
| `latency_audit/`, `e2e_signal_path/` | Measurements of the live system |

Not included because of their size: the raw history (`historical_data/`, downloaded by `data_collection/`) and the trained folds (`1h_strategy_v2/folds/`, made by `model_training/train_strategy_h1.ipynb`). The experiments need both.

# Model training

The strategy itself: features, labels, models, backtest and the bundle used live. `pipeline/` imports these files, so training and live use the same code.

| File | Purpose |
|---|---|
| `strategy_h1.py` | Labels, direction features, walk-forward training, thresholds, trade simulation, grid search, bundle export |
| `modelv2.py` | Candles, touch labels and the 92 touch features |
| `positioning_data.py` | Open interest, long/short ratios and premium index on the 5-minute grid |
| `nn_models.py` | LSTM and TabM networks, ONNX export |
| `bundle_io.py` | Reads and writes the live bundle (a zip without pickle files) |
| `train_strategy_h1.ipynb` | Full training: development → lock the parameters → validation → live bundle |
| `retrain_quarter.py` | New bundle for a new quarter, with the locked parameters |
| `refresh_bundle.py` | Adds the newest predictions to the bundle, without training |
| `backtest_recent.py` | Backtest of the live bundle on data after its walk-forward period |

```bash
jupyter lab model_training/train_strategy_h1.ipynb
python model_training/backtest_recent.py --start 2026-10-08T11:00
```

Each quarter is trained on labels that end two quarters earlier; those two quarters are used for early stopping and calibration. Trained folds are cached in `artifacts/1h_strategy_v2/folds/`.

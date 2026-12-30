# Hourly samples against CUSUM samples

Does the same model with the same procedure work better when samples come from a CUSUM filter instead of every hour?

| Arm | Samples | Label |
|---|---|---|
| **A** `A_time_h1` | every hour (the strategy in use) | ±b within 8 hourly candles |
| **B** `B_cusum_event_h1` | only hours with a CUSUM event (about 64%) | as in A |
| **C** `C_cusum_bar` | every CUSUM bar (about 24 a day) | ±b within the next 8 bars |

A → B changes only which samples are used; B → C changes only the bar. Models, seeds, folds, parameter grid, fees and trade rules are the same in all arms.

| File | Purpose |
|---|---|
| `cusum.py` | CUSUM filter and bars. The threshold is calibrated to 24 bars a day on prices before 2021-07, before any evaluation period |
| `experiment.py` | Builds the arms, trains, locks each arm on development and compares them |
| `run_compare.ipynb` | Runs the comparison. `MODE = "full"` is the reported result; `"fast"` leaves out the LSTM |
| `rerun_trading.py` | Trading results again from the saved predictions, without training |

```bash
jupyter lab experiments/cusum/run_compare.ipynb
python experiments/cusum/rerun_trading.py
```

**Decision rule, fixed before the run:** an arm is better than A only if the five-seed mean and the worst seed of R per trade both rise. Arm A must also reproduce the strategy's own results (`experiment.check_reproduction`). AUC is not comparable between arms, because each arm has its own samples.

Results: `artifacts/cusum_compare/<arm>/<mode>/`.

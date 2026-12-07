# Labeling comparison: H1 candles (production) vs CUSUM

Question: with the **same model and the same procedure** as the `touch_direction_h1_v2` strategy, is it better to change the sampling / labeling
from H1 candles to CUSUM (CUSUM filter → CUSUM bar → predict the next K bars)?

This directory does not modify any file in `model_training/` or `pipeline/`. Every training step, threshold, parameter selection and trade
simulation calls the exact production functions in `model_training/strategy_h1.py`. The only changes are the input data and
4 small hook points (`experiment.arm_patches`), which are tested in `test_cusum.py`.

## Three arms

| Arm | Samples | Features | Label (3 classes: no touch / touch +b first / touch −b first) | Max holding time |
|---|---|---|---|---|
| **A_time_h1** (reference; = production only in `full` mode, XGB-only in `fast` mode) | every hour (24 / day) | on H1 candles | ±b within 8 H1 candles | 9h |
| **B_cusum_event_h1** | only hours with a CUSUM event (~64% of hours, ~16.6 / day) | on H1 candles (as in A) | as in A (8h) | 9h |
| **C_cusum_bar** | every CUSUM bar (~24 / day) | same code, computed on CUSUM bars | ±b within the next K = 8 CUSUM bars | until the end of bar K+1 |

- **A → B** only changes *which samples are taken* (the López de Prado CUSUM filter).
- **B → C** changes the *bar unit*: features, labels and holding time are counted in CUSUM bars.
- **C versus A** is the main question. B shows whether the difference (if any) comes from the filter or from the bar clock.

b in all three arms uses the production formula: b = clip(σ · √H, 1%, 5%). σ is the 168-bar EWM of bar returns, H = 8.
A and B compute σ on 1h candles, C computes it on CUSUM bars.

## CUSUM (`cusum.py`)

- **Filter:** symmetric CUSUM per AFML snippet 2.4 (`getTEvents`), applied to the log close of 5m candles.
  - s⁺ = max(0, s⁺ + r), s⁻ = min(0, s⁻ + r).
  - When a threshold is crossed, an event is recorded and the side that just crossed is reset.
- **Dynamic threshold, using only the past:** h_i = h_mult · √12 · σ5_(i−1), where σ5 is the 1-week EWM of 5m returns.
  - Returns across data gaps are not computed.
  - After a gap, the accumulators are reset.
- **CUSUM bar:** merges the 5m candles between two consecutive events into one bar (OHLCV, taker, trades).
  - The bar closes exactly when the 5m candle with the event closes.
  - Convention `timestamp = close time − 60 minutes`, so that every "timestamp + 60′ = decision time" computation in the production code
    (funding, positioning table, trade simulation) is correct without modifying the code.
- **No CUSUM parameter is chosen using trading results:**
  - h_mult is calibrated automatically to get **24 bars/day** (the same density as H1) on data **before 2021-07-01**. This cutoff lies
    before the validation of the first dev fold (2022Q1), and the calibration uses only prices, not labels. Current result:
    h_mult 0.891, mean bar exactly 60 minutes.
  - K = round(8h / mean duration of a bar) = **8**. So K bars last 8h on average, like the H1 label.
- **Density by year** (bars / day): 2021: 23.8 · 2022: 22.0 · 2023: 20.7 · 2024: 24.7 · 2025: 24.6 · 2026: 24.2.
  `cs.bar_report` prints the full table.

## What is kept identical across arms

- Data and periods: dev is quarterly walk-forward 2022Q1–2024Q4, test is 2025Q1 → end of data.
- Fold split: train on labels ending before Q − 2 quarters; 2 validation quarters, the first half for early stopping, the second half for calibration.
- Model and hyperparameters: touch XGBoost (time weighting, temperature scaling); 3-class Direction, an ensemble of 0.5 XGBoost +
  0.5 LSTM. Config read directly from `artifacts/1h_strategy_v2/config_locked.json`.
- The same 5 seeds.
- Rolling threshold windows are measured in **days**: touch 14 days, Direction 90 days. The minimum window size scales with the sample density
  of each arm, always 50% of the expected number of samples.
- The trading parameter grid, the selection score (0.5 × yearly mean + 0.5 × worst year, region score) and the minimum trades/year.
- As in production: parameters are selected on the dev forecasts of the Direction XGBoost, then evaluated with the ensemble Direction.
- Fees, entry rule (limit pulled back 0.05b, wait 10′), TP = SL = 1b, at most 5 trades, ≥ 1 **hour** apart, 1% risk/trade.
- The simulator of C is a copy of production's `_simulate`, differing only in the holding time of each trade. A test proves it
  gives **trade-for-trade identical** results to production when the holding time is fixed.

## Evaluation criteria (set before running)

All comparisons use **test** with the config **locked on dev**. Test is not looked at when choosing any parameter.

1. **Primary** (the rule used for every hypothesis in the project): at the ≥ 150 trades/year selection level, arm X is **better than A** if
   the **mean R/trade over 5 seeds rises AND the worst seed rises**. If both fall, X is **worse**. All other cases
   are inconclusive. A narrower seed range is a plus but not required.
2. **Secondary, to assess robustness:**
   - The same comparison at the ≥ 300 trades/year level.
   - **Paired bootstrap by calendar day**: 20-day blocks, both arms draw the same days, so the shared market regime is preserved. Report the 95% CI and P(difference > 0) of the ensemble R/trade and the seed mean.
   - Per year and per quarter, DD, number of negative quarters, LONG share.
3. **For diagnostics only, not for conclusions:**
   - AUC: each arm is measured on its own sample set, so they cannot be compared directly.
   - The R/trade curve by trades/year on test (`grid_test_reference.csv`).
   - Applying A's locked parameter cell exactly to B and C (`eval_with_cell`).
   - Correlation of daily PnL between arms.
4. **Framework check:** arm A reruns the entire production procedure from scratch. The locked cell and the test result must match
   `artifacts/1h_strategy_v2` (`ex.check_reproduction`). If they do not match, do not read the comparison results any further.

## How to run (on the Windows machine, from the BTC_PIPELINE root directory)

```bash
python -m unittest cusum_compare.test_cusum -v       # about 5 seconds, no training
jupyter lab cusum_compare/run_compare.ipynb
```

- **`MODE = "fast"`:** Direction uses XGBoost only. Best run first as a check (much faster, no GPU needed).
- **`MODE = "full"`:** Direction ensembles XGBoost + LSTM as in production. This is the result used for conclusions.
- **Cache:** arm A copies the production fold cache, so it almost never needs retraining. B and C train from scratch; every fold is
  cached at `artifacts/cusum_compare/<arm>/folds`, and rerunning resumes where it left off.
- **Results** are in `artifacts/cusum_compare/<arm>/<mode>/`:

| File | Contents |
|---|---|
| `config_locked_<level>.json` | locked config |
| `grid_dev_<level>.csv`, `nested_<level>.csv` | dev grid and nested-selection check by year |
| `seeds_dev_<level>.csv`, `seeds_test_<level>.csv` | seed tables |
| `test_<level>/` | trades, equity, by year, by quarter |
| `trades_test_<level>.pkl` | per-seed trades, used for the bootstrap |
| `P_dev.pkl`, `P_test.pkl` | forecasts |
| `auc_*.csv` | AUC by quarter |
| `grid_test_reference.csv` | the full grid on test, for reference only |
| `run.json` | run summary |

`ex.compare()` only reads these files, so rerunning the comparison does not require retraining.

## Known limitations and ready answers to objections

- **"C differs from A in many things at once."** True, and that is why B exists. A → B only changes the sampling. B → C only changes the bar clock.
  The model, procedure and trade rules stay the same in every arm.
- **"The CUSUM threshold / K was chosen so that C wins."** No: h_mult is calibrated to the bar density on data before every
  evaluation set, and K is derived from the bar duration. No CUSUM parameter is in the selection grid.
- **"C has more or less data."** C has nearly as many samples as A (52.4k vs 54.2k), by deliberate calibration to 24 bars/day.
  B has fewer (~64%), which is the nature of sample filtering.
- **"C's label duration differs from 8h."** On average about 8h (7.8–9.3h depending on the year), median 6.4–7.8h, p5 about 2.5h,
  p95 about 15–21h. This is what "predict K bars" means: the clock runs on volatility rather than on hours. The
  `data_report` table prints the full details.
- **"C's LSTM sequence is masked."** C's 24-bar sequence is allowed to span at most 92h (A: 23h). Checked on real data:
  100% of positions in the sequence are valid.
- **No label uniqueness weighting** (AFML chapter 4) and **no meta-labeling**, in any arm, to keep
  "the same model". This could be a next step if C looks promising.
- **Test 2025–2026 has been viewed many times** with A's configuration. Every arm selects parameters on dev only, so it is still fair
  across arms, but the final validation remains paper trading.
- **There are 2 arms × 2 trade-count levels**, so there are many comparisons. Read the bootstrap CIs, do not look at a single number only.
- **C is not in the live pipeline yet.** To run it live, the CUSUM bar construction (a simple state machine over 5m candles)
  must be added to `strategy_live`.

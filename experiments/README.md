# Experiments

The experiments reported in the thesis. Except where noted, they do not train: they read the saved walk-forward predictions (`artifacts/1h_strategy_v2/folds/`) and the history, and write to `artifacts/1h_strategy_v2/<script name>/`.

| File | Question |
|---|---|
| `rebuild_from_folds.py` | Rebuilds every table that depends on the locked trading parameters |
| `exp_baselines.py` | Is the model better than random, momentum, mean reversion and logistic regression? |
| `exp_ml_metrics.py` | AUC, calibration and accuracy of the two models |
| `exp_overfit.py`, `exp_pbo_clean.py`, `exp_clean_config.py` | How much of the result could come from the selection? (PBO, Deflated Sharpe) |
| `exp_shadow_dev_blend.py` | The blend that led on development next to the one in use |
| `exp_reselect.py` | Would choosing the parameters again each quarter help? |
| `exp_thesis_checks.py`, `sensitivity.py` | Costs, funding, drawdown and bootstrap intervals |
| `exp_new_models.py` | Are xLSTM or TabICLv2 better than the LSTM? (trains; see `requirements-new-models.txt`) |
| `exp_generalize.py` | Does the locked strategy work on ETHUSDT? (trains) |
| `exp_dir_top.py`, `exp_dir_union.py`, `exp_gate_union.py` | More signals by looser or combined filters |
| `exp_exec_variants.py`, `exp_partial_tp.py`, `exp_pyramid.py` | Other entry, exit and position rules |
| `exp_regime_gate.py`, `exp_side_balance.py`, `exp_side_drift.py`, `exp_early_warning.py` | Fewer one-sided or losing periods? |
| `exp_b_variant.py` | Other barrier widths and training weights (trains) |
| `exp_lstm_diagnostics.py` | What the direction LSTM uses (trains) |
| `train_ablation_folds.py` | Trains the extra folds for the ablation tables (slow) |
| `thesis_figures.py` | Trading figures of the thesis |
| `demo_replay.py` | Offline demo: one traded and one rejected hour |
| `exp_common.py` | Shared set-up of the scripts above |
| [`cusum/`](cusum) | Hourly samples against CUSUM samples |

```bash
python experiments/exp_baselines.py
```

A change is accepted only if it improves both the five-seed mean and the worst seed on development. `test` in the scripts and result files is the validation period of the thesis (2025 → 8 Oct 2026).

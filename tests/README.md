# Tests

409 automated tests, run from the project root:

```bash
python -m unittest discover -s tests
```

No network and no API key is needed. Tests that need more than the source code skip themselves when it is missing.

| Files | What they check |
|---|---|
| `test_strategy_live`, `test_execution_audit`, `test_realistic_exec`, `test_sensitivity` | The live worker and the paper trades give the same result as the backtest |
| `test_validation`, `test_timeframes`, `test_build_windows`, `test_new_sources`, `test_premium_settle` | Incoming data is validated and stored correctly |
| `test_bundle_io`, `test_nn_export`, `test_explain`, `test_new_models` | Model files and predictions |
| `test_telegram`, `test_public_site`, `test_latency_measures`, `test_demo_replay` | Messages, public page, measurements, demo |
| `test_assistant_*` | The assistant: tools, number check, safety filters, web server |
| `test_eval_*` | The assistant evaluation: questions, grading, reports |
| `test_llm_*`, `test_cusum` | The news branch and the CUSUM comparison, mainly that no future data is used |

`paths.py` sets the import paths; `assistant_samples.py` holds shared sample trades.

Tests with a database need an empty PostgreSQL database whose content may be deleted: `TEST_DATABASE_URL=postgresql://user:password@localhost:5432/name_test`. `test_hourly_signals_match_bundle_and_trades_match_replay` also needs the history. It requires the feature code the bundle was trained with, so with the 2026Q4 bundle it fails until the 2027Q1 retraining (explained in Chapter 4 of the thesis).

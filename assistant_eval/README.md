# Evaluation of the assistant

Runs frozen questions on frozen trades, so results do not depend on the database. Correct values are computed by the assistant's own tools, never typed by hand.

| File | Purpose |
|---|---|
| `run.py`, `judge.py`, `report.py` | Benchmark `r1` (122 items): answers → LLM judge and hand grades → tables |
| `guard_eval.py` | Benchmark `g1` (110 questions): templates, model without guards, model with guards |
| `guards.py`, `guard_cases.py`, `guard_blind_stress.py` | The guards alone on prepared sentences, no API |
| `questions.py`, `grade.py`, `data.py`, `sheet.py` | Question format, grading rules, frozen data, Excel sheet for hand grading |
| `build_fixtures.py` | Builds the frozen trades from the backtest |
| `questions*.jsonl`, `guard_cases.jsonl`, `thresholds_guard.json`, `fixtures*/` | Frozen inputs |

```bash
python -m assistant_eval.guards                        # free
python -m assistant_eval.guard_blind_stress            # free
python -m assistant_eval.guard_eval dry                # free, checks the whole flow
python -m assistant_eval.guard_eval run --run-id g2    # paid; then: judge, sheet, report
```

`guard_blind_stress.py` was written once and the guards were not tuned on it. Results: `artifacts/assistant_eval/`.

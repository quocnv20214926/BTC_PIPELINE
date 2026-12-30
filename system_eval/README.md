# System evaluation

Measurements of the running system reported in the thesis. They run next to an isolated copy of the stack, never against the production database.

| File | Question |
|---|---|
| `probe.py`, `report_latency.py`, `collect_live.sh`, `compose.latency.yaml` | How long from the candle close to the stored data, the signal and the order? |
| `audit_orders.py`, `measures.py` | Are paper fills correct, compared with individual market trades? |
| `check_stored.py` | Are values stored right after the close already final? |
| `parity/` | Does production give the same probabilities as an offline calculation? |
| `e2e_signal_path.py` | Signal → paper trade → Telegram → assistant → public page, on a real past period |

```bash
python -m system_eval.report_latency
```

Results: `artifacts/latency_audit/`, `artifacts/e2e_signal_path/`, `parity/summary.txt`.

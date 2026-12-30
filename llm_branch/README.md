# LLM branch: 7-day outlook from news

Experiment, not used live. Each day an LLM reads the news of the last 7 days and predicts the next 7 days: up, down or unclear. The prediction could then limit trades against it. On development it did not beat simple baselines, so the test period was not run.

| Folder | Purpose |
|---|---|
| `sources/` | Downloads Fed documents, US economic data (first published values) and CoinDesk / Benzinga news |
| `filter/` | Cleans and groups the news, measures the price reaction of each group in 2024, writes one digest per day |
| `llm/` | Prompts, model calls, evaluation against baselines, effect on the trades |

```bash
python llm_branch/sources/collect_fed.py --start 2024-01-01
python llm_branch/sources/collect_fred.py --start 2023-06-01        # FRED_API_KEY
python llm_branch/sources/collect_coindesk.py --start 2024-01-01
python llm_branch/filter/run_filter.py
python llm_branch/llm/run_llm.py --arm all --split dev --dry-run    # without --dry-run: paid, OPENAI_API_KEY
python llm_branch/llm/evaluate.py
python llm_branch/llm/gate.py --arm E1 --split dev
```

- **No look-ahead:** every item has `avail_utc`, the earliest time it was surely public, and only earlier items are used. A model is evaluated only on days after its knowledge cutoff (`llm/config.py`).
- **Label:** price change over 7 days divided by its usual size; above 0.5 up, below −0.5 down, otherwise unclear.
- **Rule for running the test:** on development, arm E1 must beat the best baseline in macro-F1 and the 95% interval of the difference must not contain 0.
- The arms (E0–E7) are listed in `llm/prompts.py`. The digests and prompts contain some Vietnamese labels: they are the exact inputs of the saved runs.

# LLM assistant

A web page that explains signals and paper trades and answers questions about the system. It only reads the pipeline tables, gives no trading advice and works without an API key (template answers).

A question passes: input filter → LLM with read-only tools → number check and safety check → answer. If a check fails, the answer is corrected once or replaced by a safe one.

| File | Purpose |
|---|---|
| `server.py`, `views.py`, `charts.py`, `web/` | Web page and read-only API |
| `agent.py`, `llm.py` | The question flow; OpenAI calls |
| `tools.py`, `system_tools.py`, `metrics.py` | Tools of the LLM: trades, performance, signals, backtest, system status. All figures are computed in code |
| `facts.py`, `explain.py` | Data and text of a trade explanation |
| `numcheck.py` | Every number in an answer must exist in the data |
| `safety.py` | Filters for advice, promises, prediction, prompt injection and leaks |
| `kb.py`, `kb/` | Search in the knowledge files |
| `prompts/` | System prompts |
| `store.py`, `schema.sql`, `config.py` | Database access, own tables, settings |

```bash
python -m assistant          # http://localhost:8001
```

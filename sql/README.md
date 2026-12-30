# Database schema

`schema.sql` creates the PostgreSQL tables of the pipeline: raw events, observations, signals, paper trades, outbox, Telegram messages and service heartbeats. `python -m pipeline init` applies it. The assistant has its own tables in `assistant/schema.sql`.

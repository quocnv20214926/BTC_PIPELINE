# Monitoring

Grafana is set up from these files when the stack starts (http://localhost:3000).

| File | Content |
|---|---|
| `grafana/dashboards/pipeline-overview.json` | Data freshness, services, signals, paper trades, equity |
| `grafana/dashboards/assistant-overview.json` | Questions, answer types, blocked answers, tokens, response time |
| `grafana/provisioning/` | Database connection and dashboard folder |

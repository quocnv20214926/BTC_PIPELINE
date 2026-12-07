#!/usr/bin/env bash
# Export the live measurements of an isolated stack.
# Usage: bash system_eval/collect_live.sh "docker compose -p NAME -f ..." [RUN]
set -euo pipefail
C="$1"
OUT=artifacts/latency_audit/${2:-}/live
mkdir -p "$OUT"
copy() { $C exec -T postgres psql -U pipeline -d market -c "\copy ($1) to stdout csv header" > "$OUT/$2"; }
copy "select event_time_ms, produced_at_ms, payload->'data_quality'->>'decided_after_s' as decided_after_s, payload->'data_quality'->>'ready_on_time' as ready_on_time from signal_events where source='strategy_h1_v2' order by 1" signals.csv
copy "select o.timeframe, o.kind, o.mode, o.period_end_ms, o.received_at_ms, (extract(epoch from r.stored_at)*1000)::bigint as stored_ms from observations o join raw_events r using(event_id) where o.mode <> 'backfill' and o.timeframe in ('1m','5m') order by 4" observations.csv
n() { $C logs collector 2>&1 | grep -cE "$1" || true; }
echo "collector log: $(n 'WebSocket closed candle') candles accepted from the WebSocket, $(n 'ValueError: open/future period or invalid receipt time|WebSocket candle .* skipped') rejected, $(n 'WebSocket reconnect') reconnects, $(n 'post-close fetch failed') failed post-close fetches" > "$OUT/ws_log_counts.txt"
copy "select kind, mode, period_start_ms, data from observations where timeframe='5m' and mode <> 'backfill' order by 1,3" stored_5m.csv
wc -l "$OUT"/*.csv
cat "$OUT/ws_log_counts.txt"

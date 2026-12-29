import hashlib
import os
import time
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .core import INSTRUMENT, INTERVALS, KINDS_BY_TIMEFRAME, VERSION, READY, canonical, complete_windows, window_id


def connect():
    # Use dict_row so functions access columns by name instead of depending on the
    # SELECT order. autocommit suits single heartbeat/issue operations.
    return psycopg.connect(os.environ['DATABASE_URL'], autocommit=True, row_factory=dict_row)


def init_schema():
    # The schema is managed centrally in sql/schema.sql so the init command and Docker
    # use the same table definitions.
    with connect() as db:
        db.execute(Path('sql/schema.sql').read_text())


def heartbeat(db, service, details):
    # Each service has exactly one current heartbeat; the upsert updates the
    # state without creating unbounded history rows in the monitoring table.
    db.execute('INSERT INTO service_heartbeats VALUES (%s,now(),%s) ON CONFLICT(service) DO UPDATE SET updated_at=now(),details=excluded.details', (service, Jsonb(details)))


def issue(db, key, kind, details):
    # An issue uses its key as a dedup identifier, so encountering the same error again
    # during a Kafka replay does not create another error record.
    db.execute('INSERT INTO data_issues(issue_id,kind,details) VALUES(%s,%s,%s) ON CONFLICT DO NOTHING', (key, kind, Jsonb(details)))


def save_event(db, e):
    # raw_events stores the whole envelope for audit/replay; observations stores the
    # normalized business part and uses conflict handling for idempotence.
    inserted = db.execute('''INSERT INTO raw_events(event_id,instrument,timeframe,kind,period_start_ms,received_at_ms,envelope)
        VALUES(%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING event_id''',
        (e['event_id'], e['instrument'], e['timeframe'], e['kind'], e['period_start_ms'], e['received_at_ms'], Jsonb(e))).fetchone()
    if not inserted:
        # The event already exists in the raw log, usually due to a producer retry or consumer
        # replay, so the observation does not need to be written again.
        return False
    row = db.execute('''INSERT INTO observations VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT DO NOTHING RETURNING event_id''',
        (e['instrument'], e['timeframe'], e['kind'], e['period_start_ms'], e['period_end_ms'], e['event_id'], e['received_at_ms'], e['mode'], Jsonb(e['data']))).fetchone()
    if not row:
        # A different event has already been accepted for this period. Keep the raw revision for audit,
        # but do not replace the first immutable observation.
        issue(db, e['event_id'], 'source_revision', {'message':'First accepted observation retained; revision preserved in raw_events', 'event_id':e['event_id']})
    return bool(row)


def build_windows(db, lookback, recent_days=-1, now_ms=None):
    # Each timeframe only joins the sources Binance actually supports. 1m uses
    # candles; from 5m upward it uses candle + ratio + taker as in the old pipeline.
    #
    # Cost: only scan the most recent `recent_days` days (default env FEATURE_SETS_DAYS = 3), not the whole
    # observations table on every writer write. recent_days=None -> scan everything (rebuild / manual backfill).
    # BUILD_FEATURE_SETS=0 disables it entirely (the H1 strategy reads observations directly, not feature_sets).
    if os.getenv('BUILD_FEATURE_SETS', '1').strip().lower() in ('0', 'false', 'no', 'off'):
        return 0
    if lookback < 2:
        raise ValueError('LOOKBACK must be at least 2')
    if recent_days == -1:
        recent_days = float(os.getenv('FEATURE_SETS_DAYS', '3'))
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    created = 0
    for tf, step in INTERVALS.items():
        # A window whose right edge is >= cutoff needs (lookback-1) extra preceding periods to have enough candles.
        cutoff = None if not recent_days else now - int(recent_days * 86_400_000)
        first = None if cutoff is None else cutoff - lookback * step
        extra, args = ('', (INSTRUMENT, tf)) if first is None else (' AND c.period_start_ms >= %s', (INSTRUMENT, tf, first))
    # The SQL is already sorted by time; complete_windows goes on to drop
    # segments with broken timestamps before computing the feature set.
        kinds = KINDS_BY_TIMEFRAME[tf]
        if kinds == ('candle',):
            rows = db.execute('''SELECT c.period_start_ms,
                jsonb_build_object('event_id',c.event_id,'data',c.data,'received_at_ms',c.received_at_ms,'mode',c.mode) AS candle
                FROM observations c
                WHERE c.instrument=%s AND c.timeframe=%s AND c.kind='candle' ''' + extra + '''
                ORDER BY c.period_start_ms''', args).fetchall()
        else:
            rows = db.execute('''SELECT c.period_start_ms,
                jsonb_build_object('event_id',c.event_id,'data',c.data,'received_at_ms',c.received_at_ms,'mode',c.mode) AS candle,
                jsonb_build_object('event_id',r.event_id,'data',r.data,'received_at_ms',r.received_at_ms,'mode',r.mode) AS ratio,
                jsonb_build_object('event_id',t.event_id,'data',t.data,'received_at_ms',t.received_at_ms,'mode',t.mode) AS taker
                FROM observations c
                JOIN observations r USING(instrument,timeframe,period_start_ms)
                JOIN observations t USING(instrument,timeframe,period_start_ms)
                WHERE c.instrument=%s AND c.timeframe=%s AND c.kind='candle' AND r.kind='ratio' AND t.kind='taker' ''' + extra + '''
                ORDER BY c.period_start_ms''', args).fetchall()
        existing = {r['window_end_ms'] for r in db.execute(
            'SELECT window_end_ms FROM feature_sets WHERE timeframe=%s AND lookback=%s AND feature_version=%s'
            + ('' if cutoff is None else ' AND window_end_ms >= %s'),
            (tf, lookback, VERSION) + (() if cutoff is None else (cutoff,)))}
        for window in complete_windows(rows, tf, lookback):
            # end is the instant right after the last period, used as the identifier and the right edge
            # of the window under the [window_start, window_end) convention.
            end = window[-1]['period_start_ms'] + step
            if end in existing or (cutoff is not None and end < cutoff):
                continue
            fid = window_id(tf, end, lookback)
            points = [r[k] for r in window for k in kinds]
            latest = max(p['received_at_ms'] for p in points)
            # Attach aggregate provenance so downstream knows whether the window depends on
            # backfill/recovery data or only contains live data.
            backfill = any(p['mode'] == 'backfill' for p in points)
            recovery = any(p['mode'] == 'recovery' for p in points)
            payload = {'instrument':INSTRUMENT, 'timeframe':tf, 'window_end_ms':end,
                       'feature_version':VERSION, 'lookback':lookback, 'rows':window,
                       'available_kinds':list(kinds),
                       'availability_policy':'observed-at-ingestion; historical publication times unknown'}
            digest = hashlib.sha256(canonical(payload).encode()).hexdigest()
            # Write the feature set and the outbox in the same writer transaction. This way
            # no ready notification exists if the feature set has not been committed successfully.
            record = db.execute('''INSERT INTO feature_sets(feature_set_id,instrument,timeframe,window_start_ms,window_end_ms,
                lookback,feature_version,max_received_at_ms,contains_backfill,contains_recovery,content_sha256,payload)
                VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING feature_set_id''',
                (fid, INSTRUMENT, tf, window[0]['period_start_ms'], end, lookback, VERSION, latest, backfill, recovery, digest, Jsonb(payload))).fetchone()
            if record:
                notice = {'event_type':'feature_set.ready', 'feature_set_id':fid, 'instrument':INSTRUMENT,
                          'timeframe':tf,'window_end_ms':end,'lookback':lookback,'feature_version':VERSION,
                          'contains_backfill':backfill,'contains_recovery':recovery,'max_received_at_ms':latest}
                db.execute('INSERT INTO outbox(topic,message_key,dedup_key,payload) VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING',
                           (READY, INSTRUMENT, fid, Jsonb(notice)))
                created += 1
    return created

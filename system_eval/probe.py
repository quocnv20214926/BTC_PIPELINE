"""Latency probe for the order path, run next to a live stack (inside a pipeline container, never against a production DB).

Real signals are rare (< 1 a day), so every EVERY_S the probe places one long and one short paper order under its own sources,
timed like a real decision (DELAY_S after a 5m boundary), and runs the production code Strategy.manage() in the production
loop (manage, then sleep STRATEGY_POLL_SECONDS). Each status change is logged with the wall-clock time at which it became
visible. It also samples the offset between this clock and Binance server time.

    python probe.py OUT.jsonl MINUTES_OF_NEW_ORDERS MINUTES_TOTAL
"""
import json
import os
import sys
import time

import httpx
from psycopg.types.json import Jsonb

sys.path.insert(0, '/app')
from pipeline import strategy_exec as sx  # noqa: E402
from pipeline import strategy_live as sl  # noqa: E402
from pipeline.core import now_ms  # noqa: E402
from pipeline.storage import connect  # noqa: E402

M1, M5, H = 60_000, 300_000, 3_600_000
EVERY_S, DELAY_S, DEFAULT_B = 300, 45, 0.0156
SIDES = {'probe_long': 1, 'probe_short': -1}


def clock_offset():
    """Binance server time minus local time (ms), from the sample with the shortest round trip."""
    best = None
    for _ in range(5):
        a = now_ms()
        server = httpx.get(sl.REST + '/fapi/v1/time', timeout=10).json()['serverTime']
        b = now_ms()
        if best is None or b - a < best[1]:
            best = (server - (a + b) / 2, b - a)
    return {'offset_ms': best[0], 'rtt_ms': best[1]}


def place(db, source, side, D, b):
    sid = f'{source}/{D}'
    decided = now_ms()
    db.execute("""INSERT INTO signal_events(signal_id,instrument,signal_type,source,timeframe,event_time_ms,produced_at_ms,payload)
        VALUES(%s,'probe','model',%s,'1h',%s,%s,%s) ON CONFLICT DO NOTHING""", (sid, source, D, decided, Jsonb({})))
    t = sx.Trade(sid, sid, D - H, side, b)
    t.extra.update(decided_ms=decided, start_ms=max(D, decided - decided % M1 + (M1 if decided % M1 else 0)))
    sl.save_trade(db, t, source, decided)
    return {'event': 'placed', 'trade_id': sid, 'source': source, 'side': side, 'b': b, 'D': D, 'decided_ms': decided,
            'start_ms': t.extra['start_ms'], 'wall_ms': decided}


def main(path, new_minutes, total_minutes):
    out = open(path, 'a', buffering=1)

    def log(rec):
        out.write(json.dumps(rec) + '\n')

    started = now_ms()
    with connect() as db:
        books = {}
        for source, side in SIDES.items():
            os.environ['STRATEGY_SOURCE'] = source
            books[source] = (side, sl.Strategy(db, sl.Settings()))
        poll = books['probe_long'][1].s.poll
        next_D = (started // (EVERY_S * 1000) + 1) * EVERY_S * 1000
        next_offset, seen = 0, {}
        while now_ms() - started < total_minutes * M1:
            if now_ms() >= next_offset:
                try:
                    log({'event': 'clock', 'wall_ms': now_ms(), **clock_offset()})
                except Exception as exc:  # noqa: BLE001
                    log({'event': 'error', 'wall_ms': now_ms(), 'error': str(exc)})
                next_offset = now_ms() + 600_000
            if now_ms() >= next_D + DELAY_S * 1000 and next_D - started < new_minutes * M1:
                row = db.execute("""SELECT payload->'signal'->>'b_pct' AS b FROM signal_events
                    WHERE source='strategy_h1_v2' ORDER BY event_time_ms DESC LIMIT 1""").fetchone()
                b = float(row['b']) if row and row['b'] else DEFAULT_B
                for source, (side, _) in books.items():
                    log(place(db, source, side, next_D, b))
                next_D += EVERY_S * 1000
            for source, (_, strat) in books.items():
                t0 = time.perf_counter()
                try:
                    r = strat.manage()
                except Exception as exc:  # noqa: BLE001
                    log({'event': 'error', 'wall_ms': now_ms(), 'error': str(exc)})
                    continue
                took = time.perf_counter() - t0
                wall = now_ms()
                if r['open'] or r['filled'] or r['closed']:
                    log({'event': 'manage', 'wall_ms': wall, 'source': source, 'took_ms': took * 1000, 'open': r['open']})
                rows = db.execute('SELECT * FROM strategy_trades WHERE source=%s AND decision_ms >= %s', (source, started)).fetchall()
                for t in rows:
                    if seen.get(t['trade_id'], 'PENDING') != t['status']:
                        seen[t['trade_id']] = t['status']
                        log({'event': 'status', 'wall_ms': wall, 'trade_id': t['trade_id'], 'source': source, 'status': t['status'],
                             **{k: t[k] for k in ('entry_ms', 'entry', 'tp', 'sl', 'exit_ms', 'exit_close_ms', 'exit_price', 'r_net')},
                             'ref': t['state'].get('ref'), 'maker': t['state'].get('maker'), 'intrabar': t['state'].get('intrabar')})
            time.sleep(poll)
    log({'event': 'done', 'wall_ms': now_ms()})


if __name__ == '__main__':
    main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))

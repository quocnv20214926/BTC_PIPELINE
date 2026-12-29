"""Latency of the chain candle close -> data stored -> signal -> order fill recorded.

    python -m system_eval.report_latency [RUN] [--ticks]
RUN is a sub-folder of artifacts/latency_audit ('' = the first run). Reads history/ and RUN/{live,probe.jsonl}; --ticks also fetches Binance aggTrades (public, last 2 days)
for the probe orders, to compare each fill with the market and to time "price reached the order -> system knows".
Writes RUN/latency_report.txt and RUN/probe_orders.csv.
All times are shifted to Binance server time with the clock offset the probe sampled (history: offset unknown).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from pipeline import strategy_exec as sx
from system_eval import measures as m

ROOT = Path(__file__).resolve().parents[1]
D_ = ROOT / 'artifacts' / 'latency_audit'
M1, M5, H = 60_000, 300_000, 3_600_000
REST = 'https://fapi.binance.com'


def line(name, values, unit='s', scale=1000.0):
    s = m.summarize(np.asarray(list(values), float) / scale)
    if not s['n']:
        return f'  {name:58s} n=0'
    return (f'  {name:58s} n={s["n"]:4d}  median {s["median"]:8.2f}  p95 {s["p95"]:8.2f}  '
            f'min {s["min"]:8.2f}  max {s["max"]:8.2f} {unit}')


def agg_trades(a: int, b: int):
    out, params = [], {'symbol': 'BTCUSDT', 'startTime': a, 'endTime': b - 1, 'limit': 1000}
    while True:
        r = httpx.get(REST + '/fapi/v1/aggTrades', params=params, timeout=25)
        if r.status_code == 429:
            time.sleep(30)
            continue
        r.raise_for_status()
        rows = r.json()
        out += [(x['T'], float(x['p'])) for x in rows if x['T'] < b]
        if len(rows) < 1000 or rows[-1]['T'] >= b:
            return out
        params = {'symbol': 'BTCUSDT', 'fromId': rows[-1]['a'] + 1, 'limit': 1000}
        time.sleep(0.35)


def main(ticks: bool, run: str = ''):
    lines, out = [], D_ / run

    def say(*x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    probe = [json.loads(x) for x in (out / 'probe.jsonl').read_text().splitlines() if x.strip()]
    clock = [e for e in probe if e['event'] == 'clock']
    offset = float(np.median([e['offset_ms'] for e in clock]))
    say(f'clock: Binance server - this host: median {offset:+.0f} ms over {len(clock)} samples '
        f'({min(e["offset_ms"] for e in clock):+.0f} .. {max(e["offset_ms"] for e in clock):+.0f})')

    # ---------------------------------------------------------------- A. recorded history of the earlier local deployment
    h = pd.read_csv(D_ / 'history' / 'signals.csv')
    delay = h.produced_at_ms - h.event_time_ms
    on_time = delay <= 600_000
    say(f'\n== A. Earlier run on this machine (database of 4-5 Nov / 2-3 Dec): {len(h)} hourly decisions')
    say(f'  decided within 10 minutes of the close (an order would still be entered): {int(on_time.sum())} of {len(h)}; '
        f'the rest were catch-up after the machine or stack had been off')
    say(line('candle close -> decision stored (on-time hours only)', delay[on_time]))
    c = pd.read_csv(D_ / 'history' / 'live_candles.csv')
    say(line('WebSocket candle: exchange send time - receipt (clock skew)', c.exchange_event_ms - c.received_at_ms))

    # ---------------------------------------------------------------- B. isolated live stack
    live = out / 'live'
    s = pd.read_csv(live / 'signals.csv')
    o = pd.read_csv(live / 'observations.csv')
    started = int(clock[0]['wall_ms'])
    s = s[s.event_time_ms > started - 60_000]
    say(f'\n== B. Live stack started for this test: {len(s)} hourly closes observed')
    say(line('close -> worker starts the decision (data complete)', s.decided_after_s * 1000 + offset))
    say(line('model computation (data frame, features, XGBoost + LSTM)', s.produced_at_ms - s.event_time_ms - s.decided_after_s * 1000))
    say(line('close -> SIGNAL stored', s.produced_at_ms - s.event_time_ms + offset))
    for _, r in s.iterrows():
        say(f'    {pd.to_datetime(r.event_time_ms, unit="ms"):%H:%M} UTC: signal after {(r.produced_at_ms - r.event_time_ms + offset) / 1000:.1f} s, '
            f'data complete on time: {r.ready_on_time}')
    o = o[o.period_end_ms > started]
    say('\n  close of a 5m period -> value stored by the collector (first accepted copy):')
    for kind, g in o[o.timeframe == '5m'].groupby('kind'):
        say(line(f'5m {kind}', g.received_at_ms - g.period_end_ms + offset))
    say('\n  closed candles: which path delivered them first')
    for tf, g in o[o.kind == 'candle'].groupby('timeframe'):
        ws = g[g['mode'] == 'live']
        say(f'    {tf}: {len(g)} stored, {len(ws)} ({len(ws) / len(g) * 100:.0f}%) from the WebSocket, the others from the REST poll')
        say(line(f'{tf} delay, WebSocket', ws.received_at_ms - ws.period_end_ms + offset))
        say(line(f'{tf} delay, REST poll', g[g['mode'] != 'live'].received_at_ms - g[g['mode'] != 'live'].period_end_ms + offset))
    say(line('Kafka + writer: collector receipt -> row in PostgreSQL', o.stored_ms - o.received_at_ms))
    counts = (live / 'ws_log_counts.txt')
    if counts.exists():
        say('  ' + counts.read_text().strip())

    # ---------------------------------------------------------------- C. probe orders through the production order path
    placed = {e['trade_id']: e for e in probe if e['event'] == 'placed'}
    status = {}
    for e in probe:
        if e['event'] == 'status':
            status.setdefault(e['trade_id'], []).append(e)
    rows = []
    for tid, p in placed.items():
        ev = status.get(tid, [])
        fill = next((e for e in ev if e['status'] != 'CANCELLED'), None)
        if fill is None:
            continue
        end = next((e for e in ev if e['status'] in ('TP', 'SL', 'TIMEOUT')), None)
        rows.append({'trade_id': tid, 'side': p['side'], 'b': p['b'], 'D': p['D'], 'start_ms': p['start_ms'],
                     'placed_ms': p['wall_ms'] + offset, 'entry_ms': fill['entry_ms'], 'entry': fill['entry'],
                     'ref': fill['ref'], 'maker': fill['maker'], 'intrabar': fill['intrabar'],
                     'fill_known_ms': fill['wall_ms'] + offset, 'status': end['status'] if end else 'OPEN',
                     'exit_close_ms': end['exit_close_ms'] if end else None,
                     'exit_known_ms': end['wall_ms'] + offset if end else None})
    R = pd.DataFrame(rows)
    say(f'\n== C. Probe orders (production code, production loop): {len(placed)} placed, {len(R)} filled so far, '
        f'{int((R.status != "OPEN").sum()) if len(R) else 0} already exited')
    say(line('close (decision time D) -> order eligible (first usable 1m candle)', R.start_ms - R.D))
    say(line('end of the fill minute -> fill recorded', R.fill_known_ms - (R.entry_ms + M1)))
    kinds = np.where(~R.maker.astype(bool), 'market after 10 min', np.where(R.intrabar.astype(bool), 'limit inside a minute', 'at the open, beyond limit'))
    say('  fill types: ' + str(pd.Series(kinds).value_counts().to_dict()))
    done = R[R.status != 'OPEN']
    say(line('end of the exit candle -> exit recorded', done.exit_known_ms - done.exit_close_ms))
    say('  manage() call itself: ' + line('', [e['took_ms'] for e in probe if e['event'] == 'manage'], 'ms', 1.0).strip())
    errors = [e for e in probe if e['event'] == 'error']
    say(f'  probe errors: {len(errors)}' + (f' (first: {errors[0]["error"][:120]})' if errors else ''))

    if ticks and len(R):
        P, truth = sx.ExecParams(), []
        for _, r in R.iterrows():
            t = agg_trades(int(r.start_ms), int(r.entry_ms) + M1)
            hit = m.tick_entry(t, int(r.D), int(r.start_ms), int(r.side), r.b, r.ref, P)
            truth.append((np.nan, np.nan, None) if hit is None else hit)
            time.sleep(0.35)
        R['tick_ms'], R['tick_price'], R['tick_maker'] = zip(*truth)
        ok = R.tick_ms.notna()
        R['same_minute'] = ok & (R.tick_ms // M1 == R.entry_ms // M1)
        diff = (R.entry - R.tick_price).abs() / R.tick_price * 1e4
        say(f'\n  against the market trades: {int(ok.sum())} of {len(R)} fills confirmed by trades; same minute '
            f'{R.same_minute[ok].mean() * 100:.1f}%; same fill type {(R.tick_maker[ok] == R.maker[ok]).mean() * 100:.1f}%; '
            f'price difference median {diff[ok].median():.4f} bp, max {diff[ok].max():.3f} bp')
        say(line('order eligible -> price actually reaches the order', R.tick_ms[ok] - R.start_ms[ok]))
        say(line('price reaches the order -> SYSTEM KNOWS it is filled', R.fill_known_ms[ok] - R.tick_ms[ok]))
        say(line('close of the signal candle -> fill recorded (whole chain)', R.fill_known_ms[ok] - R.D[ok]))
    R.to_csv(out / 'probe_orders.csv', index=False)
    (out / 'latency_report.txt').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main('--ticks' in sys.argv, next((a for a in sys.argv[1:] if not a.startswith('-')), ''))

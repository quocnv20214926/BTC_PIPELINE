"""Audit of order filling on the path the live system uses (1m candles, incremental processing, restarts).

1. OracleTests (no data): the executor against a second implementation written from the rules, on random 1m paths.
2. LiveFillPathTests (needs TEST_DATABASE_URL, an EMPTY throwaway PostgreSQL: the tables are truncated):
   bars_for / admit / manage of pipeline/strategy_live.py on synthetic candles written as the collector writes them.
"""
import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'model_training'))

from pipeline import strategy_exec as sx  # noqa: E402

H, M5, M1 = 3_600_000, 300_000, 60_000
T0 = 1_767_225_600_000            # 2026-01-01 00:00 UTC


def reference_order(bars, D, start, side, b, ref, p):
    """The rules of strategy_exec's docstring, written independently. bars: list of (open_ms, close_ms, o, h, l, c)."""
    s = side
    limit = ref * math.exp(-s * p.pullback_mult * b)
    fill = None
    for i, (t, _, o, h, l, _c) in enumerate(bars):
        if t < start:
            continue
        if t >= D + p.pullback_min * M1:
            fill = (i, o, False, False)
        elif s * (o - limit) <= 0:
            fill = (i, o, True, False)
        elif (l <= limit * (1 - p.fill_bp)) if s > 0 else (h >= limit * (1 + p.fill_bp)):
            fill = (i, limit, True, True)
        if fill:
            break
    if fill is None:
        return {'status': 'PENDING'}
    i, entry, maker, intrabar = fill
    tp, sl = entry * math.exp(s * p.tp_mult * b), entry * math.exp(-s * p.sl_mult * b)
    deadline = bars[i][0] + p.max_hold_h * H
    fee = ((p.fee_maker if maker else p.fee_taker) + p.fee_taker) / (p.sl_mult * b)
    base = {'entry_ms': bars[i][0], 'entry': entry, 'maker': maker}
    for j in range(i, len(bars)):
        t, close_t, o, h, l, c = bars[j]
        if t >= deadline:
            break
        adverse, favourable = (l, h) if s > 0 else (h, l)
        if s * (adverse - sl) <= 0:
            px = o if s * (o - sl) < 0 else sl
            return {**base, 'status': 'SL', 'exit_ms': t, 'exit_price': px, 'r_net': s * math.log(px / entry) / (p.sl_mult * b) - fee}
        if not (intrabar and j == i) and s * (favourable - tp) >= 0:
            return {**base, 'status': 'TP', 'exit_ms': t, 'exit_price': tp, 'r_net': p.tp_mult / p.sl_mult - fee}
        if close_t >= deadline:
            return {**base, 'status': 'TIMEOUT', 'exit_ms': t, 'exit_price': c,
                    'r_net': s * math.log(c / entry) / (p.sl_mult * b) - fee}
    return {**base, 'status': 'OPEN'}


def random_minutes(rng, n, t0, vol):
    lc = math.log(60_000) + np.cumsum(rng.normal(0, vol, n))
    o = np.exp(np.r_[lc[0], lc[:-1]] + rng.normal(0, vol / 3, n))
    c = np.exp(lc)
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, vol, n)))
    l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, vol, n)))
    return [(t0 + i * M1, t0 + (i + 1) * M1, float(o[i]), float(h[i]), float(l[i]), float(c[i])) for i in range(n)]


class OracleTests(unittest.TestCase):
    N = 4000

    def test_random_orders_on_1m_candles_match_reference(self):
        p = sx.ExecParams(max_hold_h=9)
        rng = np.random.default_rng(11)
        seen = {}
        for k in range(self.N):
            vol = float(rng.choice([0.0002, 0.0006, 0.0015]))
            D = T0 + H
            bars = random_minutes(rng, 12 * 60, D, vol)
            side, b = int(rng.choice([-1, 1])), float(rng.uniform(0.004, 0.02))
            start = D + int(rng.integers(0, 13)) * M1          # also decisions made after the pullback window
            ref = bars[0][2]
            t = sx.Trade(str(k), str(k), D - H, side, b)
            t.extra.update(start_ms=start, ref=ref)
            book = sx.Book(p, 1.0, [t])
            for x in bars:
                book.on_bar(sx.Bar(*x))
            want = reference_order(bars, D, start, side, b, ref, p)
            self.assertEqual(t.status, want['status'], k)
            if want['status'] != 'PENDING':
                self.assertEqual((t.entry_ms, t.extra['maker']), (want['entry_ms'], want['maker']), k)
                self.assertAlmostEqual(t.entry, want['entry'], places=6)
            if want['status'] in ('TP', 'SL', 'TIMEOUT'):
                self.assertEqual(t.exit_ms, want['exit_ms'], k)
                self.assertAlmostEqual(t.exit_price, want['exit_price'], places=6)
                self.assertAlmostEqual(t.r_net, want['r_net'], places=9)
            seen[want['status']] = seen.get(want['status'], 0) + 1
        for status in ('TP', 'SL', 'TIMEOUT'):
            self.assertGreater(seen.get(status, 0), 50, seen)

    def test_never_fills_on_a_candle_opened_before_the_decision(self):
        p, D = sx.ExecParams(), T0 + H
        t = sx.Trade('a', 'a', D - H, 1, 0.01)
        t.extra.update(start_ms=D + 2 * M1, ref=100.0)
        for i in range(2):                                      # deep through the limit, but before the order exists
            self.assertFalse(sx.try_fill(t, sx.Bar(D + i * M1, D + (i + 1) * M1, 90, 91, 89, 90), p, 1.0))
        self.assertTrue(sx.try_fill(t, sx.Bar(D + 2 * M1, D + 3 * M1, 100, 100.1, 99.9, 100), p, 1.0))
        self.assertEqual(t.entry_ms, D + 2 * M1)


def raw_candle(start=T0):
    return [start, '100', '101', '99', '100', '1', start + M1 - 1, '100', 1, '0.5', '50']


class ReceiptClockTests(unittest.TestCase):
    """The exchange pushes a closed candle at once; a host clock a fraction of a second behind must not lose it."""

    def test_closed_candle_survives_a_local_clock_slightly_behind_the_exchange(self):
        from pipeline.core import candle, validate
        validate(candle('1m', raw_candle(), 'test', 'live', T0 + M1 - 200))

    def test_a_period_still_open_for_seconds_is_rejected(self):
        from pipeline.core import candle, validate
        with self.assertRaises(ValueError):
            validate(candle('1m', raw_candle(), 'test', 'live', T0 + M1 - 5000))


class CollectorTests(unittest.TestCase):
    def message(self, **over):
        k = {'t': T0, 'o': '100', 'h': '101', 'l': '99', 'c': '100', 'v': '1', 'T': T0 + M1 - 1, 'q': '100', 'n': 1,
             'V': '0.5', 'Q': '50', 'i': '1m', 'x': True, **over}
        return {'data': {'s': 'BTCUSDT', 'E': T0 + M1, 'k': k}}

    def test_closed_candle_message_becomes_an_event(self):
        from pipeline import collector
        e = collector.ws_candle(self.message())
        self.assertEqual((e['kind'], e['period_start_ms'], e['mode']), ('candle', T0, 'live'))

    def test_forming_and_invalid_messages_are_skipped_without_raising(self):
        from pipeline import collector
        self.assertIsNone(collector.ws_candle(self.message(x=False)))
        with self.assertLogs('pipeline.collector', 'WARNING'):
            self.assertIsNone(collector.ws_candle(self.message(h='1')))

    def test_after_the_hour_closes_the_inputs_of_the_signal_are_fetched_at_once(self):
        import asyncio
        from pipeline import collector
        calls = []

        async def fake(client, sender, tf, kind, start, end, mode):
            calls.append((tf, kind, start, end, mode))
            return 1

        with mock.patch.object(collector, 'fetch_range', side_effect=fake):
            asyncio.run(collector.fetch_hour_close(None, None, T0 + H))
        self.assertEqual({c[1] for c in calls}, {'candle', 'premium', 'oi', 'ratio', 'top_ratio', 'top_acct_ratio'})
        self.assertTrue(all(c[0] == '5m' and c[3] == T0 + H and c[2] <= T0 + H - 3 * M5 and c[4] == 'recovery' for c in calls))

    def test_next_hour_close_fetch_times(self):
        from pipeline import collector
        self.assertEqual(collector.next_close_fetch(T0 + 30 * M1), T0 + H + collector.CLOSE_FETCH_S[0] * 1000)
        self.assertEqual(collector.next_close_fetch(T0 + H + collector.CLOSE_FETCH_S[0] * 1000),
                         T0 + H + collector.CLOSE_FETCH_S[1] * 1000)
        self.assertEqual(collector.next_close_fetch(T0 + H + collector.CLOSE_FETCH_S[-1] * 1000),
                         T0 + 2 * H + collector.CLOSE_FETCH_S[0] * 1000)


class WorkerSleepTests(unittest.TestCase):
    def test_sleep_is_short_while_waiting_for_data_and_wakes_after_the_hour(self):
        from pipeline import strategy_live as sl
        self.assertEqual(sl.sleep_seconds(T0 + 20_000, 15, waiting=True), 2)
        self.assertEqual(sl.sleep_seconds(T0 + 30 * M1, 15, waiting=False), 15)
        self.assertAlmostEqual(sl.sleep_seconds(T0 + H - 4_000, 15, waiting=False), 5.0)


@unittest.skipUnless(os.getenv('TEST_DATABASE_URL'), 'requires TEST_DATABASE_URL (empty throwaway PostgreSQL)')
class LiveFillPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ['DATABASE_URL'] = os.environ['TEST_DATABASE_URL']
        os.environ['STRATEGY_FILL_BARS'] = '1m'
        os.chdir(ROOT)
        from pipeline.storage import init_schema
        init_schema()

    def setUp(self):
        from pipeline import strategy_live as sl
        from pipeline.storage import connect
        self.sl, self.db = sl, connect()
        self.addCleanup(self.db.close)
        self.db.execute('TRUNCATE strategy_trades, strategy_state, telegram_messages, outbox, signal_events, '
                        'observations, raw_events CASCADE')
        self.clock = {'now': T0}
        for patch in (mock.patch.object(sl, 'now_ms', side_effect=lambda: self.clock['now']),
                      mock.patch.object(sl, 'rest_get', return_value=[])):
            patch.start()
            self.addCleanup(patch.stop)

    # ------------------------------------------------------------ helpers
    def store(self, minutes, skip_1m=(), skip_5m=()):
        """minutes: aligned list of 1m tuples; writes 1m candles and the 5m candles they add up to."""
        from pipeline.core import candle
        from pipeline.storage import save_event
        groups = [('1m', m[0], [m]) for m in minutes if m[0] not in skip_1m]
        groups += [('5m', minutes[i][0], minutes[i:i + 5]) for i in range(0, len(minutes), 5) if minutes[i][0] not in skip_5m]
        with self.db.transaction():
            for tf, start, ms in groups:
                end = start + (M1 if tf == '1m' else M5)
                row = [start, repr(ms[0][2]), repr(max(m[3] for m in ms)), repr(min(m[4] for m in ms)), repr(ms[-1][5]),
                       '1', end - 1, '1', 1, '0.5', '0.5']
                save_event(self.db, candle(tf, row, 'test', 'backfill', end + 1000))

    def add_order(self, side, b, D, decided_after_ms=45_000, source=None):
        sl = self.sl
        source = source or sl.Settings().source
        sid = f'{source}/{D}/{side}'
        self.db.execute("""INSERT INTO signal_events(signal_id,instrument,signal_type,source,timeframe,event_time_ms,
            produced_at_ms,payload) VALUES(%s,'x','model',%s,'1h',%s,%s,'{}') ON CONFLICT DO NOTHING""", (sid, source, D, D))
        t = sx.Trade(sid, sid, D - H, side, b)
        decided = D + decided_after_ms
        t.extra.update(decided_ms=decided, start_ms=max(D, decided - decided % M1 + (M1 if decided % M1 else 0)))
        sl.save_trade(self.db, t, source, decided)
        return sid

    def row(self, sid):
        return self.db.execute('SELECT * FROM strategy_trades WHERE trade_id=%s', (sid,)).fetchone()

    # ------------------------------------------------------------ bars_for
    def test_bars_use_1m_and_cover_a_missing_minute_with_the_rest_of_its_5m_candle(self):
        minutes = random_minutes(np.random.default_rng(1), 20, T0, 0.0005)
        self.store(minutes, skip_1m={T0 + 7 * M1})
        self.clock['now'] = T0 + 21 * M1
        bars = self.sl.bars_for(self.db, T0, self.clock['now'])
        self.assertEqual([(x.open_ms - T0) // M1 for x in bars], [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19])
        rest = bars[7]
        self.assertEqual((rest.close_ms, rest.o, rest.c), (T0 + 10 * M1, minutes[6][5], minutes[9][5]))
        self.assertAlmostEqual(rest.h, max(m[3] for m in minutes[5:10]))

    def test_closed_minutes_are_used_before_their_5m_candle_closes(self):
        minutes = random_minutes(np.random.default_rng(2), 25, T0, 0.0005)
        self.store(minutes[:15])
        self.store(minutes[15:], skip_5m={T0 + 15 * M1, T0 + 20 * M1})
        self.clock['now'] = T0 + 18 * M1 + 30_000
        self.assertEqual(self.sl.bars_for(self.db, T0, self.clock['now'])[-1].close_ms, T0 + 18 * M1)

    def test_bars_stop_at_the_first_missing_minute_when_no_5m_candle_covers_it(self):
        minutes = random_minutes(np.random.default_rng(2), 25, T0, 0.0005)
        self.store(minutes, skip_1m={T0 + 17 * M1}, skip_5m={T0 + 15 * M1})
        self.clock['now'] = T0 + 25 * M1
        self.assertEqual(self.sl.bars_for(self.db, T0, self.clock['now'])[-1].close_ms, T0 + 17 * M1)

    def test_a_stop_in_the_minutes_around_a_gap_is_not_lost_after_partial_processing(self):
        D = T0 + H
        flat = [(T0 + i * M1, T0 + (i + 1) * M1, 100.0, 100.02, 99.0, 100.0) for i in range(70)]
        flat[64] = (T0 + 64 * M1, T0 + 65 * M1, 100.0, 100.02, 90.0, 91.0)          # the stop trades in minute D+4
        sid = self.add_order(1, 0.05, D)
        strat = self.sl.Strategy(self.db, self.sl.Settings())
        self.store(flat[:63], skip_5m={D})
        self.clock['now'] = D + 3 * M1 + 5_000
        strat.manage()
        self.assertEqual(self.row(sid)['status'], 'OPEN')
        self.store(flat[60:65], skip_1m={D + i * M1 for i in range(5) if i != 4} | {D + 4 * M1})
        self.clock['now'] = D + 6 * M1
        strat.manage()
        self.assertEqual(self.row(sid)['status'], 'OPEN')          # the missing minutes may still arrive
        self.clock['now'] = D + 8 * M1
        strat.manage()
        self.assertEqual(self.row(sid)['status'], 'SL')

    # ------------------------------------------------------------ manage
    def test_incremental_processing_with_restarts_equals_one_pass(self):
        from pipeline.storage import connect
        rng = np.random.default_rng(3)
        minutes = random_minutes(rng, 13 * 60, T0, 0.0008)
        self.store(minutes)
        p_orders = [(int(rng.choice([-1, 1])), float(rng.uniform(0.004, 0.012)), T0 + k * H) for k in range(1, 4)]
        results = []
        for mode in ('one pass', 'restart every poll'):
            self.db.execute('TRUNCATE strategy_trades, strategy_state, signal_events CASCADE')
            self.clock['now'] = T0 + H + 45_000
            sids = [self.add_order(side, b, D) for side, b, D in p_orders]
            strat = self.sl.Strategy(self.db, self.sl.Settings())
            if mode == 'one pass':
                self.clock['now'] = T0 + 3 * H + 50 * M1       # every order still has candles within its first hour
                strat.manage()
                self.clock['now'] = T0 + 13 * H + 6 * M1
                strat.manage()
            else:
                now = T0 + H + 60_000
                while now <= T0 + 13 * H + 6 * M1:
                    self.clock['now'] = now
                    with connect() as fresh:                    # new process: state only from the database
                        strat.db = fresh
                        strat.manage()
                    now += int(rng.integers(1, 9)) * M1 + int(rng.integers(0, M1))
                self.clock['now'] = T0 + 13 * H + 6 * M1
                strat.db = self.db
                strat.manage()
            results.append([{k: self.row(s)[k] for k in ('status', 'entry_ms', 'entry', 'exit_ms', 'exit_price', 'r_net')}
                            for s in sids])
        self.assertEqual(results[0], results[1])
        self.assertTrue(all(r['status'] in ('TP', 'SL', 'TIMEOUT') for r in results[0]), results[0])

    def test_manage_matches_the_executor_fed_the_same_minutes(self):
        rng = np.random.default_rng(4)
        minutes = random_minutes(rng, 12 * 60, T0, 0.0008)
        self.store(minutes)
        D = T0 + H
        self.clock['now'] = D + 45_000
        sid = self.add_order(1, 0.006, D)
        strat = self.sl.Strategy(self.db, self.sl.Settings())
        self.clock['now'] = D + 50 * M1
        strat.manage()
        self.clock['now'] = T0 + 12 * H + 6 * M1
        strat.manage()
        want = reference_order(minutes, D, D + M1, 1, 0.006, minutes[60][2], strat.p)
        got = self.row(sid)
        self.assertEqual((got['status'], got['entry_ms'], got['exit_ms']),
                         (want['status'], want['entry_ms'], want.get('exit_ms')))
        self.assertAlmostEqual(got['entry'], want['entry'], places=6)

    def test_fill_is_visible_as_soon_as_its_1m_candle_closes(self):
        D = T0 + H
        flat = [(T0 + i * M1, T0 + (i + 1) * M1, 100.0, 100.01, 99.0, 100.0) for i in range(80)]
        self.store(flat[:62], skip_5m={D})                       # nothing of the decision's 5m candle yet
        sid = self.add_order(1, 0.05, D)                         # the limit is crossed in the first eligible minute
        strat = self.sl.Strategy(self.db, self.sl.Settings())
        self.clock['now'] = D + 2 * M1 + 3_000
        strat.manage()
        got = self.row(sid)
        self.assertEqual((got['status'], got['entry_ms']), ('OPEN', D + M1))
        self.assertEqual(got['state']['ref'], 100.0)              # open of the first minute = open of the 5m candle
        self.assertEqual(got['state']['fill_seen_ms'], D + 2 * M1 + 3_000)

    def test_reference_price_is_waited_for_instead_of_replaced_by_a_later_minute(self):
        D = T0 + H
        flat = [(T0 + i * M1, T0 + (i + 1) * M1, 100.0, 100.01, 99.0, 100.0) for i in range(80)]
        flat[61] = (D + M1, D + 2 * M1, 105.0, 105.1, 104.9, 105.0)
        self.store(flat[:62], skip_1m={D}, skip_5m={D})
        sid = self.add_order(1, 0.05, D)
        strat = self.sl.Strategy(self.db, self.sl.Settings())
        self.clock['now'] = D + 2 * M1 + 3_000
        strat.manage()
        self.assertEqual(self.row(sid)['status'], 'PENDING')
        self.assertNotIn('ref', self.row(sid)['state'])

    def test_pending_order_without_candles_is_cancelled_after_an_hour(self):
        D = T0 + H
        self.clock['now'] = D + 45_000
        sid = self.add_order(1, 0.01, D)
        strat = self.sl.Strategy(self.db, self.sl.Settings())
        self.clock['now'] = D + 59 * M1
        strat.manage()
        self.assertEqual(self.row(sid)['status'], 'PENDING')
        self.clock['now'] = D + 62 * M1
        strat.manage()
        self.assertEqual(self.row(sid)['status'], 'CANCELLED')

    def test_late_decision_is_not_entered(self):
        strat = self.sl.Strategy(self.db, self.sl.Settings())
        self.assertEqual(strat.admit(T0 + H, 10 * M1 + 1), (False, 'late'))
        self.assertEqual(strat.admit(T0 + H, 10 * M1), (True, None))


if __name__ == '__main__':
    unittest.main()

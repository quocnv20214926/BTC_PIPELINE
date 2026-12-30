"""End-to-end check of the path signal -> paper order -> Telegram -> assistant -> public record, away from production.

Production had no signal in its first days, so this path had never carried one. Here the production code runs hour by hour over a real
period that had signals (2026-12-02 to 12-07) with the live bundle, real market data, a simulated clock and an empty test database.
Only two things are replaced: Binance REST (answers from historical_data) and the Telegram server (records the requests).
Two faults are injected while trades are open: a restart of both workers and a temporary Telegram error.

    TEST_DATABASE_URL=postgresql://.../name_test python -m system_eval.e2e_signal_path [--realistic]
The database name must end in _test: its tables are emptied. --realistic also runs the order-book layer on a synthetic book.
Writes artifacts/e2e_signal_path/{summary.json, messages.txt}.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from pathlib import Path
from unittest import mock

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'model_training')]
HD, ART = ROOT / 'historical_data', ROOT / 'artifacts'
H, M5, M1, DAY = 3_600_000, 300_000, 60_000, 86_400_000
START, END = '2026-12-02 12:00', '2026-12-07 23:00'
DONE = ('TP', 'SL', 'TIMEOUT', 'ANOMALY')


def ms(text: str) -> int:
    return int(pd.Timestamp(text, tz='UTC').value // 1_000_000)


def load_market(db, start: int, end: int, d5: pd.DataFrame):
    """The last 28 days as the collector's REST backfill would have stored them."""
    from pipeline.core import candle, metric, premium, validate
    from pipeline.storage import save_event
    rec, args = end + M1, ('test', 'backfill', end + M1)
    events = [candle('5m', [r.open_time_ms, r.open, r.high, r.low, r.close, r.volume, r.open_time_ms + M5 - 1, r.close * r.volume,
                            int(r.trades), r.taker_buy_base_asset_volume, 0], *args)
              for r in d5[d5.open_time_ms.between(start, end - 1)].itertuples()]
    m = pd.read_csv(HD / 'BTCUSDT_metrics_5m.csv')
    m['ts'] = pd.to_datetime(m['create_time'], utc=True).dt.as_unit('ms').astype('int64')
    for r in m[m.ts.between(start, end - 1)].itertuples():
        events.append(metric('oi', '5m', {'timestamp': int(r.ts), 'sumOpenInterest': r.sum_open_interest,
                                          'sumOpenInterestValue': r.sum_open_interest_value}, *args))
        for kind, v in (('ratio', r.count_long_short_ratio), ('top_ratio', r.sum_toptrader_long_short_ratio),
                        ('top_acct_ratio', r.count_toptrader_long_short_ratio)):
            if v > 0:
                la = round(v / (1 + v), 4)
                events.append(metric(kind, '5m', {'timestamp': int(r.ts), 'longShortRatio': v, 'longAccount': la,
                                                  'shortAccount': round(1 - la, 4)}, *args))
    p = pd.read_csv(HD / 'BTCUSDT_premium_5m.csv')
    for r in p[p.open_time.between(start, end - 1)].itertuples():
        events.append(premium('5m', [r.open_time, r.open, r.high, r.low, r.close, '0', r.open_time + M5 - 1], *args))
    assert rec and events
    with db.transaction():
        for e in events:
            validate(e)
            save_event(db, e)
    return len(events)


class FakeTelegram:
    """Stands in for api.telegram.org: keeps every accepted request, fails while `down` is positive."""

    def __init__(self, clock: dict):
        self.clock, self.messages, self.down, self.failed = clock, [], 0, 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.down > 0:
            self.down -= 1
            self.failed += 1
            return httpx.Response(502, json={'ok': False, 'description': 'Bad Gateway'})
        body = json.loads(request.content)
        self.messages.append({'id': len(self.messages) + 1, 'at': self.clock['now'], 'method': request.url.path.split('/')[-1],
                              'text': body.get('text', ''), 'reply_to': (body.get('reply_parameters') or {}).get('message_id')})
        return httpx.Response(200, json={'ok': True, 'result': {'message_id': len(self.messages)}})


def run(realistic: bool = False) -> dict:
    url = os.environ.get('TEST_DATABASE_URL', '')
    if not url.split('?')[0].rstrip('/').endswith('_test'):
        raise SystemExit('TEST_DATABASE_URL must name a database ending in _test (its tables are emptied)')
    os.environ.update({'DATABASE_URL': url, 'STRATEGY_FILL_BARS': '5m', 'STRATEGY_HISTORY_DAYS': '200', 'STRATEGY_CATCHUP_HOURS': '1',
                       'STRATEGY_REALISTIC_EXEC': str(int(realistic)), 'STRATEGY_ACCOUNT_USDT': '100000',
                       'STRATEGY_BUNDLE': str(ART / '1h_strategy_v2' / 'models_final.zip'), 'TELEGRAM_NOTIFY_SKIPPED': 'true'})
    os.chdir(ROOT)
    from pipeline import public_site, realistic_exec as rx, strategy_live as sl, telegram_bot as tb
    from pipeline.storage import connect, init_schema
    start, end, clock = ms(START), ms(END), {'now': 0}
    d5 = pd.read_csv(HD / 'BTCUSDT_5m_all.csv')
    fund = pd.read_csv(HD / 'BTCUSDT_funding.csv')
    close = d5.set_index('open_time_ms')['close']

    def rest(path, params, client=None):
        assert path == '/fapi/v1/klines', path
        f = d5[d5.open_time_ms.between(params['startTime'], min(params['endTime'], clock['now'] - M5))].head(1500)
        return [[int(r.open_time_ms), r.open, r.high, r.low, r.close, r.volume, 0, 0, int(r.trades), r.taker_buy_base_asset_volume, 0, 0]
                for r in f.itertuples()]

    def order_book():
        px = float(close.loc[clock['now'] // M5 * M5 - M5])
        return {'bids': [(px - 0.05 - i * 0.1, 2.0) for i in range(100)], 'asks': [(px + 0.05 + i * 0.1, 2.0) for i in range(100)],
                'ts_ms': clock['now']}

    now = lambda: clock['now']                                                                              # noqa: E731
    server = FakeTelegram(clock)
    live = dict(book_fetcher=order_book, now_fn=now)
    init_schema()
    with connect() as db, \
            mock.patch.object(sl, 'rest_get', side_effect=rest), mock.patch.object(sl, 'now_ms', side_effect=now), \
            mock.patch.object(tb, 'now_ms', side_effect=now), mock.patch.object(tb.time, 'sleep'), \
            mock.patch.object(sl.FundingCache, 'get', side_effect=lambda db=None, min_time_ms=None: fund[fund.funding_time_ms < clock['now']]), \
            mock.patch.object(rx, 'apply_realistic_entry', functools.partial(rx.apply_realistic_entry, **live)), \
            mock.patch.object(rx, 'apply_realistic_exit', functools.partial(rx.apply_realistic_exit, **live)), \
            mock.patch.object(tb.Notifier, 'check_health'), mock.patch.object(tb.Notifier, 'daily'):
        db.execute('TRUNCATE strategy_trades, strategy_state, telegram_messages, outbox, signal_events, observations, raw_events CASCADE')
        events = load_market(db, end - 28 * DAY, end, d5)

        def workers():
            bot = tb.Telegram('TEST:TOKEN', httpx.Client(transport=httpx.MockTransport(server)))
            return sl.Strategy(db, sl.Settings()), tb.Notifier(db, bot, 'test-chat')

        strat, notifier = workers()
        hours, restarts, t = 0, 0, start
        while t <= end + 10 * H:
            clock['now'] = t + 45_000                                    # 45 s after each 5m close, about the live decision delay
            if t <= end:
                for hour in strat.pending_hours():
                    if hour >= start:
                        assert strat.run_hour(hour) is not None, f'no decision for {hour}'
                        hours += 1
            strat.manage()
            open_now = db.execute("SELECT count(*) n FROM strategy_trades WHERE status='OPEN'").fetchone()['n']
            if open_now >= 3 and not restarts:
                strat, notifier = workers()                              # both containers restart with trades open
                restarts, server.down = 1, 3                             # and Telegram answers 502 three times
            notifier.cycle(with_commands=False)
            t += M5
        signals = [r['payload'] for r in db.execute('SELECT payload FROM signal_events ORDER BY event_time_ms')]
        trades = db.execute('SELECT * FROM strategy_trades ORDER BY hour_open_ms').fetchall()
        sent = {r['dedup_key']: r['telegram_message_id'] for r in db.execute('SELECT * FROM telegram_messages')}
        outbox = db.execute("SELECT count(*) n FROM outbox WHERE dedup_key LIKE 'strategy:%%'").fetchone()['n']
        equity = db.execute('SELECT equity FROM strategy_state').fetchone()['equity']
        site = public_site.build(db)
    site_text = json.dumps(site, default=str)

    from assistant import explain
    from assistant.config import Settings as AssistantSettings
    from assistant.store import PgStore
    store = PgStore(url, 'strategy_h1_v2')
    store.init_schema()
    explained = [explain.explain_trade(store, AssistantSettings(), None, x['trade_id'], force=True) for x in trades]

    by_id = {m['id']: m for m in server.messages}
    good = [s for s in signals if s['decision']['good']]
    taken = [s for s in good if s['decision']['admitted']]
    side = lambda x: 'LONG' if x['side'] > 0 else 'SHORT'                                                   # noqa: E731
    texts = [m['text'] for m in server.messages]
    checks = {
        'every hour has one decision': hours == len(signals) == (end - start) // H + 1,
        'every accepted signal became one order': sorted(s['signal_id'] for s in taken) == sorted(x['trade_id'] for x in trades),
        'every signal is in the outbox for Kafka': outbox == len(signals),
        'every order was filled and closed': bool(trades) and all(x['status'] in DONE for x in trades),
        'one open message per order, with its direction': all(side(x) in by_id[sent['open:' + x['trade_id']]]['text'] for x in trades),
        'one close message per order, replying to its open message': all(
            by_id[sent['close:' + x['trade_id']]]['reply_to'] == sent['open:' + x['trade_id']] for x in trades),
        'no message lost or sent twice': len(server.messages) == len(sent) == 2 * len(trades) + len(good) - len(taken)
        and len(set(texts)) == len(texts),
        'restart and Telegram error happened with trades open': restarts == 1 and server.failed == 3,
        'assistant explains every order': all(e and side(x) in e['text'] and f"{x['r_net']:+.2f}R" in e['text'] for e, x in zip(explained, trades)),
        'public record lists every order': site['summary']['closed'] == len(trades) if 'closed' in site['summary'] else str(len(trades)) in site_text,
    }
    out = {'period_utc': [START, END], 'market_events_loaded': events, 'hours_decided': hours, 'signals': len(good), 'orders': len(trades),
           'signals_not_traded': len(good) - len(taken), 'results': pd.Series([x['status'] for x in trades]).value_counts().to_dict(),
           'total_r_net': round(sum(x['r_net'] for x in trades), 4), 'final_equity': round(float(equity), 6),
           'telegram_messages': len(server.messages), 'telegram_errors_injected': server.failed,
           'realistic_exec': realistic, 'checks': checks,
           'passed': all(checks.values())}
    if not realistic:                                                    # the same trades as the offline backtest of these hours
        ref = pd.read_csv(ART / '1h_strategy_v2' / 'exp_shadow_dev_blend' / 'trades.csv')
        ref = ref[(ref.blend == 'deployed') & ref.t_ns.between((start - H) * 1_000_000, end * 1_000_000)].sort_values('t_ns')
        same = len(ref) == len(trades) and all(
            int(b.t_ns) // 1_000_000 == int(x['hour_open_ms']) and b.result.upper() == x['status'] and abs(b.R - x['r_net']) < 1e-6
            for b, x in zip(ref.itertuples(), trades))
        checks['orders equal the offline backtest'] = same
        out.update(backtest_orders=len(ref), passed=all(checks.values()),
                   max_abs_r_difference=max((abs(b.R - x['r_net']) for b, x in zip(ref.itertuples(), trades)), default=None))
    return {**out, 'messages': server.messages}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--realistic', action='store_true')
    r = run(ap.parse_args().realistic)
    folder = ART / 'e2e_signal_path'
    folder.mkdir(parents=True, exist_ok=True)
    tag = '_realistic' if r['realistic_exec'] else ''
    messages = r.pop('messages')
    (folder / f'messages{tag}.txt').write_text('\n\n'.join(
        f"#{m['id']} {pd.Timestamp(m['at'], unit='ms'):%Y-%m-%d %H:%M:%S} UTC reply_to={m['reply_to']}\n{m['text']}" for m in messages), encoding='utf-8')
    (folder / f'summary{tag}.json').write_text(json.dumps(r, indent=2), encoding='utf-8')
    print(json.dumps(r, indent=2))
    sys.exit(0 if r['passed'] else 1)


if __name__ == '__main__':
    main()

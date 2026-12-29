import unittest
from unittest import mock

import httpx

from pipeline.telegram_bot import (H1, Telegram, TelegramError, fmt_dur, format_close, format_open, format_skipped,
                                   format_summary, summarize)

T0 = 1_760_000_000_000 // H1 * H1


def trade(side=1, status='OPEN', r=None):
    e = 60_000.0
    b = 0.012
    return {'trade_id': 'tr1', 'signal_id': 'sig1', 'hour_open_ms': T0, 'side': side, 'b_pct': b,
            'status': status, 'entry_ms': T0 + H1 + 120_000, 'entry': e,
            'tp': e * (1 + side * b), 'sl': e * (1 - side * b),
            'exit_price': e * (1 + side * b) if status == 'TP' else None,
            'exit_close_ms': T0 + 5 * H1, 'r_gross': r, 'r_net': None if r is None else r - 0.111,
            'equity_after': 1.0123, 'state': {'slippage_r': -0.02, 'maker': True},
            'params': {'fee_maker': 0.0002, 'fee_taker': 0.0005, 'sl_mult': 1.0, 'max_hold_h': 9}}


EV = {'source': 'strategy_h1_v2', 'hour_open_ms': T0,
      'signal': {'p_touch': 0.71, 'p_up': 0.62, 'conf': 0.12},
      'decision': {'good': True, 'side': 'LONG', 'admitted': False, 'skip_reason': 'max_positions'}}


class FormatTests(unittest.TestCase):
    def test_open_message(self):
        text = format_open(trade(), EV, 7, open_count=3, equity=1.05)
        self.assertIn('LONG BTCUSDT', text)
        self.assertIn('60,000.0', text)
        self.assertIn('+1.20%', text)                 # TP = 1b
        self.assertIn('-1.20%', text)                 # SL = 1b
        self.assertIn('max hold 9h', text)
        self.assertIn('limit (maker)', text)
        self.assertIn('p_touch 0.71', text)
        self.assertIn('3 open orders', text)
        self.assertIn('×1.050', text)

    def test_short_open_levels(self):
        text = format_open(trade(side=-1), EV, 7)
        self.assertIn('SHORT', text)
        self.assertIn('-1.20%', text)
        self.assertIn('+1.20%', text)

    def test_close_message(self):
        text = format_close(trade(status='TP', r=1.3333), 7)
        self.assertIn('TP', text)
        self.assertIn('+1.33R', text)
        self.assertIn('after fees +1.22R', text)
        self.assertIn('held 3h 58m', text)
        anomaly = format_close(dict(trade(status='ANOMALY', r=-0.4), exit_price=59_900.0), 7)
        self.assertIn('Fast exit', anomaly)

    def test_skipped_and_summary(self):
        self.assertIn('maximum number of orders already open', format_skipped(EV, 7))
        st = summarize([dict(status='TP', r_net=1.2), dict(status='SL', r_net=-1.1), dict(status='ANOMALY', r_net=-0.3)])
        self.assertEqual((st['n'], st['wins'], st['tp'], st['sl'], st['anomaly']), (3, 1, 1, 1, 1))
        self.assertIn('-0.20R', format_summary('7 days', st))
        self.assertEqual(format_summary('x', summarize([])), 'x: no orders closed yet.')

    def test_duration(self):
        self.assertEqual(fmt_dur(45 * 60_000), '45m')
        self.assertEqual(fmt_dur(26 * 3_600_000), '1d 2h')

    def test_side_drift_detector(self):
        from pipeline.telegram_bot import side_drift_status
        self.assertFalse(side_drift_status([1] * 10)['drifted'])
        self.assertFalse(side_drift_status([1] * 12 + [-1] * 8)['drifted'])
        d = side_drift_status([-1] * 17 + [1] * 3)
        self.assertTrue(d['drifted'])
        self.assertEqual(d['dominant'], 'SHORT')
        self.assertAlmostEqual(d['long_share'], 0.15)

    def test_bundle_quarter_status(self):
        from datetime import datetime, timezone
        from pipeline.telegram_bot import bundle_quarter_status
        dec19 = int(datetime(2026, 12, 19, tzinfo=timezone.utc).timestamp() * 1000)
        jan02 = int(datetime(2027, 1, 2, tzinfo=timezone.utc).timestamp() * 1000)
        self.assertFalse(bundle_quarter_status('2026Q4', dec19)['expired'])
        st = bundle_quarter_status('2026Q4', jan02)
        self.assertTrue(st['expired'])
        self.assertEqual(st['current_quarter'], '2027Q1')

    def test_cycle_isolates_step_failures(self):
        from pipeline.telegram_bot import Notifier
        notifier = Notifier(db=mock.MagicMock(), bot=mock.MagicMock(), chat_id='1')
        notifier.push_opened = mock.MagicMock(side_effect=RuntimeError('boom'))
        notifier.push_closed = mock.MagicMock(return_value=2)
        notifier.push_skipped = mock.MagicMock(return_value=0)
        notifier.check_health = mock.MagicMock()
        notifier.daily = mock.MagicMock()
        notifier.commands = mock.MagicMock(side_effect=RuntimeError('updates_down'))
        out = notifier.cycle(with_commands=True)
        self.assertEqual(out['closed'], 2)
        self.assertEqual(out['step_errors'], 2)
        notifier.check_health.assert_called_once()
        notifier.daily.assert_called_once()

    def test_assistant_health_status(self):
        from pipeline.telegram_bot import assistant_health_status
        ok = assistant_health_status(45.0, 50_000, 400_000, {'llm_calls': 10, 'llm_errors': 0, 'numcheck_fails': 1, 'blocked': 2})
        self.assertFalse(ok['hb_bad'])
        self.assertFalse(ok['budget_bad'])
        self.assertFalse(ok['error_bad'])
        self.assertFalse(ok['abuse_bad'])

        bad = assistant_health_status(420.0, 340_000, 400_000, {'llm_calls': 8, 'llm_errors': 3, 'numcheck_fails': 3, 'blocked': 12})
        self.assertTrue(bad['hb_bad'])
        self.assertTrue(bad['budget_bad'])
        self.assertTrue(bad['error_bad'])
        self.assertTrue(bad['abuse_bad'])
        self.assertAlmostEqual(bad['budget_pct'], 0.85)
        self.assertAlmostEqual(bad['numcheck_fail_rate_1h'], 0.375)

        # Missing heartbeat and high numcheck failure rate without API errors
        nc_only = assistant_health_status(None, 0, 400_000, {'llm_calls': 5, 'llm_errors': 0, 'numcheck_fails': 2, 'blocked': 0})
        self.assertTrue(nc_only['hb_bad'])
        self.assertTrue(nc_only['error_bad'])


class ClientTests(unittest.TestCase):
    def test_retry_on_flood_limit_and_no_token_in_error(self):
        calls = []

        def handler(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(429, json={'ok': False, 'parameters': {'retry_after': 0}})
            return httpx.Response(200, json={'ok': True, 'result': {'message_id': 7}})
        bot = Telegram('SECRET', client=httpx.Client(transport=httpx.MockTransport(handler)))
        with mock.patch('pipeline.telegram_bot.time.sleep'):
            self.assertEqual(bot.send('1', 'hi'), 7)
        self.assertEqual(len(calls), 2)
        bad = Telegram('SECRET', client=httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(400, json={'ok': False, 'description': 'Bad Request'}))))
        with self.assertRaises(TelegramError) as ctx:
            bad.send('1', 'hi')
        self.assertNotIn('SECRET', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()

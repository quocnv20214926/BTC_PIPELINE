"""Unit tests for pipeline.realistic_exec (Order Book VWAP slippage + real funding settlement)."""
from __future__ import annotations

import math
import unittest

import pandas as pd

from pipeline import realistic_exec as rx
from pipeline import strategy_exec as sx


class RealisticExecTests(unittest.TestCase):
    def setUp(self):
        self.p = sx.ExecParams()
        self.book_data = {
            'bids': [(59999.0, 0.5), (59998.0, 0.5), (59995.0, 1.0), (59990.0, 5.0)],
            'asks': [(60001.0, 0.5), (60002.0, 0.5), (60005.0, 1.0), (60010.0, 5.0)],
            'ts_ms': 1_797_573_660_000,
        }

    def test_vwap_fill_walks_levels(self):
        # 1.5 BTC across 0.5@60001 + 0.5@60002 + 0.5@60005 = 90004 / 1.5 = 60002.6667
        res = rx.vwap_fill(self.book_data['asks'], 1.5)
        self.assertAlmostEqual(res['vwap'], (0.5 * 60001 + 0.5 * 60002 + 0.5 * 60005) / 1.5, places=6)
        self.assertEqual(res['levels_used'], 3)
        self.assertFalse(res['partial'])
        self.assertGreater(res['impact_bps'], 0.0)

    def test_market_entry_applies_live_orderbook_vwap_for_100k_account(self):
        # 1% of $100,000 = $1,000 risk; b = 0.01 -> notional = $100,000 -> ~1.6667 BTC
        t = sx.Trade(trade_id='t1', signal_id='s1', hour_open_ms=1_797_570_000_000, side=1, b=0.01)
        sx.open_trade(t, 1_797_573_600_000, 60000.0, self.p, equity=1.0, maker=False, entry_ref=60000.0)
        bar = sx.Bar(1_797_573_600_000, 1_797_573_660_000, 60000.0, 60010.0, 59990.0, 60000.0)

        rx.apply_realistic_entry(t, bar, self.p, 100_000.0, book_fetcher=lambda: self.book_data,
                                 now_fn=lambda: 1_797_573_665_000)

        self.assertEqual(t.extra['entry_book']['mode'], 'orderbook_vwap')
        self.assertGreater(t.entry, 60001.0)
        self.assertAlmostEqual(t.extra['notional_usd'], 100_000.0, places=2)
        self.assertAlmostEqual(t.tp, t.entry * math.exp(0.01), places=6)
        self.assertAlmostEqual(t.sl, t.entry * math.exp(-0.01), places=6)

    def test_stale_bar_skips_live_orderbook(self):
        t = sx.Trade(trade_id='t2', signal_id='s2', hour_open_ms=1_797_570_000_000, side=1, b=0.01)
        sx.open_trade(t, 1_797_573_600_000, 60000.0, self.p, equity=1.0, maker=False, entry_ref=60000.0)
        bar = sx.Bar(1_797_573_600_000, 1_797_573_660_000, 60000.0, 60010.0, 59990.0, 60000.0)

        called = {'n': 0}

        def fetcher():
            called['n'] += 1
            return self.book_data

        rx.apply_realistic_entry(t, bar, self.p, 100_000.0, book_fetcher=fetcher,
                                 now_fn=lambda: 1_797_573_660_000 + 300_000)
        self.assertEqual(called['n'], 0)
        self.assertEqual(t.entry, 60000.0)
        self.assertEqual(t.extra['entry_book']['mode'], 'bar_fallback_stale')

    def test_exit_stop_loss_slippage_and_funding_reconcile_equity(self):
        # LONG enters at 60000, hits SL at 59403 -> book is at 59400/59395 -> exit worse than SL trigger + pays funding
        entry_ms = 1_797_573_600_000
        exit_bar = sx.Bar(entry_ms + 3_600_000, entry_ms + 3_660_000, 59500.0, 59510.0, 59350.0, 59400.0)
        t = sx.Trade(trade_id='t3', signal_id='s3', hour_open_ms=entry_ms - 3_600_000, side=1, b=0.01)
        sx.open_trade(t, entry_ms, 60000.0, self.p, equity=1.0, maker=True, entry_ref=60000.0)
        book = sx.Book(self.p, equity=1.0, trades=[t])
        self.assertTrue(sx.step(t, exit_bar, self.p))
        book._book(t, [])
        r_before = t.r_net
        eq_before = book.equity

        sl_book = {
            'bids': [(59395.0, 0.5), (59390.0, 2.0)],
            'asks': [(59405.0, 2.0)],
            'ts_ms': exit_bar.close_ms + 1000,
        }
        funding_df = pd.DataFrame({
            'funding_time_ms': [entry_ms + 1_800_000],
            'funding_rate': [0.0001],  # +0.01% -> LONG pays 0.0001 / 0.01 = -0.01 R
        })
        rx.apply_realistic_exit(t, exit_bar, self.p, book, 100_000.0, funding_df=funding_df,
                                book_fetcher=lambda: sl_book, now_fn=lambda: exit_bar.close_ms + 2000)

        self.assertLess(t.exit_price, t.sl)
        self.assertAlmostEqual(t.extra['funding_r'], -0.01, places=6)
        self.assertAlmostEqual(t.extra['funding_usd'], -10.0, places=2)
        self.assertLess(t.r_net, r_before)
        self.assertLess(book.equity, eq_before)
        self.assertAlmostEqual(book.equity, 1.0 + t.risk_frac * t.r_net, places=10)
        self.assertAlmostEqual(t.equity_after, book.equity, places=10)

    def test_short_receives_positive_funding(self):
        entry_ms = 1_797_573_600_000
        t = sx.Trade(trade_id='t4', signal_id='s4', hour_open_ms=entry_ms - 3_600_000, side=-1, b=0.01)
        t.entry_ms = entry_ms
        t.exit_close_ms = entry_ms + 7_200_000
        funding_df = pd.DataFrame({
            'funding_time_ms': [entry_ms + 1_800_000],
            'funding_rate': [0.0002],  # +0.02% -> SHORT receives +0.02 R
        })
        fr, evs = rx.compute_funding(t, self.p, funding_df)
        self.assertAlmostEqual(fr, 0.02, places=6)
        self.assertEqual(len(evs), 1)

    def test_funding_jitter_at_entry_hour_not_falsely_charged(self):
        # Binance often timestamps 08:00:00 funding as 08:00:00.002; a trade entering at 08:00:00.000 must NOT pay it
        entry_ms = 1_735_718_400_000  # 2025-01-01 08:00:00.000 UTC
        t = sx.Trade(trade_id='t5', signal_id='s5', hour_open_ms=entry_ms - 3_600_000, side=1, b=0.01)
        t.entry_ms = entry_ms
        t.exit_close_ms = entry_ms + 3_600_000
        funding_df = pd.DataFrame({
            'funding_time_ms': [entry_ms + 2],
            'funding_rate': [0.0003],
        })
        fr, evs = rx.compute_funding(t, self.p, funding_df)
        self.assertAlmostEqual(fr, 0.0, places=9)
        self.assertEqual(len(evs), 0)


if __name__ == '__main__':
    unittest.main()

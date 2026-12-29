"""Realistic paper execution layer for live forward-testing on Binance USD-M Futures.

Uses real Binance public order-book depth (/fapi/v1/depth) to simulate VWAP taker slippage
for a given account size (e.g. $100,000) and real settled funding rates for trades held
across 8h funding timestamps (00:00, 08:00, 16:00 UTC).

Controlled by STRATEGY_REALISTIC_EXEC=1 in strategy_live.py so deterministic backtest
replay and existing unit tests remain untouched when disabled (default 0).
"""

from __future__ import annotations

import logging
import math
from typing import Callable

import httpx
import pandas as pd

from . import strategy_exec as sx
from .core import now_ms

log = logging.getLogger(__name__)
REST = 'https://fapi.binance.com'
LIVE_BAR_MAX_AGE_MS = 90_000          # only apply live orderbook snapshot to recent live bars
SANITY_MAX_DEV = 0.01                 # 1% max deviation guard against anomalous snapshots


def fetch_orderbook(symbol: str = 'BTCUSDT', limit: int = 100, timeout: float = 5.0) -> dict | None:
    """Fetch live L2 order book snapshot from Binance USD-M Futures public REST."""
    try:
        r = httpx.get(f'{REST}/fapi/v1/depth', params={'symbol': symbol, 'limit': limit}, timeout=timeout)
        r.raise_for_status()
        d = r.json()
        bids = [(float(p), float(q)) for p, q in d.get('bids', [])]
        asks = [(float(p), float(q)) for p, q in d.get('asks', [])]
        if not bids or not asks:
            return None
        return {'bids': bids, 'asks': asks, 'ts_ms': int(d.get('E') or d.get('T') or now_ms())}
    except Exception as exc:  # noqa: BLE001 - never crash the live worker on a depth blip
        log.warning('realistic_exec: depth fetch failed: %s', exc)
        return None


def vwap_fill(levels: list[tuple[float, float]], qty_btc: float) -> dict:
    """Walk order-book levels to fill qty_btc and return VWAP, best price, depth impact (bps)."""
    if not levels or qty_btc <= 0:
        raise ValueError('levels must be non-empty and qty_btc > 0')
    best = float(levels[0][0])
    rem = float(qty_btc)
    cost = 0.0
    used = 0
    for price, size in levels:
        take = min(rem, float(size))
        if take <= 0:
            continue
        cost += take * float(price)
        rem -= take
        used += 1
        if rem <= 1e-12:
            break
    partial = rem > 1e-12
    if partial:
        cost += rem * float(levels[-1][0])
    vwap = cost / float(qty_btc)
    impact_bps = abs(vwap - best) / best * 10_000.0
    return {
        'best': best,
        'vwap': vwap,
        'qty_btc': round(float(qty_btc), 6),
        'levels_used': used,
        'impact_bps': round(impact_bps, 4),
        'partial': partial,
    }


def half_spread_bps(book: dict) -> float:
    best_bid, best_ask = book['bids'][0][0], book['asks'][0][0]
    mid = 0.5 * (best_bid + best_ask)
    if mid <= 0 or best_ask < best_bid:
        return 0.0
    return (best_ask - best_bid) / (2.0 * mid) * 10_000.0


def trade_notional_btc(t: sx.Trade, p: sx.ExecParams, account_usdt: float, ref_price: float) -> tuple[float, float]:
    """(notional_usd, qty_btc) for the trade given account_usdt and compounded risk_frac."""
    sp = sx.sl_pct(p, t.b)
    notional = float(t.risk_frac) * float(account_usdt) / sp
    qty_btc = notional / float(ref_price)
    return notional, qty_btc


def snap_funding_ms(ts_ms: int, tol_ms: int = 60_000) -> int:
    """Snap Binance funding settlement jitter (e.g. 08:00:00.002 -> 08:00:00.000) when within tol_ms of an exact hour."""
    t = int(ts_ms)
    nearest = ((t + 1_800_000) // 3_600_000) * 3_600_000
    return nearest if abs(t - nearest) <= tol_ms else t


def compute_funding(t: sx.Trade, p: sx.ExecParams, funding_df: pd.DataFrame | None) -> tuple[float, list[dict]]:
    """Compute real funding PnL in R for settlements in (entry_ms, exit_close_ms].
    LONG (+1) pays positive funding; SHORT (-1) receives positive funding.
    Timestamps within +-60s of an hour boundary are snapped to the exact hour to prevent 1-3 ms jitter errors."""
    if funding_df is None or funding_df.empty or t.entry_ms is None or t.exit_close_ms is None:
        return 0.0, []
    snapped = funding_df['funding_time_ms'].map(snap_funding_ms)
    mask = (snapped > int(t.entry_ms)) & (snapped <= int(t.exit_close_ms))
    hit = funding_df.loc[mask].copy()
    if hit.empty:
        return 0.0, []
    hit['snapped_ms'] = snapped.loc[mask]
    hit = hit.drop_duplicates('snapped_ms', keep='last')
    sp = sx.sl_pct(p, t.b)
    events = []
    total_rate = 0.0
    for r in hit.itertuples():
        fr = float(r.funding_rate)
        total_rate += fr
        events.append({'time_ms': int(r.snapped_ms), 'rate': fr})
    funding_r = (-int(t.side) * total_rate) / sp
    return float(funding_r), events


def apply_realistic_entry(
    t: sx.Trade,
    bar: sx.Bar,
    p: sx.ExecParams,
    account_usdt: float,
    book_fetcher: Callable[[], dict | None] = fetch_orderbook,
    now_fn: Callable[[], int] = now_ms,
) -> None:
    """Annotate position size in USD/BTC and apply live L2 order-book VWAP slippage to market taker entries."""
    if t.entry is None or t.risk_frac is None:
        return
    orig_entry = float(t.entry)
    notional, qty_btc = trade_notional_btc(t, p, account_usdt, orig_entry)
    t.extra['account_usdt'] = float(account_usdt)
    t.extra['notional_usd'] = round(notional, 2)
    t.extra['qty_btc'] = round(qty_btc, 6)
    t.extra['realistic_exec'] = True

    if t.extra.get('maker'):
        t.extra['entry_book'] = {'mode': 'limit_maker', 'qty_btc': round(qty_btc, 6), 'notional_usd': round(notional, 2)}
        return

    age_ms = now_fn() - int(bar.close_ms)
    if age_ms > LIVE_BAR_MAX_AGE_MS:
        t.extra['entry_book'] = {'mode': 'bar_fallback_stale', 'age_ms': int(age_ms)}
        return

    ob = book_fetcher()
    if not ob:
        t.extra['entry_book'] = {'mode': 'bar_fallback_no_depth'}
        return

    levels = ob['asks'] if t.side > 0 else ob['bids']
    fill = vwap_fill(levels, qty_btc)
    hs_bps = half_spread_bps(ob)
    vwap = fill['vwap']
    if abs(vwap - orig_entry) / orig_entry <= SANITY_MAX_DEV:
        new_entry = vwap
        mode = 'orderbook_vwap'
    else:
        adverse = (hs_bps + fill['impact_bps']) / 10_000.0
        new_entry = orig_entry * (1.0 + adverse) if t.side > 0 else orig_entry * (1.0 - adverse)
        mode = 'orderbook_impact_fallback'

    sp = sx.sl_pct(p, t.b)
    t.entry = float(new_entry)
    t.tp = t.entry * math.exp(t.side * p.tp_mult * t.b)
    t.sl = t.entry * math.exp(-t.side * p.sl_mult * t.b)
    t.extra['slippage_r'] = t.side * math.log(t.entry / t.entry_ref) / sp
    t.extra['qty_btc'] = round(notional / t.entry, 6)
    t.extra['entry_book'] = {
        'mode': mode,
        'bar_price': orig_entry,
        'fill_price': round(t.entry, 4),
        'best': fill['best'],
        'vwap': round(vwap, 4),
        'half_spread_bps': round(hs_bps, 4),
        'impact_bps': fill['impact_bps'],
        'slippage_vs_bar_bps': round(t.side * (t.entry - orig_entry) / orig_entry * 10_000.0, 4),
        'levels_used': fill['levels_used'],
        'ts_ms': ob['ts_ms'],
    }


def apply_realistic_exit(
    t: sx.Trade,
    bar: sx.Bar,
    p: sx.ExecParams,
    book: sx.Book,
    account_usdt: float,
    funding_df: pd.DataFrame | None = None,
    book_fetcher: Callable[[], dict | None] = fetch_orderbook,
    now_fn: Callable[[], int] = now_ms,
) -> None:
    """Apply live L2 order-book exit slippage (SL / TIMEOUT) + real 8h funding settlement and reconcile Book equity."""
    if t.entry is None or t.exit_price is None or t.risk_frac is None or t.r_net is None:
        return
    old_r_net = float(t.r_net)
    sp = sx.sl_pct(p, t.b)
    orig_exit = float(t.exit_price)
    notional, qty_btc = trade_notional_btc(t, p, account_usdt, t.entry)
    t.extra['account_usdt'] = float(account_usdt)
    t.extra['notional_usd'] = round(notional, 2)
    t.extra['qty_btc'] = round(qty_btc, 6)
    t.extra['realistic_exec'] = True

    if t.status in ('SL', 'TIMEOUT'):
        age_ms = now_fn() - int(bar.close_ms)
        if age_ms <= LIVE_BAR_MAX_AGE_MS:
            ob = book_fetcher()
            if ob:
                levels = ob['bids'] if t.side > 0 else ob['asks']      # opposite side to close position
                fill = vwap_fill(levels, qty_btc)
                hs_bps = half_spread_bps(ob)
                vwap = fill['vwap']
                adverse = (hs_bps + fill['impact_bps']) / 10_000.0
                if t.status == 'TIMEOUT':
                    if abs(vwap - orig_exit) / orig_exit <= SANITY_MAX_DEV:
                        new_exit = vwap
                        mode = 'orderbook_vwap'
                    else:
                        new_exit = orig_exit * (1.0 - adverse) if t.side > 0 else orig_exit * (1.0 + adverse)
                        mode = 'orderbook_impact_fallback'
                else:  # SL (stop-market): never improve upon stop trigger; apply adverse book impact or worse live VWAP
                    px_impact = orig_exit * (1.0 - adverse) if t.side > 0 else orig_exit * (1.0 + adverse)
                    if abs(vwap - orig_exit) / orig_exit <= SANITY_MAX_DEV:
                        new_exit = min(px_impact, vwap) if t.side > 0 else max(px_impact, vwap)
                        mode = 'orderbook_stop_market'
                    else:
                        new_exit = px_impact
                        mode = 'orderbook_stop_impact'
                t.exit_price = float(new_exit)
                t.extra['exit_book'] = {
                    'mode': mode,
                    'bar_price': orig_exit,
                    'fill_price': round(t.exit_price, 4),
                    'best': fill['best'],
                    'vwap': round(vwap, 4),
                    'half_spread_bps': round(hs_bps, 4),
                    'impact_bps': fill['impact_bps'],
                    'slippage_vs_bar_bps': round(-t.side * (t.exit_price - orig_exit) / orig_exit * 10_000.0, 4),
                    'levels_used': fill['levels_used'],
                    'ts_ms': ob['ts_ms'],
                }
            else:
                t.extra['exit_book'] = {'mode': 'bar_fallback_no_depth'}
        else:
            t.extra['exit_book'] = {'mode': 'bar_fallback_stale', 'age_ms': int(age_ms)}

    t.r_gross = float(t.side * math.log(t.exit_price / t.entry) / sp)
    funding_r, f_events = compute_funding(t, p, funding_df)
    t.extra['funding_events'] = f_events
    t.extra['funding_r'] = round(funding_r, 6)
    t.extra['funding_usd'] = round(float(t.risk_frac) * float(account_usdt) * funding_r, 2)

    t.r_net = float(t.r_gross - sx.fee_r(p, t) + funding_r)
    delta_r = t.r_net - old_r_net
    if delta_r != 0.0:
        book.equity += float(t.risk_frac) * delta_r
        t.equity_after = book.equity

    t.extra['pnl_usd'] = round(float(t.risk_frac) * float(account_usdt) * t.r_net, 2)
    t.extra['equity_usd'] = round(float(t.equity_after) * float(account_usdt), 2)

"""Are paper fills right? Orders placed every 5 minutes (both sides) on a week of real data, filled three ways:
  1m    the live executor on the 1m candles the collector stored (start = D + 1 minute, as a decision made at D + 45 s),
  5m    the backtest convention on 5m candles,
  tick  the same order rules applied to every aggregated market trade (data.binance.vision), the reference.
Also compares the stored 1m candles with candles rebuilt from the trades.

    python -m system_eval.audit_orders TICK_DIR
Reads artifacts/latency_audit/market/candles_{1m,5m}.csv; writes orders.csv and orders_report.txt next to them.
Orders overlap in time, so they are not independent samples; the figures describe agreement, not a strategy result.
"""
from __future__ import annotations

import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import strategy_exec as sx
from system_eval import measures as m

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts' / 'latency_audit' / 'market'
M1, M5, H = 60_000, 300_000, 3_600_000
P = sx.ExecParams()                       # the locked values: tp = sl = 1b, pullback 0.05b within 10 min, 8 h


def load_ticks(folder: Path):
    t, p = [], []
    for f in sorted(folder.glob('BTCUSDT-aggTrades-*.zip')):
        with zipfile.ZipFile(f) as z:
            d = pd.read_csv(z.open(z.namelist()[0]), usecols=['price', 'transact_time'])
        t.append(d.transact_time.to_numpy(np.int64))
        p.append(d.price.to_numpy(np.float64))
        print(f.name, len(d), flush=True)
    t, p = np.concatenate(t), np.concatenate(p)
    assert (np.diff(t) >= 0).all(), 'trades are not in time order'
    return t, p


def run_candles(bars: dict, D: int, start: int, side: int, b: float, ref: float, step: int):
    t = sx.Trade('x', 'x', D - H, side, b)
    t.extra.update(start_ms=start, ref=ref)
    for open_ms in range(start - start % step, D + 10 * H + 10 * step, step):
        x = bars.get(open_ms)
        if x is None:
            continue
        bar = sx.Bar(open_ms, open_ms + step, *x)
        if t.status == 'PENDING':
            sx.try_fill(t, bar, P, 1.0)
        if t.status == 'OPEN' and sx.step(t, bar, P):
            break
    return t


def run_ticks(ticks, D: int, start: int, side: int, b: float, ref: float):
    T, price = ticks
    window = slice(np.searchsorted(T, start), np.searchsorted(T, start + 20 * M1))
    fill = m.tick_entry((T[window], price[window]), D, start, side, b, ref, P)
    if fill is None:
        return None
    when, entry, maker = fill
    tp, sl = entry * math.exp(side * P.tp_mult * b), entry * math.exp(-side * P.sl_mult * b)
    deadline = when - when % M1 + P.max_hold_h * H
    hold = slice(np.searchsorted(T, when), np.searchsorted(T, deadline))
    hit = m.tick_first_level((T[hold], price[hold]), when, side, tp, sl)
    fee = ((P.fee_maker if maker else P.fee_taker) + P.fee_taker) / b
    if hit:
        status, exit_ms = hit
        px = price[np.searchsorted(T, exit_ms)] if status == 'SL' else tp
        if status == 'SL' and side * (px - sl) > 0:      # several trades share the millisecond
            px = sl
    else:
        status, exit_ms, px = 'TIMEOUT', int(T[hold.stop - 1]), price[hold.stop - 1]
    gross = 1.0 if status == 'TP' else side * math.log(px / entry) / b
    return {'status': status, 'entry_ms': when, 'entry': entry, 'maker': maker, 'exit_ms': exit_ms, 'r_net': gross - fee}


def main(tick_dir: str):
    ticks = load_ticks(Path(tick_dir))
    T, price = ticks
    c = {tf: pd.read_csv(OUT / f'candles_{tf}.csv') for tf in ('1m', '5m')}
    bars = {tf: {int(r.open_ms): (r.o, r.h, r.l, r.c) for r in d.itertuples()} for tf, d in c.items()}
    lines = []

    def say(*x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    lo, hi = (int(T[0]) // M1 + 1) * M1, int(T[-1]) // M1 * M1
    say(f'trades: {len(T):,} from {pd.Timestamp(T[0], unit="ms")} to {pd.Timestamp(T[-1], unit="ms")} UTC')

    # ---------------------------------------------------------------- stored candles against the trades
    minute = T // M1
    first = np.flatnonzero(np.r_[True, minute[1:] != minute[:-1]])
    rebuilt = pd.DataFrame({'open_ms': minute[first] * M1, 'o': price[first], 'h': np.maximum.reduceat(price, first),
                            'l': np.minimum.reduceat(price, first), 'c': price[np.r_[first[1:], len(T)] - 1]})
    rebuilt = rebuilt[(rebuilt.open_ms >= lo) & (rebuilt.open_ms < hi)]
    j = rebuilt.merge(c['1m'], on='open_ms', suffixes=('_trades', '_stored'), how='left')
    say(f'\n== 1m candles: {len(j)} minutes with trades, missing in the database {int(j.o_stored.isna().sum())}')
    for k in 'ohlc':
        d = (j[f'{k}_stored'] - j[f'{k}_trades']).abs() / j[f'{k}_trades'] * 1e4
        say(f'   {k}: identical {np.mean(d < 1e-9) * 100:.2f}%   max difference {d.max():.3f} bp')

    # ---------------------------------------------------------------- orders
    rng = np.random.default_rng(2026)
    rows = []
    for D in range((lo // M5 + 1) * M5, hi - 10 * H, M5):
        if D not in bars['5m']:
            continue
        ref = bars['5m'][D][0]
        b = float(rng.uniform(0.008, 0.018))
        for side in (1, -1):
            res = {'1m': run_candles(bars['1m'], D, D + M1, side, b, ref, M1),
                   '5m': run_candles(bars['5m'], D, D, side, b, ref, M5),
                   'tick': run_ticks(ticks, D, D + M1, side, b, ref),
                   'tick0': run_ticks(ticks, D, D, side, b, ref)}
            if any(v is None for v in res.values()) or any(res[k].status in ('PENDING', 'OPEN') for k in ('1m', '5m')):
                continue
            row = {'D': D, 'side': side, 'b': b}
            for k, v in res.items():
                get = (lambda f: v[f]) if isinstance(v, dict) else (
                    lambda f: v.extra['maker'] if f == 'maker' else getattr(v, f))
                for f in ('status', 'entry_ms', 'entry', 'maker', 'exit_ms', 'r_net'):
                    row[f'{f}_{k}'] = get(f)
            row['gapped_1m'] = bool(res['1m'].extra['maker'] and not res['1m'].extra['intrabar'])
            rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / 'orders.csv', index=False)
    say(f'\n== {len(R)} orders')
    for a, ref_name, label in (('1m', 'tick', 'live executor (1m) against trades'),
                               ('5m', 'tick0', 'backtest convention (5m) against trades, same start'),
                               ('1m', '5m', 'live (1m) against backtest (5m)')):
        same_type = R[f'maker_{a}'] == R[f'maker_{ref_name}']
        same_minute = (R[f'entry_ms_{a}'] // M1 == R[f'entry_ms_{ref_name}'] // M1)
        worse = R.side * np.log(R[f'entry_{a}'] / R[f'entry_{ref_name}']) * 1e4
        dr = R[f'r_net_{a}'] - R[f'r_net_{ref_name}']
        same = R[f'status_{a}'] == R[f'status_{ref_name}']
        say(f'\n-- {label}')
        say(f'   same fill type {same_type.mean() * 100:.2f}%   same entry minute {same_minute.mean() * 100:.2f}%')
        say(f'   entry price minus reference, bp, + = worse for the order: mean {worse.mean():+.4f}  '
            f'median {worse.median():+.4f}  |diff|>1bp {(worse.abs() > 1).mean() * 100:.2f}%  max {worse.abs().max():.2f}')
        say(f'   same exit status {same.mean() * 100:.2f}%   |R diff|>0.05: {(dr.abs() > 0.05).mean() * 100:.2f}%   '
            f'mean R {R[f"r_net_{a}"].mean():+.4f} vs {R[f"r_net_{ref_name}"].mean():+.4f} (difference {dr.mean():+.4f})')
        say(pd.crosstab(R[f'status_{a}'], R[f'status_{ref_name}'], rownames=[a], colnames=[ref_name]).to_string())
    g = R[R.gapped_1m]
    say(f'\n== fills "at the open, beyond the limit", booked as maker: {len(g)} of {len(R)} ({len(g) / len(R) * 100:.1f}%)')
    say(f'   a real limit order sent after the price passed it would pay the taker fee: '
        f'{(P.fee_taker - P.fee_maker) * 1e4:.0f} bp = {((P.fee_taker - P.fee_maker) / g.b).mean():.4f} R per such order, '
        f'{((P.fee_taker - P.fee_maker) / g.b).sum() / len(R):.4f} R averaged over all orders')
    say('\nfill types (1m): ' + str({'limit inside a minute': round(float((R.maker_1m & ~R.gapped_1m).mean()), 3),
                                    'at the open beyond the limit': round(float(R.gapped_1m.mean()), 3),
                                    'market after 10 min': round(float((~R.maker_1m.astype(bool)).mean()), 3)}))
    (OUT / 'orders_report.txt').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1])

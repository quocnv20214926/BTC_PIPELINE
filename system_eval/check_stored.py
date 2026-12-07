"""Are values stored right after a close already final? The collector keeps the FIRST accepted copy of a period, and the
post-close fetch asks only seconds after it. Compares what a stack stored (non-backfill rows) with a fresh REST download.

    python -m system_eval.check_stored STORED.csv
STORED.csv: kind, mode, period_start_ms, data (JSON), exported from observations (timeframe 5m)."""
from __future__ import annotations

import json
import sys
import time

import httpx
import pandas as pd

REST = 'https://fapi.binance.com'
KLINES = {'candle': ('/fapi/v1/klines', ('open', 'high', 'low', 'close', 'volume')),
          'premium': ('/fapi/v1/premiumIndexKlines', ('open', 'high', 'low', 'close'))}
METRICS = {'oi': ('/futures/data/openInterestHist', 'sumOpenInterest'),
           'ratio': ('/futures/data/globalLongShortAccountRatio', 'longShortRatio'),
           'top_ratio': ('/futures/data/topLongShortPositionRatio', 'longShortRatio'),
           'top_acct_ratio': ('/futures/data/topLongShortAccountRatio', 'longShortRatio')}


def main(path: str):
    d = pd.read_csv(path)
    d = d[d['mode'] != 'backfill']
    for kind, g in d.groupby('kind'):
        if kind not in KLINES and kind not in METRICS:
            continue
        lo, hi = int(g.period_start_ms.min()), int(g.period_start_ms.max())
        if kind in KLINES:
            url, fields = KLINES[kind]
            rows = httpx.get(REST + url, params={'symbol': 'BTCUSDT', 'interval': '5m', 'startTime': lo,
                                                 'endTime': hi + 299_999, 'limit': 1500}, timeout=25).json()
            now = {int(r[0]): {f: float(r[i + 1]) for i, f in enumerate(fields)} for r in rows}
        else:
            url, field = METRICS[kind]
            rows = httpx.get(REST + url, params={'symbol': 'BTCUSDT', 'period': '5m', 'startTime': lo + 300_000,
                                                 'endTime': hi + 300_000, 'limit': 500}, timeout=25).json()
            now = {int(r['timestamp']) - 300_000: {field: float(r[field])} for r in rows}
        n = differ = 0
        worst = 0.0
        for _, r in g.iterrows():
            fresh = now.get(int(r.period_start_ms))
            if fresh is None:
                continue
            stored = json.loads(r.data)
            gap = max(abs(float(stored[f]) - v) / max(abs(v), 1e-9) for f, v in fresh.items())
            n += 1
            differ += gap > 1e-9
            worst = max(worst, gap)
        print(f'{kind:16s} stored rows compared {n:4d}   differ from today\'s REST {differ:4d}   largest relative gap {worst:.2e}')
        time.sleep(0.3)


if __name__ == '__main__':
    main(sys.argv[1])

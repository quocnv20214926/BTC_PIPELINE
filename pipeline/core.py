import hashlib
import json
import os
import time
import uuid
from decimal import Decimal

# Timeframe length in milliseconds. Every timestamp in the pipeline uses
# this same unit to avoid mixing seconds and milliseconds when aligning data.
INTERVALS = {'1m': 60_000, '5m': 300_000, '15m': 900_000, '1h': 3_600_000}
# Signal source of the H1 strategy (signal_events.source, strategy_trades.source).
STRATEGY_SOURCE = 'strategy_h1_v2'
# Binance Futures only publishes the global long/short and taker buy/sell
# series from the 5m period upward. Therefore 1m only has kline data (klines already
# contain taker-buy volume), while the other timeframes keep the previous three sources.
KINDS_BY_TIMEFRAME = {
    '1m': ('candle',),
    '5m': ('candle', 'ratio', 'taker'),
    '15m': ('candle', 'ratio', 'taker'),
    '1h': ('candle', 'ratio', 'taker'),
}
# The sources that are COLLECTED (written to observations). KINDS_BY_TIMEFRAME above is still
# the sources joined to build feature windows, so adding a new source does not
# change the existing feature_sets. New sources:
#   top_ratio : top trader long/short position ratio (topLongShortPositionRatio)
#   oi        : historical open interest (openInterestHist) - Binance only keeps ~30 days,
#               so it must be recorded continuously to get long-term data
#   funding   : settled funding rate (every 8h), stored under timeframe '1h' (period ending at the settlement hour)
#   top_acct_ratio : top trader long/short ACCOUNT ratio (topLongShortAccountRatio)
#   premium   : 5m premium index klines (premiumIndexKlines)
# The H1 strategy (pipeline/strategy_live.py) uses 5m: oi, top_acct_ratio, top_ratio, ratio, premium.
COLLECT_KINDS_BY_TIMEFRAME = {
    '1m': ('candle',),
    '5m': ('candle', 'ratio', 'taker', 'top_ratio', 'top_acct_ratio', 'oi', 'premium'),
    '15m': ('candle', 'ratio', 'taker', 'top_ratio', 'oi'),
    '1h': ('candle', 'ratio', 'taker', 'top_ratio', 'oi', 'funding'),
}
# Metrics are timestamped at the END of the period: the value is assigned to the period ending
# at the timestamp (only known after that moment -> no look-ahead).
END_STAMPED_KINDS = ('ratio', 'top_ratio', 'top_acct_ratio', 'oi')
# Source in the form of a Binance kline array ([open_time, open, high, low, close, ...]).
KLINE_KINDS = ('candle', 'premium')
METRIC_FIELDS = {
    'ratio': ('longShortRatio', 'longAccount', 'shortAccount'),
    'top_ratio': ('longShortRatio', 'longAccount', 'shortAccount'),
    'top_acct_ratio': ('longShortRatio', 'longAccount', 'shortAccount'),
    'taker': ('buySellRatio', 'buyVol', 'sellVol'),
    'oi': ('sumOpenInterest', 'sumOpenInterestValue'),
    'funding': ('fundingRate', 'markPrice'),
}
# These constants are identifiers shared between producer, consumer and DB.
INSTRUMENT = 'binance:usdm:BTCUSDT'
RAW = 'market.raw.v1'
READY = 'features.ready.v1'
DLQ = 'market.dlq.v1'
MODEL_SIGNALS = 'signals.model.v1'
# VERSION goes into the event/window ID so that a schema change produces a new
# identifier instead of silently overwriting data created by the old version.
VERSION = 'raw-window-v1'


def env(name, default, cast=str):
    """Environment variable with a default; an empty value counts as missing."""
    v = os.getenv(name)
    return cast(default if v in (None, '') else v)


def env_bool(name, default):
    return env(name, default).strip().lower() in ('1', 'true', 'yes', 'on')


def now_ms():
    # time.time_ns() gives higher resolution; divide by one million to return a
    # Unix timestamp in milliseconds, consistent with Binance and the PostgreSQL schema.
    return time.time_ns() // 1_000_000


def canonical(value):
    # The stable JSON representation is the hash input. Fixed sort keys and separators
    # ensure the same content always yields the same string regardless of the original dict order.
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def number(value):
    # Decimal avoids float error when handling prices, volumes and ratios. The normalized
    # string is stored in the event so hashes and results stay consistent across sources.
    n = Decimal(str(value))
    if not n.is_finite():
        raise ValueError('non-finite number')
    return format(n.normalize(), 'f')


def envelope(kind, tf, start, data, source, mode, raw, received=None):
    # The envelope is the common contract of every event. event_id depends only on
    # the business data, so REST retries and duplicate WebSocket records are still deduplicated.
    received = received or now_ms()
    identity = [INSTRUMENT, kind, tf, start, data]
    return {'schema_version': 1, 'event_id': hashlib.sha256(canonical(identity).encode()).hexdigest(),
            'instrument': INSTRUMENT, 'kind': kind, 'timeframe': tf,
            'period_start_ms': start, 'period_end_ms': start + INTERVALS[tf],
            'received_at_ms': received, 'source': source, 'mode': mode,
            'data': data, 'raw': raw}


def candle(tf, row, source, mode, received=None):
    # Convert a Binance kline array into an object with clearly named fields. Binance
    # returns an inclusive close time, so adding 1 here checks the candle length correctly.
    start = int(row[0])
    if int(row[6]) + 1 != start + INTERVALS[tf]:
        raise ValueError('unexpected candle close time')
    fields = ['open', 'high', 'low', 'close', 'volume']
    data = {name: number(value) for name, value in zip(fields, row[1:6])}
    data.update(quote_volume=number(row[7]), trade_count=int(row[8]),
                taker_buy_base=number(row[9]), taker_buy_quote=number(row[10]))
    return envelope('candle', tf, start, data, source, mode, row, received)


def premium(tf, row, source, mode, received=None):
    # Premium index candles (mark - index price, as a ratio) can be negative; there is no volume.
    start = int(row[0])
    if int(row[6]) + 1 != start + INTERVALS[tf]:
        raise ValueError('unexpected premium close time')
    data = {name: number(value) for name, value in zip(('open', 'high', 'low', 'close'), row[1:5])}
    data['source_timestamp_ms'] = start
    return envelope('premium', tf, start, data, source, mode, row, received)


def metric(kind, tf, row, source, mode, received=None):
    # Metrics use JSON dicts instead of kline arrays. ratio / top_ratio / oi are
    # timestamped at the period end, while taker uses the period start.
    # funding has a fundingTime (a few milliseconds after the settlement hour) -> assigned to the period ENDING
    # at the settlement time, i.e. the value is known exactly when the period closes (no look-ahead).
    if kind == 'funding':
        ts = int(row['fundingTime'])
        start = ts // INTERVALS[tf] * INTERVALS[tf] - INTERVALS[tf]
        data = {'fundingRate': number(row['fundingRate']),
                'markPrice': number(row['markPrice']) if row.get('markPrice') not in (None, '') else '0'}
    else:
        ts = int(row['timestamp'])
        # Binance documentation: global account ratio timestamp=end; taker timestamp=start.
        start = ts - INTERVALS[tf] if kind in END_STAMPED_KINDS else ts
        data = {name: number(row[name]) for name in METRIC_FIELDS[kind]}
    data['source_timestamp_ms'] = ts
    return envelope(kind, tf, start, data, source, mode, row, received)


# A closed candle is pushed the moment it closes, so a host clock slightly behind the exchange would call it "still open".
CLOCK_SKEW_MS = 2000


def validate(e):
    # Validate the event before writing or publishing: schema, timeframe, timestamp,
    # provenance, numeric values and event hash must all be valid.
    if e['schema_version'] != 1 or e['instrument'] != INSTRUMENT:
        raise ValueError('unsupported schema or instrument')
    tf = e['timeframe']
    step = INTERVALS[tf]
    start, end = e['period_start_ms'], e['period_end_ms']
    if start % step or end != start + step:
        raise ValueError('unaligned period')
    if end > e['received_at_ms'] + CLOCK_SKEW_MS or e['received_at_ms'] > now_ms() + 60_000:
        raise ValueError('open/future period or invalid receipt time')
    if e['mode'] not in ('backfill', 'recovery', 'live'):
        raise ValueError('invalid provenance mode')
    d = e['data']
    if e['kind'] == 'candle':
        # OHLCV must be finite, reasonably positive, and satisfy the candle geometry:
        # low is not above open/close, high is not below open/close.
        o, h, l, c, v = (Decimal(d[k]) for k in ('open', 'high', 'low', 'close', 'volume'))
        if not all(x.is_finite() for x in (o, h, l, c, v)):
            raise ValueError('invalid candle number')
        if min(o, h, l, c) <= 0 or v < 0 or l > min(o, c) or h < max(o, c) or l > h:
            raise ValueError('invalid OHLCV')
    elif e['kind'] == 'premium':
        o, h, l, c = (Decimal(d[k]) for k in ('open', 'high', 'low', 'close'))
        if not all(x.is_finite() and abs(x) < Decimal('0.1') for x in (o, h, l, c)) or l > h:
            raise ValueError('invalid premium index')
    elif e['kind'] in ('ratio', 'top_ratio', 'top_acct_ratio', 'taker', 'oi'):
        # Metrics are ratios/volumes so they must not be negative; longAccount and
        # shortAccount must lie in [0,1] and sum to approximately 1.
        vals = [Decimal(d[k]) for k in METRIC_FIELDS[e['kind']]]
        if any(not x.is_finite() or x < 0 for x in vals):
            raise ValueError('invalid metric')
        if e['kind'] in ('ratio', 'top_ratio', 'top_acct_ratio') and (vals[1] > 1 or vals[2] > 1 or abs(vals[1] + vals[2] - 1) > Decimal('0.001')):
            raise ValueError('invalid account fractions')
    elif e['kind'] == 'funding':
        # Funding rate can be negative; it only needs to be finite and within a reasonable bound (|rate| < 5%).
        rate, mark = Decimal(d['fundingRate']), Decimal(d['markPrice'])
        if not rate.is_finite() or abs(rate) >= Decimal('0.05') or not mark.is_finite() or mark < 0:
            raise ValueError('invalid funding')
    else:
        raise ValueError('unknown event type')
    expected = hashlib.sha256(canonical([INSTRUMENT, e['kind'], tf, start, d]).encode()).hexdigest()
    if expected != e['event_id']:
        raise ValueError('event hash mismatch')


def window_id(tf, end, lookback):
    # A stable UUID makes the same timeframe/end/lookback always point to one
    # feature set, even when the pipeline restarts or a backfill is re-run.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f'{INSTRUMENT}/{tf}/{end}/{lookback}/{VERSION}'))


def complete_windows(rows, tf, lookback):
    """Generate continuous windows with sufficient candle, ratio and taker data.

    ``rows`` must be sorted by time and each element must already be joined with all
    the data types configured for that timeframe. A missing interval in one
    timeframe means the corresponding window is not published.
    """
    for i in range(lookback - 1, len(rows)):
        window = rows[i - lookback + 1:i + 1]
        starts = [r['period_start_ms'] for r in window]
        if all(b - a == INTERVALS[tf] for a, b in zip(starts, starts[1:])):
            yield window

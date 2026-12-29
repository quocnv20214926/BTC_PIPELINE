import asyncio
import json
import logging
import os
import random
import time

import httpx
from websockets.asyncio.client import connect as ws_connect

from .core import (COLLECT_KINDS_BY_TIMEFRAME, END_STAMPED_KINDS, INTERVALS, INSTRUMENT, KLINE_KINDS, RAW, candle,
                   metric, now_ms, premium, validate)
from .kafka_io import Sender
from .storage import connect, heartbeat

# Logger shared by both the REST and WebSocket data sources. The logs here
# help distinguish network errors, Binance response errors and realtime connection state.
log = logging.getLogger(__name__)
# BASE is the Binance Futures server; WS can be overridden when running in a test
# environment or when connecting to a different WebSocket endpoint.
BASE = 'https://fapi.binance.com'
WS = os.getenv('BINANCE_WS_URL', 'wss://fstream.binance.com/market/stream?streams=' +
                '/'.join(f'btcusdt@kline_{tf}' for tf in INTERVALS))
# Map internal data-kind names to the matching Binance endpoints. Candles
# use the klines endpoint, while ratio/taker are futures statistics endpoints.
PATHS = {'candle':'/fapi/v1/klines','ratio':'/futures/data/globalLongShortAccountRatio','taker':'/futures/data/takerlongshortRatio',
         'top_ratio':'/futures/data/topLongShortPositionRatio','oi':'/futures/data/openInterestHist',
         'top_acct_ratio':'/futures/data/topLongShortAccountRatio','premium':'/fapi/v1/premiumIndexKlines',
         'funding':'/fapi/v1/fundingRate'}


# Binance keeps revising a premium kline for some seconds after it closes, and save_event keeps the first value it gets.
# Rows received earlier than this are left for a later fetch (observed wrong rows: 3 to 16 s after the close).
PREMIUM_SETTLE_S = 30


async def get(client, path, params):
    # Binance may rate-limit or have temporary server errors. This function gathers
    # the whole retry policy so the collection loops do not repeat the logic.
    for attempt in range(6):
        try:
            response = await client.get(BASE + path, params=params)
            if response.status_code in (418, 429) or response.status_code >= 500:
                # Prefer the Retry-After provided by the server; if missing, use
                # exponential backoff capped at a maximum wait of 5 minutes.
                delay = min(float(response.headers.get('Retry-After', 2 ** attempt)), 300)
                log.warning('REST %s; retry in %.1fs', response.status_code, delay)
                await asyncio.sleep(delay + random.random())
                continue
            response.raise_for_status()
            return response.json()
        except (httpx.TimeoutException, httpx.NetworkError):
            # Timeouts or network errors often recover on their own, so retry with
            # an increasing wait. The last attempt is allowed to raise the error.
            if attempt == 5:
                raise
            await asyncio.sleep(2 ** attempt)
    # This branch only happens when all attempts were used up on error status codes.
    raise RuntimeError('Binance retry budget exceeded')


async def fetch_range(client, sender, tf, kind, start, end, mode):
    # Fetch data in the range [start, end), then normalize each record and
    # send it to Kafka. Binance limits each response to at most 500 records, so the
    # time range must be split into consecutive pages.
    step = INTERVALS[tf]
    # Binance endTime is inclusive, while the internal time range uses
    # [start, end). Metrics only appear after the candle starts, so the cursors differ.
    cursor = start + step if kind in END_STAMPED_KINDS else start
    last = end if kind in END_STAMPED_KINDS else end - 1
    count = 0
    while cursor <= last:
        # Subtract 1 millisecond so page_end stays within the current page limit when
        # the endpoint is interpreted as inclusive.
        page_end = min(last, cursor + 500 * step - 1)
        params = {'symbol':'BTCUSDT', 'interval' if kind in KLINE_KINDS else 'period':tf,
                  'startTime':cursor, 'endTime':page_end, 'limit':500}
        rows = await get(client, PATHS[kind], params)
        if not isinstance(rows, list):
            raise ValueError(f'unexpected Binance response: {rows}')
        if not rows:
            # With no data the cursor must still advance to avoid an infinite loop on an
            # empty page, while continuing to look for data on later pages.
            cursor = page_end + 1
            continue
        received = now_ms()
        for row in rows:
            # Drop records outside the requested page (if the API returns extra) before
            # conversion, so no duplicate or out-of-range data is produced.
            source_ts = int(row[0] if kind in KLINE_KINDS else row['timestamp'])
            if not cursor <= source_ts <= page_end:
                continue
            # Candles and metrics have different JSON formats, but both are brought
            # to the same event contract before validation and sending to Kafka.
            if kind == 'premium' and received - (source_ts + step) < PREMIUM_SETTLE_S * 1000:
                continue
            if kind == 'candle':
                event = candle(tf, row, BASE + PATHS[kind], mode, received)
            elif kind == 'premium':
                event = premium(tf, row, BASE + PATHS[kind], mode, received)
            else:
                event = metric(kind, tf, row, BASE + PATHS[kind], mode, received)
            if event['period_start_ms'] < start or event['period_end_ms'] > end:
                continue
            validate(event)
            sender.send(RAW, INSTRUMENT, event)
            count += 1
        # Flush the records buffered for the current page before moving to the next
        # page, keeping latency and memory usage under control.
        sender.flush()
        cursor = page_end + 1
        # Short pause to reduce the risk of hitting the rate limit when backfilling many pages.
        await asyncio.sleep(0.15)
    return count


async def fetch_funding(client, sender, start, end, mode):
    # Funding rate is settled every 8h; the endpoint has no period parameter and returns at
    # most 1000 records. Each record is assigned to the 1h period ending at the settlement hour.
    count, cursor = 0, start
    while cursor < end:
        rows = await get(client, PATHS['funding'], {'symbol':'BTCUSDT', 'startTime':cursor, 'endTime':end - 1, 'limit':1000})
        if not isinstance(rows, list):
            raise ValueError(f'unexpected Binance response: {rows}')
        if not rows:
            break
        received = now_ms()
        for row in rows:
            event = metric('funding', '1h', row, BASE + PATHS['funding'], mode, received)
            if event['period_start_ms'] < start - INTERVALS['1h'] or event['period_end_ms'] > end:
                continue
            validate(event)
            sender.send(RAW, INSTRUMENT, event)
            count += 1
        sender.flush()
        last = int(rows[-1]['fundingTime'])
        if last + 1 <= cursor:
            break
        cursor = last + 1
        await asyncio.sleep(0.15)
    return count


async def poll_loop(once=False):
    # The REST collector handles the initial backfill and recovery of missing data
    # intervals. WebSocket does not replace this step because it can lose the connection or
    # only provides closed candles while the process is running.
    sender = Sender()
    days = int(os.getenv('BACKFILL_DAYS','7'))
    if not 1 <= days <= 28:
        raise ValueError('BACKFILL_DAYS must be 1..28 (metrics retention)')
    with connect() as db:
        async with httpx.AsyncClient(timeout=25, headers={'User-Agent':'btc-market-pipeline/1.0'}) as client:
            first = True
            while True:
                try:
                    # Use Binance server time to avoid clock skew between
                    # the machine running the pipeline and the data source.
                    server = await get(client, '/fapi/v1/time', {})
                    server_now = int(server['serverTime'])
                    counts = {}
                    for tf, step in INTERVALS.items():
                        end = server_now // step * step
                        # Do not call the metric endpoint with a period Binance does not
                        # support (especially 1m).
                        for kind in COLLECT_KINDS_BY_TIMEFRAME[tf]:
                            if first:
                                # The first run fetches the whole backfill window, aligning
                                # start to the boundary of the current timeframe.
                                start = (server_now - days * 86400_000) // step * step
                            else:
                                # Later runs only fetch from the latest record, going back
                                # two more candles to repair delayed or missing intervals.
                                row = db.execute('SELECT max(period_start_ms) AS latest FROM observations WHERE timeframe=%s AND kind=%s', (tf,kind)).fetchone()
                                latest = row['latest']
                                start = max((server_now - days * 86400_000)//step*step,
                                            (latest - 2*step) if latest is not None else end - days*86400_000)
                            mode = 'backfill' if first else 'recovery'
                            if kind == 'funding':
                                counts[f'{tf}/{kind}'] = await fetch_funding(client, sender, start, end, mode)
                            else:
                                counts[f'{tf}/{kind}'] = await fetch_range(client, sender, tf, kind, start, end, mode)
                    heartbeat(db, 'collector-rest', {'state':'ok','counts':counts,'server_time_ms':server_now})
                    log.info('REST collection complete %s', counts)
                    first = False
                    if once:
                        # once mode serves backfill/test jobs that run a single time and
                        # then exit instead of keeping a continuous polling process.
                        return
                except Exception as exc:
                    # Write an error heartbeat so monitoring knows the collector
                    # has a problem; in once mode keep the error for the caller.
                    heartbeat(db, 'collector-rest', {'state':'error','error':str(exc)})
                    log.exception('REST cycle failed; will retry')
                    if once:
                        raise
                # The next cycle defaults to 60 seconds apart, configurable via
                # POLL_SECONDS without changing the source code.
                await asyncio.sleep(int(os.getenv('POLL_SECONDS','60')))


# Inputs of the hourly signal, fetched again right after each hour closes instead of waiting for the next REST poll.
CLOSE_KINDS = ('candle', 'premium', 'oi', 'top_acct_ratio', 'top_ratio', 'ratio')
CLOSE_FETCH_S = (3, 8, 15, 30, 60)       # seconds after the hour; repeats are dropped as duplicates


def next_close_fetch(now):
    """Exchange time (ms) of the next post-close fetch."""
    step = INTERVALS['1h']
    hour = now // step * step
    for offset in CLOSE_FETCH_S:
        if hour + offset * 1000 > now:
            return hour + offset * 1000
    return hour + step + CLOSE_FETCH_S[0] * 1000


async def fetch_hour_close(client, sender, hour):
    """The last few 5m periods ending at the hour boundary, for every input of the signal."""
    for kind in CLOSE_KINDS:
        await fetch_range(client, sender, '5m', kind, hour - 4 * INTERVALS['5m'], hour, 'recovery')


async def hour_close_loop():
    sender = Sender()
    async with httpx.AsyncClient(timeout=10, headers={'User-Agent':'btc-market-pipeline/1.0'}) as client:
        while True:
            try:
                server_now = int((await get(client, '/fapi/v1/time', {}))['serverTime'])
                target = next_close_fetch(server_now)
                await asyncio.sleep((target - server_now) / 1000)
                await fetch_hour_close(client, sender, target // INTERVALS['1h'] * INTERVALS['1h'])
            except Exception:
                log.exception('post-close fetch failed; the regular REST poll still covers it')
                await asyncio.sleep(5)


def ws_candle(message):
    """Event for a closed candle of a WebSocket message; None for anything else. An invalid candle is logged and skipped:
    raising would drop the connection and the other timeframes closing at the same moment."""
    raw = message.get('data', message)
    k = raw.get('k')
    # The stream may contain many events; accept only BTCUSDT and the declared timeframes, and only closed candles
    # (a candle still forming keeps changing).
    if not k or raw.get('s') != 'BTCUSDT' or k.get('i') not in INTERVALS or not k['x']:
        return None
    try:
        # Convert the WebSocket kline payload to the same row shape that the candle function uses for REST data.
        row = [k['t'],k['o'],k['h'],k['l'],k['c'],k['v'],k['T'],k['q'],k['n'],k['V'],k['Q']]
        event = candle(k['i'], row, WS, 'live')
        event['raw'] = message
        validate(event)
    except (ValueError, KeyError, ArithmeticError) as exc:
        log.warning('WebSocket candle %s %s skipped: %s', k.get('i'), k.get('t'), exc)
        return None
    return event


async def websocket_loop():
    # WebSocket provides low-latency realtime candles. The outermost loop
    # keeps the connection alive long-term and reconnects when the socket or network fails.
    sender = Sender()
    attempt = 0
    with connect() as db:
        while True:
            try:
                async with ws_connect(WS, ping_interval=20, ping_timeout=30, open_timeout=25) as sock:
                    # On a successful connection, reset the backoff counter since later errors
                    # should be counted from scratch.
                    log.info('WebSocket connected: %s', WS)
                    heartbeat(db, 'collector-ws', {'state':'connected','url':WS})
                    attempt = 0
                    last_heartbeat = 0
                    async for message in sock:
                        raw = json.loads(message)
                        event = raw.get('data',raw)
                        k = event.get('k')
                        if k and time.monotonic() - last_heartbeat > 30:
                            # A periodic heartbeat confirms the socket is still receiving data,
                            # even when no new candle has closed.
                            heartbeat(db, 'collector-ws', {'state':'receiving','last_event_ms':event.get('E'), 'last_candle_closed':k['x']})
                            last_heartbeat = time.monotonic()
                        normalized = ws_candle(raw)
                        if normalized is None:
                            continue
                        sender.send(RAW, INSTRUMENT, normalized)
                        sender.flush()
                        log.info('WebSocket closed candle %s %s', k['i'], k['t'])
            except Exception as exc:
                # Increasing backoff avoids a connection storm when Binance or
                # the network is temporarily unavailable.
                heartbeat(db, 'collector-ws', {'state':'disconnected','error':str(exc)})
                log.exception('WebSocket reconnect')
                await asyncio.sleep(min(60,2 ** min(attempt,6)) + random.random())
                attempt += 1


async def run():
    # The two collectors run in parallel: REST ensures data completeness, while
    # WebSocket ensures new data is received almost as soon as a candle closes.
    await asyncio.gather(poll_loop(), websocket_loop(), hour_close_loop())

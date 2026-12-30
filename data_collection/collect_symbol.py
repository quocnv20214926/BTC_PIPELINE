"""Collector for another Binance USD-M perpetual (default ETHUSDT) with the SAME inputs the BTC strategy uses.

Produces, next to the BTC files in historical_data/ (nothing of BTC is touched):
  <SYM>_5m_all.csv          5m klines, full layout (taker volumes etc.)      <- /fapi/v1/klines
  <SYM>_funding.csv         funding-rate history                              <- /fapi/v1/fundingRate
  <SYM>_metrics_5m.csv      open interest, long/short ratios (daily files)    <- data.binance.vision
  <SYM>_premium_5m.csv      premium index 5m klines (daily files)             <- data.binance.vision
  <SYM>_positioning_5m.csv  the aligned training table (same function as BTC: model_training/positioning_data.align)
  <SYM>_data_report.txt/json  coverage report (gaps, first usable date per input, BTC reference, barrier clipping)
Monthly kline files go to historical_data/<SYM>/5m/. Existing validated months and downloaded days are reused (resumable).

Unlike collect_positioning.py, the first available day of every vision dataset is DISCOVERED (the symbol may have been
added later than BTC), and a missing day inside the range is recorded and skipped instead of stopping the download.

Usage (run on a machine that can reach Binance):
  python data_collection/collect_symbol.py --check-only            # probe what exists (listing date, first vision day), download nothing
  python data_collection/collect_symbol.py                         # download everything for ETHUSDT + build the table + report
  python data_collection/collect_symbol.py --symbol SOLUSDT
  python data_collection/collect_symbol.py --report-only --verify-load   # re-run the coverage report and load the data with the strategy code
Options: --start YYYY-MM-DD (default 2020-07-01, same as BTC), --end YYYY-MM-DD, --allow-gaps (keep months with missing candles).
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import collect_historical as ch
import collect_positioning as cp

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'historical_data'
STEP = 300_000
LOCKED = ROOT / 'artifacts' / '1h_strategy_v2' / 'config_locked.json'


# ----------------------------------------------------------------------------- klines
def listing_start(sym, start):
    """First available 5m candle at or after `start` (Binance returns the earliest candle after startTime)."""
    b = ch.get('/fapi/v1/klines', {'symbol': sym, 'interval': '5m', 'startTime': start, 'limit': 1})
    if not isinstance(b, list) or not b:
        raise SystemExit(f'{sym}: no 5m klines returned (wrong symbol?)')
    return int(b[0][0])


def missing_times(rows, start, end):
    got = {int(r['open_time_ms']) for r in rows}
    return [t for t in range(start, end, STEP) if t not in got]


def validate_rows(rows, start, end, allow_gaps):
    miss = missing_times(rows, start, end)
    times = [int(r['open_time_ms']) for r in rows]
    if times != sorted(set(times)) or any(not start <= t < end for t in times):
        raise ValueError('duplicate, unordered or out-of-range candles')
    if not miss:
        ch.validate(rows, start, end, STEP)
    elif allow_gaps:
        for r in rows:
            t = int(r['open_time_ms'])
            ch.validate([r], t, t + STEP, STEP)
    else:
        raise ValueError(f'{len(miss)} missing candles, first {ch.utc(miss[0])} (use --allow-gaps to keep them)')
    return miss


def collect_klines(sym, start, end, allow_gaps):
    finish = end // STEP * STEP
    target = FOLDER / sym / '5m'
    target.mkdir(parents=True, exist_ok=True)
    cursor, files, gaps = start, [], []
    while cursor < finish:
        d = datetime.fromtimestamp(cursor / 1000, timezone.utc)
        nxt = datetime(d.year + (d.month == 12), d.month % 12 + 1, 1, tzinfo=timezone.utc)
        until = min(finish, int(nxt.timestamp() * 1000))
        path = target / f'{sym}_5m_{d:%Y-%m}.csv'
        rows, source = [], 'download'
        if path.exists():
            rows = ch.read_month(path)
            try:
                if rows and not validate_rows(rows, cursor, until, False):
                    source = 'cached'
                elif rows and allow_gaps and int(rows[0]['open_time_ms']) == cursor and \
                        int(rows[-1]['open_time_ms']) == until - STEP:
                    validate_rows(rows, cursor, until, True)
                    source = 'cached'
                else:
                    rows = []
            except (ValueError, KeyError, ArithmeticError, TypeError):
                rows = []
        if not rows:
            page = cursor
            while page < until:
                page_end = min(until, page + 1500 * STEP)
                batch = ch.get('/fapi/v1/klines', {'symbol': sym, 'interval': '5m', 'startTime': page,
                                                    'endTime': page_end - 1, 'limit': 1500})
                if not isinstance(batch, list):
                    raise ValueError('Unexpected API response')
                for r in batch:
                    t = int(r[0])
                    if not page <= t < page_end or int(r[6]) + 1 != t + STEP:
                        raise ValueError('API candle outside requested range')
                    rows.append(ch.kline_row(r))
                page = page_end
                time.sleep(0.2)
            validate_rows(rows, cursor, until, allow_gaps)
            ch.write_csv(path, ch.FIELDS, rows)
        miss = missing_times(rows, cursor, until)
        if miss:
            gaps.append((f'{d:%Y-%m}', len(miss), ch.utc(miss[0])))
        files.append({'path': str(path.relative_to(FOLDER)), 'rows': len(rows)})
        print(f'{sym} 5m {d:%Y-%m}: {len(rows)} candles {source}' + (f', {len(miss)} MISSING' if miss else ''), flush=True)
        cursor = until
    rows = []
    for part in sorted(target.glob(f'{sym}_5m_????-??.csv')):
        rows.extend(ch.read_month(part))
    rows = [r for r in rows if start <= int(r['open_time_ms']) < finish]
    rows.sort(key=lambda r: int(r['open_time_ms']))
    out = FOLDER / f'{sym}_5m_all.csv'
    ch.write_csv(out, ch.FIELDS, rows)
    print(f'{out.name}: {len(rows)} rows, {len(gaps)} months with gaps', flush=True)
    return {'path': out.name, 'rows': len(rows), 'gap_months': gaps,
            'sha256': hashlib.sha256(out.read_bytes()).hexdigest()}


# ----------------------------------------------------------------------------- funding
def collect_funding(sym, start, end):
    rows, cursor = [], start
    while cursor < end:
        batch = ch.get('/fapi/v1/fundingRate', {'symbol': sym, 'startTime': cursor, 'endTime': end - 1, 'limit': 1000})
        if not isinstance(batch, list):
            raise ValueError('Unexpected funding API response')
        if not batch:
            break
        for r in batch:
            t = int(r['fundingTime'])
            if start <= t < end:
                if not Decimal(r['fundingRate']).is_finite():
                    raise ValueError('Invalid funding rate')
                rows.append({'funding_time_ms': t, 'funding_time_utc': ch.utc(t), 'funding_rate': r['fundingRate'],
                             'mark_price': r.get('markPrice') or ''})
        last = int(batch[-1]['fundingTime'])
        if last + 1 <= cursor:
            break
        cursor = last + 1
        time.sleep(0.2)
    rows = sorted({r['funding_time_ms']: r for r in rows}.values(), key=lambda r: r['funding_time_ms'])
    if not rows:
        raise ValueError('No funding rows returned')
    path = FOLDER / f'{sym}_funding.csv'
    ch.write_csv(path, ch.FUNDING_FIELDS, rows)
    print(f'{path.name}: {len(rows)} rows {rows[0]["funding_time_utc"]} -> {rows[-1]["funding_time_utc"]}', flush=True)
    return {'path': path.name, 'rows': len(rows)}


# ----------------------------------------------------------------------------- data.binance.vision
def vision_url(kind, sym, d):
    ds = d.isoformat()
    if kind == 'metrics':
        return f'{cp.VISION}/metrics/{sym}/{sym}-metrics-{ds}.zip'
    return f'{cp.VISION}/premiumIndexKlines/{sym}/5m/{sym}-5m-{ds}.zip'


def exists(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=40):
                return True
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                return False
            if exc.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f'HEAD failed: {url}')


def first_available(kind, sym, lo, hi):
    """First day with a daily file in [lo, hi]: probe one day per month, then walk forward from the previous probe."""
    m, prev = date(lo.year, lo.month, 1), lo
    while m <= hi:
        probe = min(max(m.replace(day=15), lo), hi)
        if exists(vision_url(kind, sym, probe)):
            d = prev
            while not exists(vision_url(kind, sym, d)):
                d += timedelta(days=1)
            return d
        prev = probe + timedelta(days=1)
        m = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    return None


def update_vision(kind, sym, path, lo, until, fields, probe_only=False):
    last = cp.last_date(path)
    start = last + timedelta(days=1) if last else first_available(kind, sym, lo, until)
    if start is None:
        print(f'{sym} {kind}: no daily files found in {lo} .. {until}', flush=True)
        return {'first': None, 'added': 0, 'missing_days': []}
    if probe_only:
        print(f'{sym} {kind}: first daily file {start}', flush=True)
        return {'first': start.isoformat(), 'added': 0, 'missing_days': []}
    added, missing, d = 0, [], start
    recent = datetime.now(timezone.utc).date() - timedelta(days=3)
    while d <= until:
        blob = cp.download(vision_url(kind, sym, d))
        if blob is None:
            if d >= recent:
                print(f'{kind} {d}: not yet published, stopping', flush=True)
                break
            missing.append(d.isoformat())
        else:
            rows = cp.read_zip_csv(blob)
            out = [[r[0], *r[2:8], d.isoformat()] for r in rows] if kind == 'metrics' else \
                  [[*r[:11], d.isoformat()] for r in rows]
            cp.append(path, fields, out)
            added += len(out)
            if d.day == 1:
                print(f'{sym} {kind} {d}: +{len(out)} rows', flush=True)
        d += timedelta(days=1)
        time.sleep(0.15)
    print(f'{sym} {kind}: +{added} rows, {len(missing)} missing days inside the range', flush=True)
    return {'first': start.isoformat(), 'added': added, 'missing_days': missing}


def rebuild_positioning(sym):
    sys.path.insert(0, str(ROOT / 'model_training'))
    import pandas as pd
    import positioning_data as pdm
    k = pd.read_csv(FOLDER / f'{sym}_5m_all.csv', usecols=lambda c: c in ('open_time_ms', 'close'))
    out = pdm.align(pdm.vision_metrics(pd.read_csv(FOLDER / f'{sym}_metrics_5m.csv')),
                    pdm.vision_premium(pd.read_csv(FOLDER / f'{sym}_premium_5m.csv')),
                    k['open_time_ms'], ref_close=k.set_index('open_time_ms')['close'])
    out.to_csv(FOLDER / f'{sym}_positioning_5m.csv', index=False)
    print(f'{sym}_positioning_5m.csv: {len(out)} rows', flush=True)


# ----------------------------------------------------------------------------- report
def coverage(sym):
    import numpy as np
    import pandas as pd
    R = {'symbol': sym}
    p5 = FOLDER / f'{sym}_5m_all.csv'
    if p5.exists():
        t = pd.read_csv(p5, usecols=['open_time_ms']).open_time_ms.to_numpy()
        exp = (t[-1] - t[0]) // STEP + 1
        R['klines'] = {'first': ch.utc(int(t[0])), 'last': ch.utc(int(t[-1])), 'rows': int(len(t)), 'expected_rows': int(exp),
                       'missing': int(exp - len(t))}
        R['klines']['months_before_2022'] = round(max(0, (datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp() * 1000 - t[0])
                                                      / (30.44 * 86400 * 1000)), 1)
    pf = FOLDER / f'{sym}_funding.csv'
    if pf.exists():
        f = pd.read_csv(pf)
        gap = np.diff(f.funding_time_ms.to_numpy()).max() / 3.6e6 if len(f) > 1 else None
        R['funding'] = {'first': f.funding_time_utc.iloc[0], 'last': f.funding_time_utc.iloc[-1], 'rows': int(len(f)),
                        'max_interval_hours': None if gap is None else round(float(gap), 1)}
    for kind, name in (('metrics', 'metrics_5m'), ('premium', 'premium_5m')):
        p = FOLDER / f'{sym}_{name}.csv'
        if p.exists():
            days = pd.read_csv(p, usecols=['date'])['date'].unique()
            d = pd.to_datetime(pd.Series(days)).sort_values()
            exp = (d.iloc[-1] - d.iloc[0]).days + 1
            R[kind] = {'first_day': str(d.iloc[0].date()), 'last_day': str(d.iloc[-1].date()), 'days': int(len(d)),
                       'missing_days': int(exp - len(d))}
    pp = FOLDER / f'{sym}_positioning_5m.csv'
    if pp.exists():
        P = pd.read_csv(pp, usecols=['open_time_ms', 'm_ok', 'p_ok', 'top_ok', 'acct_ok'])
        P['year'] = pd.to_datetime(P.open_time_ms, unit='ms', utc=True).dt.year
        P['month'] = pd.to_datetime(P.open_time_ms, unit='ms', utc=True).dt.tz_localize(None).dt.to_period('M').astype(str)
        by_year = P.groupby('year')[['m_ok', 'p_ok', 'top_ok', 'acct_ok']].mean().round(3)
        mo = P.groupby('month')[['m_ok', 'p_ok']].mean()
        good = mo[(mo.m_ok >= 0.9) & (mo.p_ok >= 0.9)]
        R['positioning'] = {'rows': int(len(P)), 'share_ok_by_year': by_year.to_dict('index'),
                            'first_month_with_90pct_metrics_and_premium': good.index[0] if len(good) else None}
    return R


def verify_load(sym, say):
    """Load the data through the unchanged strategy code and look at the label barrier b (clip 1%..5%)."""
    import numpy as np
    from dataclasses import replace
    sys.path.insert(0, str(ROOT / 'model_training'))
    import os
    os.chdir(ROOT)
    import strategy_h1 as st
    base = st.load_locked(str(LOCKED))
    out = {}
    for s in dict.fromkeys([sym, 'BTCUSDT']):
        if not (FOLDER / f'{s}_positioning_5m.csv').exists():
            continue
        cfg = replace(base, csv_5m=f'historical_data/{s}_5m_all.csv', positioning_csv=f'historical_data/{s}_positioning_5m.csv',
                      funding_csv=f'historical_data/{s}_funding.csv', output_dir=f'artifacts/{s.lower()}_h1_v2')
        try:
            D = st.build(cfg, log=lambda *a: None)
        except Exception as exc:                                   # report, do not hide
            out[s] = {'error': f'{type(exc).__name__}: {exc}'}
            continue
        b = np.asarray(D.ds.barrier_pct, float)
        t = np.asarray(D.ds.timestamp_ns, np.int64)
        x = np.asarray(D.ds.x, float)
        out[s] = {'samples': int(len(t)), 'first': str(np.datetime64(int(t[0]), 'ns'))[:16], 'last': str(np.datetime64(int(t[-1]), 'ns'))[:16],
                  'b_mean_pct': round(float(b.mean() * 100), 2), 'b_at_floor_1pct': round(float((b <= 0.0100001).mean()), 3),
                  'b_at_cap_5pct': round(float((b >= 0.0499999).mean()), 3), 'rows_with_any_nan_feature': round(float(np.isnan(x).any(axis=1).mean()), 3)}
    say('\nLoad check through strategy_h1.build (unchanged code):')
    for s, v in out.items():
        say(f'  {s}: {v}')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--symbol', default='ETHUSDT')
    ap.add_argument('--start', default='2020-07-01')
    ap.add_argument('--end', help='exclusive UTC end date YYYY-MM-DD (default: latest closed candle)')
    ap.add_argument('--check-only', action='store_true', help='probe listing date and first vision day, download nothing')
    ap.add_argument('--report-only', action='store_true', help='skip downloads, only (re)build the report')
    ap.add_argument('--allow-gaps', action='store_true')
    ap.add_argument('--no-klines', action='store_true')
    ap.add_argument('--no-funding', action='store_true')
    ap.add_argument('--no-positioning', action='store_true')
    ap.add_argument('--verify-load', action='store_true', help='load the result with strategy_h1.build and report barrier clipping')
    a = ap.parse_args()
    sym = a.symbol.upper()
    FOLDER.mkdir(exist_ok=True)
    start = int(datetime.fromisoformat(a.start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    until = datetime.now(timezone.utc).date() - timedelta(days=1)
    log = []

    def say(*x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        log.append(s)

    if not a.report_only:
        end = int(datetime.fromisoformat(a.end).replace(tzinfo=timezone.utc).timestamp() * 1000) if a.end \
            else int(ch.get('/fapi/v1/time', {})['serverTime'])
        t0 = listing_start(sym, start)
        say(f'{sym}: first 5m candle at/after {a.start}: {ch.utc(t0)}')
        lo = datetime.fromtimestamp(t0 / 1000, timezone.utc).date()
        if a.check_only:
            for kind in ('metrics', 'premium'):
                update_vision(kind, sym, FOLDER / f'{sym}_{kind}_5m.csv.probe', lo, until, [], probe_only=True)
            return
        if not a.no_klines:
            collect_klines(sym, t0, end, a.allow_gaps)
        if not a.no_funding:
            collect_funding(sym, t0, end)
        if not a.no_positioning:
            update_vision('metrics', sym, FOLDER / f'{sym}_metrics_5m.csv', lo, until, cp.METRIC_FIELDS)
            update_vision('premium', sym, FOLDER / f'{sym}_premium_5m.csv', lo, until, cp.PREMIUM_FIELDS)
            rebuild_positioning(sym)

    rep = {s: coverage(s) for s in dict.fromkeys([sym, 'BTCUSDT'])}
    say(f'\n== Coverage report ({sym}; BTCUSDT shown as reference)')
    for s, r in rep.items():
        say(f'-- {s}')
        for k, v in r.items():
            if k != 'symbol':
                say(f'   {k}: {json.dumps(v, default=str)}')
    if a.verify_load:
        rep['load_check'] = verify_load(sym, say)
    (FOLDER / f'{sym}_data_report.json').write_text(json.dumps(rep, indent=2, default=str), encoding='utf-8')
    (FOLDER / f'{sym}_data_report.txt').write_text('\n'.join(log), encoding='utf-8')
    say(f'\nWrote historical_data/{sym}_data_report.txt / .json')


if __name__ == '__main__':
    main()

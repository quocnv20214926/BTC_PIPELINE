"""Worker `strategy-h1`: chạy chiến lược H1 (touch + Direction, model_training/strategy_h1.py) trên dữ liệu live và
quản lý lệnh paper bằng bộ thực thi pipeline/strategy_exec.py (khớp strategy_h1.simulate + select_trades).

Mỗi giờ H (nến 1h [H-1h, H) vừa đóng):
  1. Chờ đủ dữ liệu: 12 nến 5m của giờ đó + dòng vị thế của nến 5m cuối giờ (oi, top_acct_ratio, top_ratio,
     ratio, premium). Quá STRATEGY_MAX_WAIT_S giây thì vẫn tính (bảng vị thế giữ giá trị cũ <= 15 phút, như train).
  2. Dựng dữ liệu đúng như train: nến 5m (DB, phần thiếu lấy REST) -> strategy_h1.aggregate_1h -> nến 1h
     (STRATEGY_HISTORY_DAYS ngày); bảng vị thế 5m bằng positioning_data.align (cùng hàm dựng bảng train);
     funding đã chốt (REST /fapi/v1/fundingRate, 200 kỳ gần nhất).
  3. strategy_h1.predict_live -> p_touch, p_up, ngưỡng trượt, tín hiệu, hướng, b. Ngưỡng trượt (touch 14 ngày,
     Direction 90 ngày) tính trên lịch sử dự báo của CÙNG bundle: phần lưu trong bundle (walk-forward) + các giờ live
     đã ghi trong signal_events -> giống hệt walk-forward.
  4. Ghi signal_events (source strategy_h1_v2, timeframe 1h) + outbox (signals.model.v1) trong cùng transaction.
     Có tín hiệu -> bộ thực thi nhận / bỏ (tối đa max_positions lệnh, cách >= min_gap giờ) và tạo lệnh PENDING.
Mỗi vòng lặp: lệnh PENDING vào theo cfg.entry_mode (limit lùi 0.05b trong 10 phút rồi market) và lệnh OPEN được theo
dõi trên nến 1m (thiếu nến 1m thì dùng nến 5m): TP / SL, hết hạn sau max_hold_hours.

Model phải train lại mỗi quý (fold walk-forward của quý mới): log cảnh báo khi bundle cũ hơn quý hiện tại.
Hệ thống KHÔNG đặt lệnh thật: mọi lệnh là paper (forward test).

Biến môi trường:
  STRATEGY_BUNDLE           artifacts/1h_strategy_v2/models_final.zip   (bản cũ .joblib vẫn nạp được nếu chưa chuyển đổi)
  STRATEGY_HISTORY_DAYS     200
  STRATEGY_MAX_WAIT_S       600     chờ dữ liệu vị thế tối đa sau khi giờ đóng
  STRATEGY_POLL_SECONDS     15
  STRATEGY_CATCHUP_HOURS    6       khi khởi động lại: tính bù tín hiệu cho tối đa N giờ đã qua
  STRATEGY_MAX_ENTRY_DELAY_MIN 10   tín hiệu ra quyết định trễ hơn H + N phút thì không vào lệnh (ghi lý do 'late')
  STRATEGY_FILL_BARS        1m      nến dùng để khớp lệnh / TP / SL: 1m (thực tế) | 5m (giống hệt backtest)
  STRATEGY_START_EQUITY     1.0
  POSITIONING_TS_SHIFT_MS   0       create_time (data.binance.vision) = timestamp REST + giá trị này
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb

from .core import INSTRUMENT, INTERVALS, MODEL_SIGNALS, STRATEGY_SOURCE, now_ms
from .storage import connect, heartbeat
from . import strategy_exec as sx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model_training'))
import positioning_data as pdm  # noqa: E402
import strategy_h1 as st  # noqa: E402

log = logging.getLogger(__name__)
M1, M5, H1 = INTERVALS['1m'], INTERVALS['5m'], INTERVALS['1h']
REST = 'https://fapi.binance.com'
POS_KINDS = {'oi': 'oi', 'top_acct_ratio': 'top_acct', 'top_ratio': 'top_pos', 'ratio': 'acct'}


def env(name, default, cast=str):
    v = os.getenv(name)
    return cast(default if v in (None, '') else v)


def resolve_bundle(path: Path) -> Path:
    """Bundle zip (không pickle) là mặc định. Chưa chuyển đổi thì lùi về file .joblib cùng tên (cảnh báo)."""
    if path.exists():
        return path
    legacy = path.with_suffix('.joblib')
    if path.suffix == '.zip' and legacy.exists():
        log.warning('chưa có %s, dùng bundle cũ %s (pickle). Chuyển đổi: python model_training/convert_bundle.py', path, legacy)
        return legacy
    return path


class Settings:
    def __init__(self):
        self.bundle_path = resolve_bundle(Path(env('STRATEGY_BUNDLE', 'artifacts/1h_strategy_v2/models_final.zip')))
        self.source = env('STRATEGY_SOURCE', STRATEGY_SOURCE)
        self.history_days = env('STRATEGY_HISTORY_DAYS', '200', float)
        self.max_wait_ms = int(env('STRATEGY_MAX_WAIT_S', '600', float) * 1000)
        self.poll = env('STRATEGY_POLL_SECONDS', '15', float)
        self.catchup_h = env('STRATEGY_CATCHUP_HOURS', '6', int)
        self.max_entry_delay_ms = int(env('STRATEGY_MAX_ENTRY_DELAY_MIN', '10', float) * 60_000)
        self.fill_bars = env('STRATEGY_FILL_BARS', '1m')
        self.start_equity = env('STRATEGY_START_EQUITY', '1.0', float)
        self.ts_shift_ms = env('POSITIONING_TS_SHIFT_MS', '0', int)
        if self.fill_bars not in ('1m', '5m'):
            raise ValueError('STRATEGY_FILL_BARS must be 1m or 5m')


# --------------------------------------------------------------------------- #
# Dữ liệu từ DB / REST
# --------------------------------------------------------------------------- #
def db_candles(db, tf: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Nến đã đóng, open time trong [start_ms, end_ms)."""
    rows = db.execute("""SELECT period_start_ms, data FROM observations WHERE instrument=%s AND timeframe=%s
        AND kind='candle' AND period_start_ms >= %s AND period_start_ms < %s ORDER BY period_start_ms""",
                      (INSTRUMENT, tf, start_ms, end_ms)).fetchall()
    return candles_frame([r['period_start_ms'] for r in rows], [r['data'] for r in rows])


def candles_frame(times, datas) -> pd.DataFrame:
    cols = ['open_time_ms', 'open', 'high', 'low', 'close', 'volume', 'taker_buy_base_asset_volume', 'trades']
    if not len(times):
        return pd.DataFrame(columns=cols)
    d = pd.DataFrame(list(datas))
    out = pd.DataFrame({'open_time_ms': np.asarray(times, np.int64)})
    for c in ('open', 'high', 'low', 'close', 'volume'):
        out[c] = pd.to_numeric(d[c]).to_numpy()
    out['taker_buy_base_asset_volume'] = pd.to_numeric(d.get('taker_buy_base')).to_numpy()
    out['trades'] = pd.to_numeric(d.get('trade_count')).to_numpy()
    return out[cols]


def rest_get(path: str, params: dict, client: httpx.Client | None = None):
    c = client or httpx
    for attempt in range(6):
        try:
            r = c.get(REST + path, params=params, timeout=25)
            if r.status_code in (418, 429) or r.status_code >= 500:
                time.sleep(min(float(r.headers.get('Retry-After', 2 ** attempt)), 120))
                continue
            r.raise_for_status()
            return r.json()
        except (httpx.TimeoutException, httpx.NetworkError):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f'Binance retry budget exceeded: {path}')


class KlineHistory:
    """Nến 5m cũ hơn phần DB đang giữ (collector chỉ backfill <= 28 ngày) lấy từ REST, giữ trong bộ nhớ."""

    def __init__(self):
        self.frame = pd.DataFrame(columns=['open_time_ms'])

    def fill(self, start_ms: int, end_ms: int) -> pd.DataFrame:
        have = set(self.frame['open_time_ms'].astype('int64')) if len(self.frame) else set()
        need = [t for t in range(start_ms, end_ms, M5) if t not in have]
        if need:
            rows, cursor, last = [], need[0], need[-1] + M5
            while cursor < last:
                batch = rest_get('/fapi/v1/klines', {'symbol': 'BTCUSDT', 'interval': '5m', 'startTime': cursor,
                                                     'endTime': last - 1, 'limit': 1500})
                if not batch:
                    break
                rows.extend(batch)
                cursor = int(batch[-1][0]) + M5
                time.sleep(0.2)
            if rows:
                df = pd.DataFrame({'open_time_ms': [int(r[0]) for r in rows],
                                   **{k: [float(r[i]) for r in rows] for k, i in
                                      (('open', 1), ('high', 2), ('low', 3), ('close', 4), ('volume', 5),
                                       ('trades', 8), ('taker_buy_base_asset_volume', 9))}})
                df = df[df['open_time_ms'] + M5 <= now_ms()]          # chỉ nến đã đóng
                self.frame = (pd.concat([self.frame, df]).drop_duplicates('open_time_ms', keep='last')
                              .sort_values('open_time_ms').reset_index(drop=True))
        f = self.frame
        return f[(f['open_time_ms'] >= start_ms) & (f['open_time_ms'] < end_ms)]


def history_5m(db, rest: KlineHistory, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Nến 5m liên tục cho [start_ms, end_ms): DB ưu tiên, khoảng thiếu lấy REST."""
    dbf = db_candles(db, '5m', start_ms, end_ms)
    have = set(dbf['open_time_ms'].astype('int64'))
    missing = [t for t in range(start_ms, end_ms, M5) if t not in have]
    if missing:
        older = rest.fill(missing[0], missing[-1] + M5)
        older = older[~older['open_time_ms'].isin(have)]
        dbf = pd.concat([older, dbf])
    cols = ['open_time_ms', 'open', 'high', 'low', 'close', 'volume', 'taker_buy_base_asset_volume', 'trades']
    return dbf[cols].drop_duplicates('open_time_ms', keep='last').sort_values('open_time_ms').reset_index(drop=True)


def positioning_frame(db, grid_open_ms: np.ndarray, start_ms: int, end_ms: int, ts_shift_ms: int,
                      ref_close: pd.Series | None = None) -> pd.DataFrame:
    """Bảng vị thế 5m giống BTCUSDT_positioning_5m.csv, dựng từ observations (REST) bằng positioning_data.align."""
    rows = db.execute("""SELECT kind, data FROM observations WHERE instrument=%s AND timeframe='5m'
        AND kind IN ('oi','top_acct_ratio','top_ratio','ratio') AND period_start_ms >= %s AND period_start_ms < %s""",
                      (INSTRUMENT, start_ms - 2 * M5, end_ms + 2 * M5)).fetchall()
    by = {k: [] for k in POS_KINDS}
    for r in rows:
        d = dict(r['data'])
        d['timestamp'] = int(d['source_timestamp_ms'])
        by[r['kind']].append(d)
    metrics = pdm.rest_metrics(by['oi'], by['top_acct_ratio'], by['top_ratio'], by['ratio'], ts_shift_ms)
    prem = db.execute("""SELECT period_start_ms, data FROM observations WHERE instrument=%s AND timeframe='5m'
        AND kind='premium' AND period_start_ms >= %s AND period_start_ms < %s ORDER BY period_start_ms""",
                      (INSTRUMENT, start_ms, end_ms)).fetchall()
    premium = pdm.rest_premium([[r['period_start_ms'], r['data']['open'], r['data']['high'], r['data']['low'],
                                 r['data']['close']] for r in prem])
    return pdm.align(metrics, premium, grid_open_ms, ref_close=ref_close)


class FundingCache:
    def __init__(self, ttl_s: int = 600):
        self.ttl, self.at, self.frame = ttl_s, 0.0, None

    def get(self, db=None) -> pd.DataFrame:
        if self.frame is None or time.monotonic() - self.at > self.ttl:
            try:
                rows = rest_get('/fapi/v1/fundingRate', {'symbol': 'BTCUSDT', 'limit': 200})
                self.frame = pd.DataFrame({'funding_time_ms': [int(r['fundingTime']) for r in rows],
                                           'funding_rate': [float(r['fundingRate']) for r in rows]})
                self.at = time.monotonic()
            except Exception as exc:  # noqa: BLE001 - dùng bản cũ / DB
                log.warning('funding REST failed: %s', exc)
                if self.frame is None and db is not None:
                    self.frame = funding_from_db(db)
        return self.frame


def funding_from_db(db) -> pd.DataFrame:
    rows = db.execute("""SELECT data FROM observations WHERE instrument=%s AND kind='funding'
        ORDER BY period_start_ms""", (INSTRUMENT,)).fetchall()
    return pd.DataFrame({'funding_time_ms': [int(r['data']['source_timestamp_ms']) for r in rows],
                         'funding_rate': [float(r['data']['fundingRate']) for r in rows]})


# --------------------------------------------------------------------------- #
# Tín hiệu
# --------------------------------------------------------------------------- #
def hour_readiness(db, H: int, ts_shift_ms: int) -> dict:
    """Đủ 12 nến 5m của giờ [H-1h, H) và dòng vị thế của nến 5m cuối giờ (open H-5m) chưa?"""
    n5 = db.execute("""SELECT count(*) AS n FROM observations WHERE instrument=%s AND timeframe='5m' AND kind='candle'
        AND period_start_ms >= %s AND period_start_ms < %s""", (INSTRUMENT, H - H1, H)).fetchone()['n']
    last = H - M5
    want_ts = last - ts_shift_ms                       # timestamp REST tương ứng với nến 5m cuối giờ
    got = {}
    for kind in POS_KINDS:
        row = db.execute("""SELECT 1 FROM observations WHERE instrument=%s AND timeframe='5m' AND kind=%s
            AND (data->>'source_timestamp_ms')::bigint = %s LIMIT 1""", (INSTRUMENT, kind, want_ts)).fetchone()
        got[kind] = row is not None
    got['premium'] = db.execute("""SELECT 1 FROM observations WHERE instrument=%s AND timeframe='5m' AND kind='premium'
        AND period_start_ms=%s""", (INSTRUMENT, last)).fetchone() is not None
    return {'candles_5m': int(n5), 'positioning': got, 'ready': n5 == 12 and all(got.values())}


def bundle_id(bundle: dict) -> str:
    return f"{bundle['trained_quarter']}/{bundle['data_end_ns']}"


def live_history(db, source: str, bid: str, since_ms: int) -> pd.DataFrame:
    """Dự báo live (cùng bundle) đã ghi: t_ns = open time của nến 1h, p_touch, p_up."""
    rows = db.execute("""SELECT payload FROM signal_events WHERE source=%s AND event_time_ms >= %s
        AND payload->'model'->>'bundle_id' = %s AND payload->'signal' IS NOT NULL AND payload->>'signal' <> 'null'""",
                      (source, since_ms, bid)).fetchall()
    out = [(int(r['payload']['hour_open_ms']) * 1_000_000, float(r['payload']['signal']['p_touch']),
            float(r['payload']['signal']['p_up'])) for r in rows]
    return pd.DataFrame(out, columns=['t_ns', 'p_touch', 'p_up'])


def compute_signal(bundle: dict, candles_5m: pd.DataFrame, positioning: pd.DataFrame, funding: pd.DataFrame,
                   H: int, history: pd.DataFrame | None = None) -> dict:
    """Đầu ra model cho nến 1h [H-1h, H). candles_5m: nến 5m kết thúc ở H."""
    h1 = st.aggregate_1h(candles_5m)
    if not len(h1) or int(pd.Timestamp(h1['timestamp'].iloc[-1]).value // 1_000_000) != H - H1:
        raise ValueError(f'nến 1h {pd.to_datetime(H - H1, unit="ms", utc=True)} chưa đủ 12 nến 5m')
    row = st.predict_live(bundle, h1, positioning, funding, history)
    if row['t_ns'] // 1_000_000 != H - H1:
        raise ValueError('model không có dự báo cho giờ vừa đóng (thiếu lịch sử / gap)')
    return row


def signal_event(row: dict, H: int, bundle: dict, settings: Settings, quality: dict) -> dict:
    cfg = bundle['config']
    side, b, close = int(row['side']), float(row['b']), float(row['close'])
    sid = hashlib.sha256(f'{settings.source}/{H}'.encode()).hexdigest()
    fin = lambda x: None if x is None or not math.isfinite(x) else float(x)          # noqa: E731
    return {
        'schema_version': 4, 'signal_id': sid, 'instrument': INSTRUMENT, 'signal_type': 'model',
        'source': settings.source, 'timeframe': '1h', 'event_time_ms': H, 'hour_open_ms': H - H1,
        'produced_at_ms': now_ms(), 'close': close,
        'signal': {'p_touch': float(row['p_touch']), 'p_up': float(row['p_up']), 'conf': float(row['conf']),
                   'b_pct': b, 'thr_touch': fin(row['thr_touch']), 'thr_long': fin(row['thr_long']),
                   'thr_short': fin(row['thr_short']), 'touch_ok': bool(row['touch_ok']), 'dir_ok': bool(row['dir_ok']),
                   'history_hours': int(row['history_hours'])},
        'decision': {'good': bool(row['signal']), 'side': 'LONG' if side > 0 else 'SHORT',
                     'tp_pct': cfg.tp_mult * b, 'sl_pct': cfg.sl_mult * b,
                     'tp_ref': close * math.exp(side * cfg.tp_mult * b),
                     'sl_ref': close * math.exp(-side * cfg.sl_mult * b),
                     'rule': (f'touch top {cfg.touch_top:.0%} (14 ngày) + Direction top {cfg.dir_top:.0%} cân bằng 2 phía '
                              f'(90 ngày); TP {cfg.tp_mult}b, SL {cfg.sl_mult}b, vào {cfg.entry_mode}, '
                              f'tối đa {cfg.max_positions} lệnh, giữ tối đa {cfg.max_hold_hours}h')},
        'data_quality': quality,
        'explain': row.get('explain'),            # đóng góp đặc trưng (XGBoost) để giải thích lệnh; None nếu không tính được
        'model': {'bundle': settings.bundle_path.name, 'bundle_id': bundle_id(bundle), 'strategy': bundle.get('strategy'),
                  'trained_quarter': bundle.get('trained_quarter')},
    }


# --------------------------------------------------------------------------- #
# Lệnh paper (DB <-> strategy_exec)
# --------------------------------------------------------------------------- #
TRADE_COLS = ('trade_id', 'signal_id', 'hour_open_ms', 'side', 'status', 'entry_ms', 'entry', 'entry_ref', 'tp', 'sl',
              'risk_frac', 'exit_ms', 'exit_close_ms', 'exit_price', 'r_gross', 'r_net', 'equity_after', 'last_bar_ms')


def load_trades(db, source: str, since_hour_ms: int | None = None) -> list[sx.Trade]:
    """Lệnh đang mở; với since_hour_ms: thêm các lệnh đã thoát ở nến mở lúc >= since_hour_ms (luật danh mục)."""
    if since_hour_ms is None:
        q, args = """SELECT * FROM strategy_trades WHERE source=%s AND status IN ('PENDING','OPEN')
                     ORDER BY hour_open_ms""", (source,)
    else:
        q, args = """SELECT * FROM strategy_trades WHERE source=%s AND (status IN ('PENDING','OPEN')
                     OR (status <> 'CANCELLED' AND exit_ms >= %s)) ORDER BY hour_open_ms""", (source, since_hour_ms)
    rows = db.execute(q, args).fetchall()
    out = []
    for r in rows:
        t = sx.Trade(trade_id=r['trade_id'], signal_id=r['signal_id'], hour_open_ms=int(r['hour_open_ms']),
                     side=int(r['side']), b=float(r['b_pct']))
        for k in TRADE_COLS[4:]:
            setattr(t, k, r[k])
        t.extra = dict(r['state'] or {})
        out.append(t)
    return out


def save_trade(db, t: sx.Trade, source: str, decision_ms: int | None = None, params: dict | None = None):
    vals = {k: getattr(t, k) for k in TRADE_COLS}
    db.execute("""INSERT INTO strategy_trades(trade_id,source,signal_id,hour_open_ms,decision_ms,side,b_pct,status,
            entry_ms,entry,entry_ref,tp,sl,risk_frac,exit_ms,exit_close_ms,exit_price,r_gross,r_net,equity_after,
            last_bar_ms,state,params)
        VALUES(%(trade_id)s,%(source)s,%(signal_id)s,%(hour_open_ms)s,%(decision_ms)s,%(side)s,%(b)s,%(status)s,
            %(entry_ms)s,%(entry)s,%(entry_ref)s,%(tp)s,%(sl)s,%(risk_frac)s,%(exit_ms)s,%(exit_close_ms)s,
            %(exit_price)s,%(r_gross)s,%(r_net)s,%(equity_after)s,%(last_bar_ms)s,%(state)s,%(params)s)
        ON CONFLICT (trade_id) DO UPDATE SET status=excluded.status, entry_ms=excluded.entry_ms, entry=excluded.entry,
            entry_ref=excluded.entry_ref, tp=excluded.tp, sl=excluded.sl, risk_frac=excluded.risk_frac,
            exit_ms=excluded.exit_ms, exit_close_ms=excluded.exit_close_ms, exit_price=excluded.exit_price,
            r_gross=excluded.r_gross, r_net=excluded.r_net, equity_after=excluded.equity_after,
            last_bar_ms=excluded.last_bar_ms, state=excluded.state, updated_at=now()""",
               {**vals, 'source': source, 'decision_ms': decision_ms if decision_ms is not None else now_ms(),
                'b': t.b, 'state': Jsonb(t.extra), 'params': Jsonb(params or {})})


def get_state(db, source: str, start_equity: float) -> dict:
    row = db.execute('SELECT * FROM strategy_state WHERE source=%s', (source,)).fetchone()
    if row is None:
        db.execute('INSERT INTO strategy_state(source,equity) VALUES(%s,%s) ON CONFLICT DO NOTHING',
                   (source, start_equity))
        return {'equity': start_equity, 'last_entry_hour_ms': None}
    return {'equity': float(row['equity']), 'last_entry_hour_ms': row['last_entry_hour_ms']}


def set_state(db, source: str, equity: float, last_entry_hour_ms: int | None):
    db.execute("""UPDATE strategy_state SET equity=%s, last_entry_hour_ms=%s, updated_at=now() WHERE source=%s""",
               (equity, last_entry_hour_ms, source))


def bars_for(db, start_ms: int, end_ms: int, rest: KlineHistory | None = None, fine: bool = True) -> list[sx.Bar]:
    """Nến để khớp / theo dõi lệnh trong [start_ms, end_ms): mỗi khoảng 5m đã đóng -> 5 nến 1m nếu đủ (fine), không thì
    nến 5m. Nến 5m thiếu trong DB lấy từ REST; chỉ xử lý đến khoảng 5m liên tục cuối cùng (không nhảy qua chỗ trống)."""
    start5 = start_ms - start_ms % M5
    end5 = min(end_ms, now_ms()) // M5 * M5 - M5            # open time của nến 5m đã đóng gần nhất
    f5 = db_candles(db, '5m', start5, end5 + M5)
    if rest is not None and end5 >= start5:
        have = set(f5['open_time_ms'].astype('int64'))
        if any(t not in have for t in range(start5, end5 + M5, M5)):
            extra = rest.fill(start5, end5 + M5)
            f5 = (pd.concat([f5, extra[~extra['open_time_ms'].isin(have)]]).sort_values('open_time_ms')
                  .reset_index(drop=True))
    times = f5['open_time_ms'].astype('int64').to_numpy()
    if len(times):
        cut = np.flatnonzero(times != start5 + M5 * np.arange(len(times)))
        if len(cut):
            f5 = f5.iloc[:cut[0]]                          # dừng ở chỗ trống đầu tiên
    one = {int(r.open_time_ms): r for r in db_candles(db, '1m', start5, end5 + M5).itertuples()} if fine else {}
    bars = []
    for r in f5.itertuples():
        t5 = int(r.open_time_ms)
        mins = [one.get(t5 + i * M1) for i in range(5)]
        if fine and all(m is not None for m in mins):
            bars += [sx.Bar(int(m.open_time_ms), int(m.open_time_ms) + M1, m.open, m.high, m.low, m.close) for m in mins]
        else:
            bars.append(sx.Bar(t5, t5 + M5, r.open, r.high, r.low, r.close))
    return bars


class Strategy:
    def __init__(self, db, settings: Settings):
        self.db, self.s = db, settings
        self.bundle = st.load_bundle(settings.bundle_path)
        self.cfg = self.bundle['config']
        self.bid = bundle_id(self.bundle)
        self.p = sx.ExecParams.from_strategy(self.cfg)
        self.rest = KlineHistory()
        self.funding = FundingCache()
        self.params = {k: getattr(self.p, k) for k in self.p.__dataclass_fields__}
        now_q = pd.Period(pd.to_datetime(now_ms(), unit='ms'), 'Q')
        if str(now_q) != self.bundle['trained_quarter']:
            log.warning('bundle train cho %s, quý hiện tại %s: cần train lại (train_strategy_h1.ipynb)',
                        self.bundle['trained_quarter'], now_q)

    # -- tín hiệu mỗi giờ ---------------------------------------------------- #
    def pending_hours(self) -> list[int]:
        last_closed = now_ms() // H1 * H1
        row = self.db.execute('SELECT max(event_time_ms) AS t FROM signal_events WHERE source=%s',
                              (self.s.source,)).fetchone()
        first = last_closed - (self.s.catchup_h - 1) * H1
        if row['t'] is not None:
            first = max(first, int(row['t']) + H1)
        return list(range(first, last_closed + 1, H1))

    def run_hour(self, H: int) -> dict | None:
        ready = hour_readiness(self.db, H, self.s.ts_shift_ms)
        late = now_ms() - H
        if not ready['ready'] and late < self.s.max_wait_ms:
            return None                                        # chờ dữ liệu
        if ready['candles_5m'] < 12 and late < 6 * H1:
            return None                                        # nến 5m chưa về (collector trễ) -> chờ tiếp
        start = H - int(self.s.history_days * 86_400_000)
        start -= start % M5
        c5 = history_5m(self.db, self.rest, start, H)
        grid = c5['open_time_ms'].to_numpy(np.int64)
        pos_start = H - 20 * 86_400_000
        pos = positioning_frame(self.db, grid[grid >= pos_start], pos_start, H, self.s.ts_shift_ms,
                                ref_close=c5.set_index('open_time_ms')['close'])
        hist = live_history(self.db, self.s.source, self.bid, H - (self.cfg.dir_window_days + 1) * 86_400_000)
        try:
            row = compute_signal(self.bundle, c5, pos, self.funding.get(self.db), H, hist)
        except ValueError as exc:
            if late < 6 * H1:
                raise
            return self.record_missing(H, str(exc))         # giờ không tính được (thiếu dữ liệu lâu) -> bỏ qua
        last_pos = pos[pos['open_time_ms'] == H - M5]
        quality = {'ready_on_time': ready['ready'], 'positioning_found': ready['positioning'],
                   'decided_after_s': round(late / 1000, 1),
                   'pos_age_bars': (None if last_pos.empty or pd.isna(last_pos['m_age_bars'].iloc[0])
                                    else float(last_pos['m_age_bars'].iloc[0]))}
        ev = signal_event(row, H, self.bundle, self.s, quality)
        decision = ev['decision']
        with self.db.transaction():
            if decision['good']:
                decision['admitted'], decision['skip_reason'] = self.admit(H, late)
            ok = self.db.execute("""INSERT INTO signal_events(signal_id,instrument,signal_type,source,timeframe,
                event_time_ms,produced_at_ms,payload) VALUES(%s,%s,'model',%s,'1h',%s,%s,%s)
                ON CONFLICT DO NOTHING RETURNING signal_id""",
                (ev['signal_id'], INSTRUMENT, self.s.source, H, ev['produced_at_ms'], Jsonb(ev))).fetchone()
            if ok:
                self.db.execute("""INSERT INTO outbox(topic,message_key,dedup_key,payload) VALUES(%s,%s,%s,%s)
                    ON CONFLICT DO NOTHING""", (MODEL_SIGNALS, INSTRUMENT, 'strategy:' + ev['signal_id'], Jsonb(ev)))
                if decision['good'] and decision['admitted']:
                    trade = sx.Trade(trade_id=ev['signal_id'], signal_id=ev['signal_id'], hour_open_ms=H - H1,
                                     side=1 if decision['side'] == 'LONG' else -1, b=ev['signal']['b_pct'])
                    decided = now_ms()
                    trade.extra['decided_ms'] = decided
                    # chỉ khớp bằng nến mở SAU lúc ra quyết định (5m: đúng như backtest, từ nến mở lúc H)
                    trade.extra['start_ms'] = (H if self.s.fill_bars == '5m'
                                               else max(H, decided - decided % M1 + (M1 if decided % M1 else 0)))
                    save_trade(self.db, trade, self.s.source, decided, self.params)
                    stt = get_state(self.db, self.s.source, self.s.start_equity)
                    set_state(self.db, self.s.source, stt['equity'], H - H1)
        log.info('strategy-h1 %s p_touch=%.3f p_up=%.3f signal=%s %s', pd.to_datetime(H, unit='ms', utc=True),
                 ev['signal']['p_touch'], ev['signal']['p_up'], decision['good'], decision.get('skip_reason') or '')
        return ev

    def record_missing(self, H: int, reason: str) -> dict:
        sid = hashlib.sha256(f'{self.s.source}/{H}'.encode()).hexdigest()
        ev = {'schema_version': 4, 'signal_id': sid, 'instrument': INSTRUMENT, 'signal_type': 'model',
              'source': self.s.source, 'timeframe': '1h', 'event_time_ms': H, 'hour_open_ms': H - H1,
              'produced_at_ms': now_ms(), 'close': None, 'signal': None,
              'decision': {'good': False, 'side': None, 'admitted': False, 'skip_reason': 'no_data', 'error': reason}}
        self.db.execute("""INSERT INTO signal_events(signal_id,instrument,signal_type,source,timeframe,event_time_ms,
            produced_at_ms,payload) VALUES(%s,%s,'model',%s,'1h',%s,%s,%s) ON CONFLICT DO NOTHING""",
                        (sid, INSTRUMENT, self.s.source, H, ev['produced_at_ms'], Jsonb(ev)))
        log.warning('strategy-h1 %s skipped: %s', pd.to_datetime(H, unit='ms', utc=True), reason)
        return ev

    def admit(self, H: int, late_ms: int) -> tuple[bool, str | None]:
        if late_ms > self.s.max_entry_delay_ms:
            return False, 'late'
        stt = get_state(self.db, self.s.source, self.s.start_equity)
        book = sx.Book(self.p, stt['equity'], load_trades(self.db, self.s.source, H - H1), stt['last_entry_hour_ms'])
        ok, why = book.admit(H - H1)
        return ok, (None if ok else why)

    # -- khớp và theo dõi lệnh ----------------------------------------------- #
    def manage(self) -> dict:
        stt = get_state(self.db, self.s.source, self.s.start_equity)
        trades = [t for t in load_trades(self.db, self.s.source) if t.is_open]
        if not trades:
            return {'open': 0, 'filled': 0, 'closed': 0, 'equity': stt['equity']}
        book = sx.Book(self.p, stt['equity'], trades, stt['last_entry_hour_ms'])
        now = now_ms()
        for t in trades:                                   # giá tham chiếu của limit = open nến mở lúc quyết định
            if t.status == 'PENDING' and 'ref' not in t.extra:
                f = db_candles(self.db, '5m', t.decision_ms, t.decision_ms + M5)
                if len(f):
                    t.extra['ref'] = float(f['open'].iloc[0])

        def resume(t):
            if t.status == 'PENDING':
                last = t.extra.get('last_pending_ms')
                return max(int(t.extra.get('start_ms', t.decision_ms)), last + M1 if last is not None else 0)
            return t.last_bar_ms + M1 if t.last_bar_ms is not None else t.entry_ms

        filled = closed = 0
        for bar in bars_for(self.db, min(resume(t) for t in trades), now, self.rest, fine=self.s.fill_bars == '1m'):
            f, c = book.on_bar(bar)
            for t in f:
                if t not in c:
                    save_trade(self.db, t, self.s.source)
                filled += 1
            for t in c:
                closed += 1
                with self.db.transaction():
                    save_trade(self.db, t, self.s.source)
                    set_state(self.db, self.s.source, book.equity, book.last_entry_hour_ms)
                log.info('strategy-h1 trade %s %s R=%.3f equity=%.4f', t.trade_id[:10], t.status, t.r_net, book.equity)
        for t in trades:
            if t.status == 'PENDING' and now - t.decision_ms > 60 * M1:      # không có nến để khớp sau 1 giờ -> huỷ
                t.status = 'CANCELLED'
                t.extra['cancel_reason'] = 'no candle to fill after decision'
            if t.is_open or t.status == 'CANCELLED':
                save_trade(self.db, t, self.s.source)          # lưu tiến độ (last_bar_ms / last_pending_ms)
        return {'open': sum(t.is_open for t in trades), 'filled': filled, 'closed': closed, 'equity': book.equity}


def strategy_worker(once: bool = False):
    settings = Settings()
    with connect() as db:
        strat = Strategy(db, settings)
        log.info('strategy-h1: bundle=%s quarter=%s data_end=%s blend=%s fill_bars=%s params=%s', settings.bundle_path,
                 strat.bundle.get('trained_quarter'), pd.to_datetime(strat.bundle.get('data_end_ns'), utc=True),
                 strat.bundle.get('direction_blend'), settings.fill_bars, strat.params)
        while True:
            try:
                made = []
                for H in strat.pending_hours():
                    ev = strat.run_hour(H)
                    if ev is None:
                        break                                  # chờ dữ liệu giờ này, giữ thứ tự
                    made.append(ev)
                m = strat.manage()
                last = made[-1] if made else None
                sig = (last or {}).get('signal') or {}
                heartbeat(db, 'strategy-h1', {'state': 'ok', 'signals': len(made), **m,
                                              'last_hour': last['event_time_ms'] if last else None,
                                              'p_touch': sig.get('p_touch'), 'p_up': sig.get('p_up')})
                if once:
                    return
            except Exception as exc:  # noqa: BLE001
                heartbeat(db, 'strategy-h1', {'state': 'error', 'error': str(exc)[:500]})
                log.exception('strategy-h1 cycle failed')
                if once:
                    raise
            time.sleep(settings.poll)


# --------------------------------------------------------------------------- #
# Kiểm tra quy ước thời gian của dữ liệu vị thế REST
# --------------------------------------------------------------------------- #
def check_positioning(day: str | None = None):
    """So open interest REST (observations) với file ngày của data.binance.vision để tìm độ lệch timestamp.
    In ra giá trị POSITIONING_TS_SHIFT_MS nên dùng (kỳ vọng 0)."""
    import io
    import zipfile
    day = day or (pd.Timestamp.now(tz='UTC').normalize() - pd.Timedelta(days=2)).strftime('%Y-%m-%d')
    url = f'https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-{day}.zip'
    r = httpx.get(url, timeout=60, follow_redirects=True)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        vision = pd.read_csv(z.open(z.namelist()[0]))
    vision['create_ms'] = pd.to_datetime(vision['create_time'], utc=True).dt.as_unit('ms').astype('int64')
    lo = int(pd.Timestamp(day, tz='UTC').value // 1_000_000)
    with connect() as db:
        rows = db.execute("""SELECT data FROM observations WHERE instrument=%s AND timeframe='5m' AND kind='oi'
            AND period_start_ms >= %s AND period_start_ms < %s""", (INSTRUMENT, lo - H1, lo + 86_400_000 + H1)).fetchall()
    rest = pd.DataFrame([{'ts': int(x['data']['source_timestamp_ms']), 'oi': float(x['data']['sumOpenInterest'])}
                         for x in rows])
    if rest.empty:
        print(f'Không có open interest REST trong DB cho ngày {day} (collector chỉ giữ ~28 ngày).')
        return None
    v = vision.set_index('create_ms')['sum_open_interest']
    best = None
    for shift in (-2 * M5, -M5, 0, M5, 2 * M5):
        match = np.isclose(rest['oi'].to_numpy(), v.reindex(rest['ts'] + shift).to_numpy()).mean()
        print(f'shift {shift // 60000:+d} phút: khớp {match:.1%}')
        if best is None or match > best[1]:
            best = (shift, match)
    print(f'=> POSITIONING_TS_SHIFT_MS={best[0]} (khớp {best[1]:.1%})')
    return best

"""`telegram` worker: H1 strategy (strategy-h1) notifications via a Telegram bot.

Processing flow (polls PostgreSQL, no Kafka needed):
  1. A paper order just filled (strategy_trades: PENDING -> OPEN) -> LONG/SHORT message: entry price, TP, SL, b, model
     probabilities, entry price deviation from the backtest, number of open orders, paper equity.
  2. An order just closed (TP / SL / fast 5m exit / holding time expired) -> reply directly under the original message: gross R, R after fees,
     holding time, equity after the order.
  3. A signal skipped by the executor (5 orders already open, late) -> short message.
  4. Alerts when strategy-h1 stops its heartbeat / reports an error / goes too long without a new hourly signal, and on recovery.
  5. Daily summary at TELEGRAM_DAILY_HOUR (local time).
  6. Chat commands: /status, /last, /help (only answers the configured chat).

Every message sent is recorded in the telegram_messages table (dedup key), so a restart does not resend.

Environment variables:
  TELEGRAM_BOT_TOKEN            token from @BotFather (required)
  TELEGRAM_CHAT_ID              chat / group / channel that receives messages (get it with `python -m pipeline telegram-setup`)
  TELEGRAM_SOURCE               strategy_h1_v2
  TELEGRAM_HEALTH_SERVICE       strategy-h1
  TELEGRAM_MAX_SIGNAL_AGE_MIN   90     (do not notify for orders / signals older than this, e.g. after a backfill)
  TELEGRAM_NOTIFY_SKIPPED       true
  TELEGRAM_UTC_OFFSET_HOURS     7
  TELEGRAM_DAILY_HOUR           8      (-1 to disable the daily summary)
  TELEGRAM_POLL_SECONDS         5
  TELEGRAM_STALE_MIN            90     (alert when there is no new hourly signal for more than this many minutes)
"""

from __future__ import annotations

import html
import logging
import math
import os
import time
from datetime import datetime, timedelta, timezone

import httpx
from psycopg.types.json import Jsonb

from .core import INSTRUMENT, STRATEGY_SOURCE, now_ms
from .storage import connect, heartbeat

log = logging.getLogger(__name__)
API = 'https://api.telegram.org'
M1, M5, H1 = 60_000, 300_000, 3_600_000
SYMBOL = INSTRUMENT.split(':')[-1]          # binance:usdm:BTCUSDT -> BTCUSDT
STATUS_NAME = {'TP': 'TP', 'SL': 'SL', 'ANOMALY': 'Fast exit (abnormal 5m candle)', 'TIMEOUT': 'Holding time expired'}
STATUS_ICON = {'TP': '✅', 'SL': '❌', 'ANOMALY': '⚡', 'TIMEOUT': '⏱'}


def env(name, default, cast=str):
    value = os.getenv(name)
    return cast(default if value in (None, '') else value)


def env_bool(name, default):
    return env(name, default).strip().lower() in ('1', 'true', 'yes', 'on')


# --------------------------------------------------------------------------- #
# Telegram HTTP client
# --------------------------------------------------------------------------- #
class TelegramError(RuntimeError):
    pass


class Telegram:
    def __init__(self, token: str, client: httpx.Client | None = None, max_retries: int = 5):
        if not token:
            raise TelegramError('TELEGRAM_BOT_TOKEN is empty')
        self.base = f'{API}/bot{token}/'
        self.client = client or httpx.Client(timeout=30)
        self.max_retries = max_retries

    def call(self, method: str, **params):
        for attempt in range(self.max_retries + 1):
            try:
                r = self.client.post(self.base + method, json={k: v for k, v in params.items() if v is not None})
            except httpx.TransportError as exc:
                if attempt == self.max_retries:
                    raise TelegramError(f'{method}: network error {exc}') from exc
                time.sleep(min(30, 2 ** attempt))
                continue
            try:
                body = r.json()
            except ValueError:
                body = {'ok': False, 'description': r.text[:200]}
            if body.get('ok'):
                return body['result']
            if r.status_code == 429 or r.status_code >= 500:          # flood limit / server error -> retry
                wait = (body.get('parameters') or {}).get('retry_after') or min(30, 2 ** attempt)
                if attempt < self.max_retries:
                    time.sleep(float(wait))
                    continue
            # never put the token in an error message
            raise TelegramError(f'{method}: HTTP {r.status_code} {body.get("description")}')
        raise TelegramError(f'{method}: retries exhausted')

    def send(self, chat_id, text: str, reply_to: int | None = None) -> int:
        params = {'chat_id': chat_id, 'text': text, 'parse_mode': 'HTML',
                  'link_preview_options': {'is_disabled': True}}
        if reply_to:
            params['reply_parameters'] = {'message_id': int(reply_to), 'allow_sending_without_reply': True}
        return int(self.call('sendMessage', **params)['message_id'])


# --------------------------------------------------------------------------- #
# Message formatting (pure functions, unit tested)
# --------------------------------------------------------------------------- #
def fmt_price(x) -> str:
    return '—' if x is None else f'{float(x):,.1f}'


def fmt_time(ms: int, offset_hours: float, with_date: bool = True) -> str:
    t = datetime.fromtimestamp(ms / 1000, tz=timezone(timedelta(hours=offset_hours)))
    return t.strftime('%H:%M %d/%m') if with_date else t.strftime('%H:%M')


def fmt_r(x) -> str:
    return '—' if x is None else f'{float(x):+.2f}R'


def fmt_dur(ms: int) -> str:
    m = int(ms // 60_000)
    return f'{m // 1440}d {m % 1440 // 60}h' if m >= 1440 else (f'{m // 60}h {m % 60:02d}m' if m >= 60 else f'{m}m')


def format_open(tr: dict, ev: dict, offset_hours: float, open_count: int | None = None,
                equity: float | None = None) -> str:
    """tr: strategy_trades row (dict); ev: signal_events payload of the signal."""
    long = int(tr['side']) > 0
    s = ev.get('signal') or {}
    e, b = float(tr['entry']), float(tr['b_pct'])
    p = tr.get('params') or {}
    stt = tr.get('state') or {}
    fee = (p.get('fee_maker' if stt.get('maker') else 'fee_taker', 0.0005) + p.get('fee_taker', 0.0005)) / (p.get('sl_mult', 1.0) * b)
    slip = stt.get('slippage_r')
    lines = [
        f'{"🟢" if long else "🔴"} <b>{"LONG" if long else "SHORT"} {SYMBOL}</b> · H1 · {html.escape(str(ev.get("source", "")))}',
        f'⏰ Signal candle {fmt_time(int(tr["hour_open_ms"]), offset_hours, False)}–'
        f'{fmt_time(int(tr["hour_open_ms"]) + H1, offset_hours)} · entered at {fmt_time(int(tr["entry_ms"]), offset_hours, False)}',
        f'Entry: <b>{fmt_price(e)}</b>',
        f'TP: {fmt_price(tr["tp"])} ({(float(tr["tp"]) / e - 1) * 100:+.2f}%)',
        f'SL: {fmt_price(tr["sl"])} ({(float(tr["sl"]) / e - 1) * 100:+.2f}%)',
        f'Entry via {"limit (maker)" if stt.get("maker") else "market (taker)"} · max hold {p.get("max_hold_h", 8)}h',
        f'<i>p_touch {s.get("p_touch", float("nan")):.2f} · p_up {s.get("p_up", float("nan")):.2f} · '
        f'b {b * 100:.2f}% · fee ≈ {fee:.2f}R</i>',
    ]
    extra = []
    if slip is not None:
        extra.append(f'price deviation vs backtest {fmt_r(slip)}')
    if open_count is not None:
        extra.append(f'{open_count} open orders')
    if equity is not None:
        extra.append(f'paper equity ×{equity:.3f}')
    if extra:
        lines.append('<i>' + ' · '.join(extra) + '</i>')
    return '\n'.join(lines)


def format_close(tr: dict, offset_hours: float) -> str:
    st = tr['status']
    side = 'LONG' if int(tr['side']) > 0 else 'SHORT'
    lines = [f'{STATUS_ICON.get(st, "•")} <b>{STATUS_NAME.get(st, st)}</b> · {side} · '
             f'<b>{fmt_r(tr["r_gross"])}</b> (after fees {fmt_r(tr["r_net"])})',
             f'Exit {fmt_price(tr["exit_price"])} at {fmt_time(int(tr["exit_close_ms"]), offset_hours)} '
             f'(held {fmt_dur(int(tr["exit_close_ms"]) - int(tr["entry_ms"]))})']
    if tr.get('equity_after') is not None:
        lines.append(f'<i>Paper equity ×{float(tr["equity_after"]):.3f}</i>')
    return '\n'.join(lines)


def format_skipped(ev: dict, offset_hours: float) -> str:
    d = ev['decision']
    why = {'max_positions': 'maximum number of orders already open', 'min_gap': 'too close to the previous order',
           'late': 'signal issued too late (after a restart / missing data)'}.get(d.get('skip_reason'),
                                                                                    d.get('skip_reason'))
    return (f'⏭ {d["side"]} signal for {fmt_time(int(ev["hour_open_ms"]), offset_hours)} not entered: '
            f'{html.escape(str(why))}.')


def summarize(trades: list[dict]) -> dict:
    n = len(trades)
    total = sum(float(t['r_net']) for t in trades)
    return {'n': n, 'wins': sum(float(t['r_net']) > 0 for t in trades), 'sum_r': total,
            'avg_r': total / n if n else None,
            **{k.lower(): sum(t['status'] == k for t in trades) for k in ('TP', 'SL', 'ANOMALY', 'TIMEOUT')}}


def side_drift_status(sides: list[int], window: int = 20, threshold: float = 0.80) -> dict:
    """Observational side-drift detector: flags when >= threshold of the last `window` trades share one side."""
    recent = [int(s) for s in sides[-window:]]
    n = len(recent)
    if n < window:
        return {'drifted': False, 'n': n, 'long_share': None, 'dominant': None}
    n_long = sum(1 for s in recent if s > 0)
    long_share = n_long / n
    short_share = 1.0 - long_share
    drifted = long_share >= threshold or short_share >= threshold
    dominant = 'LONG' if long_share >= short_share else 'SHORT'
    return {'drifted': drifted, 'n': n, 'long_share': long_share, 'dominant': dominant,
            'dominant_share': max(long_share, short_share)}


def bundle_quarter_status(trained_quarter: str | None, now_ts_ms: int | None = None) -> dict:
    """Check whether the active model bundle's trained quarter lags the current UTC calendar quarter."""
    dt = datetime.fromtimestamp((now_ms() if now_ts_ms is None else now_ts_ms) / 1000, tz=timezone.utc)
    cur_q = f'{dt.year}Q{(dt.month - 1) // 3 + 1}'
    tq = (trained_quarter or '').strip()
    return {'expired': bool(tq) and tq != cur_q, 'trained_quarter': tq or None, 'current_quarter': cur_q}


def assistant_health_status(hb_age_s: float | None, tokens_today: int, daily_budget: int,
                            stats_1h: dict | None = None) -> dict:
    """Evaluate Guarded LLM Assistant operational health (heartbeat, daily token budget, error/guard spikes)."""
    st = stats_1h or {}
    budget = max(int(daily_budget or 400_000), 1)
    used = max(int(tokens_today or 0), 0)
    budget_pct = used / budget
    llm_calls = int(st.get('llm_calls', 0) or 0)
    llm_errors = int(st.get('llm_errors', 0) or 0)
    num_fails = int(st.get('numcheck_fails', 0) or 0)
    blocked = int(st.get('blocked', 0) or 0)
    num_fail_rate = (num_fails / llm_calls) if llm_calls > 0 else 0.0
    hb_bad = hb_age_s is None or hb_age_s > 300
    budget_bad = budget_pct >= 0.80
    error_bad = llm_errors >= 3 or (llm_calls >= 5 and num_fail_rate >= 0.25)
    abuse_bad = blocked >= 10
    return {
        'hb_bad': hb_bad, 'hb_age_s': hb_age_s,
        'budget_bad': budget_bad, 'budget_pct': budget_pct, 'tokens_today': used, 'daily_budget': budget,
        'error_bad': error_bad, 'llm_calls_1h': llm_calls, 'llm_errors_1h': llm_errors,
        'numcheck_fails_1h': num_fails, 'numcheck_fail_rate_1h': num_fail_rate,
        'abuse_bad': abuse_bad, 'blocked_1h': blocked,
    }


def format_summary(title: str, st: dict) -> str:
    if not st['n']:
        return f'{title}: no orders closed yet.'
    return (f'{title}: {st["n"]} orders · win rate {st["wins"] / st["n"]:.0%} · TP {st["tp"]} / SL {st["sl"]} / '
            f'timeout {st["timeout"]} · total {st["sum_r"]:+.2f}R · '
            f'avg {st["avg_r"]:+.3f}R/order (after fees)')


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class Notifier:
    def __init__(self, db, bot: Telegram, chat_id: str):
        self.db, self.bot, self.chat = db, bot, str(chat_id)
        self.source = env('TELEGRAM_SOURCE', STRATEGY_SOURCE)
        self.health_service = env('TELEGRAM_HEALTH_SERVICE', 'strategy-h1')
        self.max_age_ms = int(env('TELEGRAM_MAX_SIGNAL_AGE_MIN', '90', float) * 60_000)
        self.notify_skipped = env_bool('TELEGRAM_NOTIFY_SKIPPED', 'true')
        self.tz = env('TELEGRAM_UTC_OFFSET_HOURS', '7', float)
        self.daily_hour = env('TELEGRAM_DAILY_HOUR', '8', int)
        self.stale_ms = int(env('TELEGRAM_STALE_MIN', '90', float) * 60_000)
        self.assistant_daily_budget = env('ASSISTANT_DAILY_TOKENS', '400000', int)
        self.update_offset = None
        self.alerts: dict[str, bool] = {}

    # -- bookkeeping -------------------------------------------------------- #
    def sent(self, key: str) -> bool:
        return self.db.execute('SELECT 1 FROM telegram_messages WHERE dedup_key=%s', (key,)).fetchone() is not None

    def message_id(self, key: str):
        row = self.db.execute('SELECT telegram_message_id FROM telegram_messages WHERE dedup_key=%s',
                              (key,)).fetchone()
        return row['telegram_message_id'] if row else None

    def record(self, key, kind, signal_id=None, message_id=None, payload=None):
        self.db.execute("""INSERT INTO telegram_messages(dedup_key,kind,chat_id,signal_id,telegram_message_id,payload)
            VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                        (key, kind, self.chat, signal_id, message_id, Jsonb(payload or {})))

    def send_once(self, key, kind, text, signal_id=None, reply_to=None, payload=None):
        if self.sent(key):
            return None
        mid = self.bot.send(self.chat, text, reply_to)
        self.record(key, kind, signal_id, mid, payload)
        return mid

    def equity(self):
        row = self.db.execute('SELECT equity FROM strategy_state WHERE source=%s', (self.source,)).fetchone()
        return float(row['equity']) if row else None

    def open_trades(self) -> list[dict]:
        return self.db.execute("""SELECT * FROM strategy_trades WHERE source=%s AND status IN ('PENDING','OPEN')
            ORDER BY hour_open_ms""", (self.source,)).fetchall()

    def closed(self, since_ms: int) -> list[dict]:
        return self.db.execute("""SELECT * FROM strategy_trades WHERE source=%s
            AND status IN ('TP','SL','ANOMALY','TIMEOUT') AND exit_close_ms >= %s ORDER BY exit_close_ms""",
                               (self.source, since_ms)).fetchall()

    # -- 1. orders just filled ---------------------------------------------- #
    def push_opened(self) -> int:
        rows = self.db.execute("""SELECT t.*, e.payload AS ev FROM strategy_trades t
            JOIN signal_events e ON e.signal_id = t.signal_id
            WHERE t.source=%s AND t.entry_ms IS NOT NULL AND t.entry_ms >= %s AND NOT EXISTS (
                SELECT 1 FROM telegram_messages m WHERE m.dedup_key = 'open:' || t.trade_id)
            ORDER BY t.entry_ms""", (self.source, now_ms() - self.max_age_ms)).fetchall()
        n = 0
        for r in rows:
            try:
                text = format_open(r, r['ev'], self.tz, len(self.open_trades()), self.equity())
                self.send_once('open:' + r['trade_id'], 'signal', text, r['signal_id'],
                               payload={'event_time_ms': r['hour_open_ms'] + H1, 'side': int(r['side']),
                                        'trade_id': r['trade_id']})
                n += 1
            except Exception:  # noqa: BLE001 - isolate per-trade errors so later trades still notify
                log.exception('telegram push_opened failed for trade %s', r.get('trade_id'))
        return n

    # -- 2. orders just closed ---------------------------------------------- #
    def push_closed(self) -> int:
        rows = self.db.execute("""SELECT * FROM strategy_trades t WHERE source=%s
            AND status IN ('TP','SL','ANOMALY','TIMEOUT') AND exit_close_ms >= %s AND NOT EXISTS (
                SELECT 1 FROM telegram_messages m WHERE m.dedup_key = 'close:' || t.trade_id)
            ORDER BY exit_close_ms""", (self.source, now_ms() - self.max_age_ms)).fetchall()
        n = 0
        for r in rows:
            try:
                self.send_once('close:' + r['trade_id'], 'result', format_close(r, self.tz), r['signal_id'],
                               reply_to=self.message_id('open:' + r['trade_id']),
                               payload={'event_time_ms': r['hour_open_ms'] + H1, 'side': int(r['side']),
                                        'outcome': {'status': r['status'], 'r_net': r['r_net'], 'r_gross': r['r_gross'],
                                                    'minutes': int((r['exit_close_ms'] - r['entry_ms']) // 60_000)}})
                n += 1
            except Exception:  # noqa: BLE001 - isolate per-trade errors so later trades still notify
                log.exception('telegram push_closed failed for trade %s', r.get('trade_id'))
        return n

    # -- 3. skipped signals --------------------------------------------------- #
    def push_skipped(self) -> int:
        if not self.notify_skipped:
            return 0
        rows = self.db.execute("""SELECT signal_id, payload FROM signal_events e WHERE source=%s
            AND event_time_ms >= %s AND (payload->'decision'->>'good')::boolean
            AND NOT COALESCE((payload->'decision'->>'admitted')::boolean, false)
            AND NOT EXISTS (SELECT 1 FROM telegram_messages m WHERE m.dedup_key = 'skipped:' || e.signal_id)
            ORDER BY event_time_ms""", (self.source, now_ms() - self.max_age_ms)).fetchall()
        n = 0
        for r in rows:
            try:
                self.send_once('skipped:' + r['signal_id'], 'skipped', format_skipped(r['payload'], self.tz),
                               r['signal_id'], payload={'reason': r['payload']['decision'].get('skip_reason')})
                n += 1
            except Exception:  # noqa: BLE001
                log.exception('telegram push_skipped failed for signal %s', r.get('signal_id'))
        return n

    # -- 4. health ------------------------------------------------------------ #
    def alert(self, name: str, bad: bool, text_bad: str, text_ok: str):
        if bad and not self.alerts.get(name):
            self.bot.send(self.chat, '⚠️ ' + text_bad)
        elif not bad and self.alerts.get(name):
            self.bot.send(self.chat, '✅ ' + text_ok)
        self.alerts[name] = bad

    def check_health(self):
        hb = self.db.execute("""SELECT details, extract(epoch FROM now()-updated_at) AS age
            FROM service_heartbeats WHERE service=%s""", (self.health_service,)).fetchone()
        last = self.db.execute('SELECT max(event_time_ms) AS t FROM signal_events WHERE source=%s',
                               (self.source,)).fetchone()['t']
        hb_bad = hb is None or hb['age'] > 600 or (hb['details'] or {}).get('state') == 'error'
        reason = 'no heartbeat' if hb is None else (
            f'stale heartbeat {hb["age"] / 60:.0f} min' if hb['age'] > 600 else str(hb['details'].get('error'))[:300])
        self.alert('model', hb_bad, f'{self.health_service} has a problem: {html.escape(reason)}',
                   f'{self.health_service} is working again.')
        stale = last is not None and now_ms() - last > self.stale_ms
        self.alert('stale', stale,
                   f'No new hourly signal since {fmt_time(last, self.tz) if last else "?"} — check the collector / '
                   f'candle and positioning data.', 'Hourly signals are updating again.')
        recent_rows = self.db.execute("""SELECT side FROM strategy_trades WHERE source=%s
            AND status NOT IN ('CANCELLED','SKIPPED') AND entry_ms IS NOT NULL
            ORDER BY entry_ms DESC LIMIT 20""", (self.source,)).fetchall()
        drift = side_drift_status([int(r['side']) for r in reversed(recent_rows)])
        if drift['n'] >= 20:
            self.alert('side_drift', drift['drifted'],
                       f'Side-drift monitor ({self.source}): {drift["dominant_share"]:.0%} {drift["dominant"]} '
                       f'over last {drift["n"]} trades (LONG share {drift["long_share"]:.0%}; observational only).',
                       f'Side balance returned within normal range (LONG share {drift["long_share"]:.0%} over last {drift["n"]} trades).')
        latest_sig = self.db.execute("""SELECT payload->'model'->>'trained_quarter' AS tq FROM signal_events
            WHERE source=%s ORDER BY event_time_ms DESC LIMIT 1""", (self.source,)).fetchone()
        bq = bundle_quarter_status(latest_sig['tq'] if latest_sig else None)
        if bq['trained_quarter']:
            self.alert('bundle_quarter', bq['expired'],
                       f'Model bundle quarter {bq["trained_quarter"]} lags current quarter {bq["current_quarter"]} — '
                       f'run python model_training/retrain_quarter.py.',
                       f'Model bundle updated to current quarter {bq["current_quarter"]}.')
        self.check_assistant_health()

    def _assistant_tables_ready(self) -> bool:
        r = self.db.execute("SELECT to_regclass('public.assistant_qa_log') AS t").fetchone()
        return bool(r and r['t'])

    def check_assistant_health(self):
        if not self._assistant_tables_ready():
            return
        hb_tbl = self.db.execute("SELECT to_regclass('public.assistant_heartbeat') AS t").fetchone()
        hb_age = None
        budget = self.assistant_daily_budget
        if hb_tbl and hb_tbl['t']:
            hb = self.db.execute("""SELECT extract(epoch FROM now()-updated_at) AS age, details
                FROM assistant_heartbeat WHERE service='assistant'""").fetchone()
            if hb:
                hb_age = float(hb['age'])
                det = hb['details'] or {}
                if det.get('daily_token_budget'):
                    budget = int(det['daily_token_budget'])
        use_row = self.db.execute('SELECT tokens_in + tokens_out AS t FROM assistant_usage WHERE day=CURRENT_DATE').fetchone()
        tokens_today = int(use_row['t']) if use_row else 0
        s1h = self.db.execute("""SELECT
            count(*) FILTER (WHERE mode = 'llm') AS llm_calls,
            count(*) FILTER (WHERE flags ? 'llm_error') AS llm_errors,
            count(*) FILTER (WHERE flags->>'numbers_ok' = 'false') AS numcheck_fails,
            count(*) FILTER (WHERE mode = 'blocked') AS blocked
            FROM assistant_qa_log WHERE created_at >= now() - interval '1 hour'""").fetchone()
        st = assistant_health_status(hb_age, tokens_today, budget, dict(s1h) if s1h else None)
        if hb_tbl and hb_tbl['t']:
            why_hb = 'no heartbeat yet' if hb_age is None else f'stale heartbeat ({hb_age / 60:.1f} min)'
            self.alert('assistant_hb', st['hb_bad'], f'LLM Assistant unhealthy: {why_hb}.',
                       'LLM Assistant heartbeat recovered.')
        self.alert('assistant_budget', st['budget_bad'],
                   f'LLM Assistant daily token budget at {st["budget_pct"]:.0%} '
                   f'({st["tokens_today"]:,} / {st["daily_budget"]:,} tokens).',
                   f'LLM Assistant daily token budget reset ({st["budget_pct"]:.0%}).')
        self.alert('assistant_errors', st['error_bad'],
                   f'LLM Assistant elevated errors (1h): {st["llm_errors_1h"]} API errors, '
                   f'{st["numcheck_fails_1h"]}/{st["llm_calls_1h"]} numcheck rejections ({st["numcheck_fail_rate_1h"]:.0%}).',
                   'LLM Assistant error and numcheck rejection rates returned to normal.')
        self.alert('assistant_abuse', st['abuse_bad'],
                   f'LLM Assistant input-guard spike: {st["blocked_1h"]} blocked requests in the last hour.',
                   'LLM Assistant input-guard block rate returned to normal.')

    def assistant_text(self) -> str:
        if not self._assistant_tables_ready():
            return '🤖 LLM Assistant tables are not initialized yet.'
        hb_tbl = self.db.execute("SELECT to_regclass('public.assistant_heartbeat') AS t").fetchone()
        hb_line = 'Heartbeat: n/a'
        budget = self.assistant_daily_budget
        if hb_tbl and hb_tbl['t']:
            hb = self.db.execute("""SELECT extract(epoch FROM now()-updated_at) AS age, details
                FROM assistant_heartbeat WHERE service='assistant'""").fetchone()
            if hb:
                det = hb['details'] or {}
                if det.get('daily_token_budget'):
                    budget = int(det['daily_token_budget'])
                model = html.escape(str(det.get('model') or '?'))
                hb_line = f'Heartbeat: {float(hb["age"]):.0f}s ago · model <code>{model}</code>'
        use_row = self.db.execute('SELECT tokens_in + tokens_out AS t, calls FROM assistant_usage WHERE day=CURRENT_DATE').fetchone()
        tok = int(use_row['t']) if use_row else 0
        calls = int(use_row['calls']) if use_row else 0
        s24 = self.db.execute("""SELECT
            count(*) AS total,
            count(*) FILTER (WHERE mode = 'llm') AS llm_n,
            count(*) FILTER (WHERE mode = 'template') AS tpl_n,
            count(*) FILTER (WHERE mode = 'blocked') AS blk_n,
            count(*) FILTER (WHERE flags ? 'llm_error') AS err_n,
            count(*) FILTER (WHERE flags->>'numbers_ok' = 'false') AS ncf_n,
            count(*) FILTER (WHERE feedback > 0) AS fb_pos,
            count(*) FILTER (WHERE feedback < 0) AS fb_neg,
            COALESCE(ROUND(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE mode='llm')), 0) AS p95
            FROM assistant_qa_log WHERE created_at >= now() - interval '24 hours'""").fetchone()
        return (f'🤖 <b>LLM Assistant Status</b>\n{hb_line}\n'
                f'Daily budget: {tok:,} / {budget:,} tokens ({tok / max(budget, 1):.1%}) · {calls} API calls\n'
                f'24h Q&amp;A: {s24["total"]} total ({s24["llm_n"]} LLM / {s24["tpl_n"]} template / {s24["blk_n"]} blocked)\n'
                f'24h quality: {s24["err_n"]} API errors · {s24["ncf_n"]} numcheck fails · P95 {int(s24["p95"])} ms\n'
                f'24h feedback: 👍 {s24["fb_pos"]} / 👎 {s24["fb_neg"]}')

    # -- 5. summary ----------------------------------------------------------- #
    def daily(self):
        if self.daily_hour < 0:
            return
        local = datetime.now(timezone(timedelta(hours=self.tz)))
        if local.hour < self.daily_hour:
            return
        key = 'daily:' + local.strftime('%Y-%m-%d')
        if not self.sent(key):
            self.send_once(key, 'daily', self.report_text(title='📊 <b>Summary</b>'))

    def mark(self, tr: dict):
        row = self.db.execute("""SELECT (data->>'close')::float AS c FROM observations WHERE instrument=%s
            AND kind='candle' AND timeframe='1m' ORDER BY period_start_ms DESC LIMIT 1""", (INSTRUMENT,)).fetchone()
        if not row or tr['entry'] is None:
            return None
        sl_pct = float((tr['params'] or {}).get('sl_mult', 1.0)) * float(tr['b_pct'])
        return int(tr['side']) * math.log(row['c'] / float(tr['entry'])) / sl_pct

    def report_text(self, title='📊 <b>Status</b>') -> str:
        now = now_ms()
        eq = self.equity()
        lines = [title + (f' · paper equity ×{eq:.3f}' if eq is not None else ''),
                 format_summary('24h', summarize(self.closed(now - 86_400_000))),
                 format_summary('7 days', summarize(self.closed(now - 7 * 86_400_000))),
                 format_summary('30 days', summarize(self.closed(now - 30 * 86_400_000))),
                 format_summary('All time', summarize(self.closed(0)))]
        opened = self.open_trades()
        for tr in opened:
            if tr['status'] == 'PENDING':
                lines.append(f'Pending fill: {"LONG" if tr["side"] > 0 else "SHORT"} (hour {fmt_time(tr["hour_open_ms"], self.tz)})')
                continue
            lines.append(f'Open: {"LONG" if tr["side"] > 0 else "SHORT"} from {fmt_price(tr["entry"])} '
                         f'({fmt_time(tr["entry_ms"], self.tz)}) · now {fmt_r(self.mark(tr))}')
        if not opened:
            lines.append('No open orders.')
        return '\n'.join(lines)

    def last_text(self) -> str:
        row = self.db.execute("""SELECT payload FROM signal_events WHERE source=%s
            ORDER BY event_time_ms DESC LIMIT 1""", (self.source,)).fetchone()
        if not row:
            return 'No signals yet.'
        ev = row['payload']
        s, d = ev.get('signal') or {}, ev['decision']
        if not s:
            return f'🕐 Hour {fmt_time(ev["hour_open_ms"], self.tz)}: could not be computed ({d.get("error", "missing data")}).'
        return (f'🕐 1h candle {fmt_time(ev["hour_open_ms"], self.tz)} · close {fmt_price(ev["close"])}\n'
                f'p_touch {s["p_touch"]:.3f} (threshold {s.get("thr_touch") or float("nan"):.3f}) · p_up {s["p_up"]:.3f} · '
                f'confidence {s["conf"]:.3f} (LONG threshold {s.get("thr_long") or float("nan"):.3f} / '
                f'SHORT {s.get("thr_short") or float("nan"):.3f})\n'
                f'Direction: {d["side"]} · Signal: {"YES" if d["good"] else "no"}'
                + (f' · order entered: {"yes" if d.get("admitted") else "no (" + str(d.get("skip_reason")) + ")"}'
                   if d['good'] else ''))

    # -- 6. chat commands ----------------------------------------------------- #
    def commands(self):
        if self.update_offset is None:                 # ignore messages sent while the bot was off
            old = self.bot.call('getUpdates', offset=-1, timeout=0)
            self.update_offset = old[-1]['update_id'] + 1 if old else 0
        for upd in self.bot.call('getUpdates', offset=self.update_offset, timeout=0,
                                 allowed_updates=['message', 'channel_post']):
            self.update_offset = upd['update_id'] + 1
            msg = upd.get('message') or upd.get('channel_post') or {}
            if str(msg.get('chat', {}).get('id')) != self.chat:
                continue
            cmd = (msg.get('text') or '').split()[0].split('@')[0].lower() if msg.get('text') else ''
            if cmd == '/status':
                self.bot.send(self.chat, self.report_text())
            elif cmd == '/last':
                self.bot.send(self.chat, self.last_text())
            elif cmd == '/assistant':
                self.bot.send(self.chat, self.assistant_text())
            elif cmd in ('/help', '/start'):
                self.bot.send(self.chat, '/status – statistics, paper equity and open orders\n'
                                         '/last – model output for the latest 1h candle\n'
                                         '/assistant – Guarded LLM Assistant health, token budget & 24h metrics\n'
                                         '/help – help')

    def cycle(self, with_commands=True) -> dict:
        out = {'opened': 0, 'closed': 0, 'skipped': 0, 'step_errors': 0}
        for key, fn in (('opened', self.push_opened), ('closed', self.push_closed), ('skipped', self.push_skipped)):
            try:
                out[key] = fn()
            except Exception:  # noqa: BLE001 - isolate each notification step
                out['step_errors'] += 1
                log.exception('telegram step %s failed', key)
        steps = [('check_health', self.check_health), ('daily', self.daily)]
        if with_commands:
            steps.append(('commands', self.commands))
        for name, fn in steps:
            try:
                fn()
            except Exception:  # noqa: BLE001
                out['step_errors'] += 1
                log.exception('telegram step %s failed', name)
        return out


def telegram_worker(once: bool = False):
    token, chat = env('TELEGRAM_BOT_TOKEN', ''), env('TELEGRAM_CHAT_ID', '')
    poll = env('TELEGRAM_POLL_SECONDS', '5', float)
    with connect() as db:
        if not token or not chat:
            log.warning('telegram disabled: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env '
                        '(then run `docker compose run --rm telegram python -m pipeline telegram-setup`)')
            while not once:
                heartbeat(db, 'telegram', {'state': 'disabled'})
                time.sleep(300)
            return
        bot = Telegram(token)
        notifier = Notifier(db, bot, chat)
        if env_bool('TELEGRAM_STARTUP_MESSAGE', 'true') and not once:
            bot.send(chat, f'🤖 {SYMBOL} H1 strategy bot ({notifier.source}) has started.\n'
                           f'<i>Paper orders (forward test), not trading advice.</i>')
        errors = 0
        while True:
            try:
                result = notifier.cycle()
                heartbeat(db, 'telegram', {'state': 'ok', **result})
                if any(result.values()):
                    log.info('telegram %s', result)
                errors = 0
            except Exception as exc:  # noqa: BLE001
                errors += 1
                heartbeat(db, 'telegram', {'state': 'error', 'error': str(exc)[:300]})
                log.exception('telegram cycle failed')
                if once:
                    raise
                time.sleep(min(300, poll * 2 ** min(errors, 6)))
                continue
            if once:
                return
            time.sleep(poll)


def telegram_setup():
    """Check the token, list the chats that have messaged the bot (to get TELEGRAM_CHAT_ID) and send a test message."""
    token, chat = env('TELEGRAM_BOT_TOKEN', ''), env('TELEGRAM_CHAT_ID', '')
    if not token:
        print('TELEGRAM_BOT_TOKEN is not set in .env. Create a bot with @BotFather and paste the token into .env.')
        raise SystemExit(2)
    bot = Telegram(token)
    me = bot.call('getMe')
    print(f'Bot OK: @{me.get("username")} (id {me.get("id")})')
    if chat and str(chat) == str(me.get('id')):
        print(f'TELEGRAM_CHAT_ID={chat} is the id of the BOT ITSELF, not of your chat. '
              'Use one of the ids in the list below (after sending /start to the bot).')
        chat = ''
    chats = {}
    for upd in bot.call('getUpdates', timeout=0):
        msg = upd.get('message') or upd.get('channel_post') or upd.get('my_chat_member') or {}
        c = msg.get('chat') or {}
        if c:
            chats[c['id']] = c.get('title') or c.get('username') or c.get('first_name') or ''
    if chats:
        print('Chats that recently messaged the bot (use the id as TELEGRAM_CHAT_ID):')
        for cid, name in chats.items():
            print(f'  {cid}\t{name}')
    else:
        print('No chats found yet. Open Telegram and send /start to the bot (or add the bot to a group and send a message), '
              'then run this command again.')
    if chat:
        bot.send(chat, '✅ Connected successfully. The bot will send signals to this chat.')
        print(f'Test message sent to TELEGRAM_CHAT_ID={chat}')

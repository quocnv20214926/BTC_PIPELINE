"""Data access: PostgreSQL (READ-only on pipeline tables; WRITE only to the assistant_* tables) and an in-memory version for tests.

The assistant has no path that writes to strategy_trades / signal_events / strategy_state.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .metrics import CLOSED, pnl_pct

SCHEMA = Path(__file__).with_name("schema.sql")
INSTRUMENT = "binance:usdm:BTCUSDT"


def normalize_trade(row: dict) -> dict:
    """strategy_trades row -> compact dict (side +1/-1, with % of account if closed)."""
    t = dict(row)
    t["side"] = int(t["side"])
    t["side_name"] = "LONG" if t["side"] > 0 else "SHORT"
    t["state"] = dict(t.get("state") or {})
    t["maker"] = bool(t["state"].get("maker")) if t.get("entry") is not None else None
    if t.get("status") in CLOSED and t.get("r_net") is not None and t.get("equity_after") and t.get("risk_frac"):
        t["pnl_pct"] = pnl_pct(float(t["risk_frac"]), float(t["r_net"]), float(t["equity_after"]))
    else:
        t["pnl_pct"] = None
    return t


class Store:
    """Shared interface. Every read function returns plain Python dicts/lists."""

    def trades(self, statuses=None, limit: int | None = None, newest_first: bool = True) -> list[dict]: ...
    def trade(self, trade_id: str) -> dict | None: ...
    def signal(self, signal_id: str) -> dict | None: ...
    def signals(self, since_ms: int, limit: int = 200) -> list[dict]: ...
    def state(self) -> dict: ...
    def get_explanation(self, trade_id: str) -> dict | None: ...
    def put_explanation(self, trade_id: str, rec: dict) -> None: ...
    def log_qa(self, rec: dict) -> str: ...
    def set_feedback(self, qa_id: str, value: int, comment: str = "") -> bool: ...
    def add_usage(self, tokens_in: int, tokens_out: int) -> None: ...
    def usage_today(self) -> int: ...
    def beat(self, details: dict | None = None) -> None: ...
    def candles_1h(self, since_ms: int) -> list: ...
    def candles_1m(self, since_ms: int) -> list: ...
    def last_price(self) -> tuple | None: ...
    def first_signal_ms(self) -> int | None: ...
    def heartbeats(self) -> list[dict]: ...            # [{"service", "updated_ms"}]

    def resolve_trade(self, ref: str) -> dict | None:
        """ref: full id, id prefix (>= 6 characters), 'latest' (most recent trade), 'last_loss' (most recent losing trade)."""
        ref = (ref or "").strip().lower()
        allt = self.trades(limit=None, newest_first=True)
        if ref == "latest":
            return allt[0] if allt else None
        if ref == "last_loss":
            return next((t for t in allt if t["status"] in CLOSED and (t.get("r_net") or 0) <= 0), None)
        if len(ref) >= 6:
            hit = [t for t in allt if t["trade_id"].lower().startswith(ref)]
            if len(hit) == 1:
                return hit[0]
        return None


class MemoryStore(Store):
    """For tests and eval: data is loaded straight into lists."""

    def __init__(self, trades=None, signals=None, state=None, candles=None, heartbeats=None):
        self._heartbeats = [dict(b) for b in (heartbeats or [])]
        self._trades = [normalize_trade(t) for t in (trades or [])]
        self._signals = {s["signal_id"]: s for s in (signals or [])}
        self._state = state or {"equity": 1.0, "last_entry_hour_ms": None}
        self.explanations: dict[str, dict] = {}
        self.qa: dict[str, dict] = {}
        self.tokens_in = self.tokens_out = 0
        self.last_beat: dict | None = None
        self._candles = [list(c) for c in (candles or [])]

    def trades(self, statuses=None, limit=None, newest_first=True):
        out = [t for t in self._trades if not statuses or t["status"] in statuses]
        out.sort(key=lambda t: t["hour_open_ms"], reverse=newest_first)
        return out[:limit] if limit else out

    def trade(self, trade_id):
        return next((t for t in self._trades if t["trade_id"] == trade_id), None)

    def signal(self, signal_id):
        return self._signals.get(signal_id)

    def signals(self, since_ms, limit=200):
        out = [s for s in self._signals.values() if s["event_time_ms"] >= since_ms]
        out.sort(key=lambda s: s["event_time_ms"], reverse=True)
        return out[:limit]

    def heartbeats(self):
        return [dict(b) for b in self._heartbeats]

    def state(self):
        return dict(self._state)

    def get_explanation(self, trade_id):
        return self.explanations.get(trade_id)

    def put_explanation(self, trade_id, rec):
        self.explanations[trade_id] = dict(rec)

    def log_qa(self, rec):
        qid = uuid.uuid4().hex
        self.qa[qid] = {**rec, "id": qid, "feedback": None}
        return qid

    def set_feedback(self, qa_id, value, comment=""):
        if qa_id not in self.qa:
            return False
        self.qa[qa_id]["feedback"], self.qa[qa_id]["comment"] = value, comment
        return True

    def add_usage(self, tokens_in, tokens_out):
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out

    def usage_today(self):
        return self.tokens_in + self.tokens_out

    def beat(self, details=None):
        self.last_beat = {"updated_ms": now_ms(), "details": dict(details or {})}

    def candles_1h(self, since_ms):
        return [c for c in self._candles if c[0] >= since_ms]

    def candles_1m(self, since_ms):          # in memory: the candles already loaded (granularity depends on the loaded data)
        return [c for c in self._candles if c[0] >= since_ms]

    def last_price(self):
        return (self._candles[-1][4], self._candles[-1][0]) if self._candles else None

    def first_signal_ms(self):
        ts = [s["event_time_ms"] for s in self._signals.values()]
        return min(ts) if ts else None


class PgStore(Store):
    """The pipeline's PostgreSQL. Each call opens a short connection (low traffic, simple, never keeps a broken connection)."""

    def __init__(self, url: str, source: str):
        import psycopg  # noqa: F401  (fail early if the library is missing)
        self.url, self.source = url, source

    def _db(self):
        import psycopg
        from psycopg.rows import dict_row
        return psycopg.connect(self.url, autocommit=True, row_factory=dict_row)

    def init_schema(self):
        with self._db() as db:
            db.execute(SCHEMA.read_text(encoding="utf-8"))

    def trades(self, statuses=None, limit=None, newest_first=True):
        q = "SELECT * FROM strategy_trades WHERE source=%s"
        args: list = [self.source]
        if statuses:
            q += " AND status = ANY(%s)"
            args.append(list(statuses))
        q += " ORDER BY hour_open_ms " + ("DESC" if newest_first else "ASC")
        if limit:
            q += " LIMIT %s"
            args.append(int(limit))
        with self._db() as db:
            return [normalize_trade(r) for r in db.execute(q, args).fetchall()]

    def trade(self, trade_id):
        with self._db() as db:
            r = db.execute("SELECT * FROM strategy_trades WHERE source=%s AND trade_id=%s", (self.source, trade_id)).fetchone()
        return normalize_trade(r) if r else None

    def signal(self, signal_id):
        with self._db() as db:
            r = db.execute("SELECT payload FROM signal_events WHERE source=%s AND signal_id=%s", (self.source, signal_id)).fetchone()
        return r["payload"] if r else None

    def signals(self, since_ms, limit=200):
        with self._db() as db:
            rows = db.execute("""SELECT payload FROM signal_events WHERE source=%s AND event_time_ms >= %s
                                 ORDER BY event_time_ms DESC LIMIT %s""", (self.source, int(since_ms), int(limit))).fetchall()
        return [r["payload"] for r in rows if r["payload"] and r["payload"].get("signal")]

    def heartbeats(self):
        with self._db() as db:                           # details are deliberately not read: they can describe the infrastructure
            rows = db.execute("SELECT service,updated_at FROM service_heartbeats").fetchall()
        return [{"service": r["service"], "updated_ms": int(r["updated_at"].timestamp() * 1000)} for r in rows]

    def state(self):
        with self._db() as db:
            r = db.execute("SELECT equity,last_entry_hour_ms,updated_at FROM strategy_state WHERE source=%s", (self.source,)).fetchone()
        return dict(r) if r else {"equity": None, "last_entry_hour_ms": None}

    def get_explanation(self, trade_id):
        with self._db() as db:
            r = db.execute("SELECT * FROM assistant_explanations WHERE trade_id=%s", (trade_id,)).fetchone()
        return dict(r) if r else None

    def put_explanation(self, trade_id, rec):
        from psycopg.types.json import Jsonb
        with self._db() as db:
            db.execute("""INSERT INTO assistant_explanations(trade_id,mode,model,text,facts,checks,tokens_in,tokens_out)
                VALUES(%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (trade_id) DO UPDATE SET mode=excluded.mode, model=excluded.model,
                text=excluded.text, facts=excluded.facts, checks=excluded.checks, tokens_in=excluded.tokens_in,
                tokens_out=excluded.tokens_out, created_at=now()""",
                       (trade_id, rec["mode"], rec.get("model"), rec["text"], Jsonb(rec["facts"]), Jsonb(rec.get("checks") or {}),
                        rec.get("tokens_in", 0), rec.get("tokens_out", 0)))

    def log_qa(self, rec):
        from psycopg.types.json import Jsonb
        qid = uuid.uuid4().hex
        with self._db() as db:
            db.execute("""INSERT INTO assistant_qa_log(id,session_id,question,answer,mode,model,tools,flags,tokens_in,tokens_out,latency_ms)
                VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                       (qid, rec.get("session_id"), rec.get("question"), rec.get("answer"), rec.get("mode"), rec.get("model"),
                        Jsonb(rec.get("tools") or []), Jsonb(rec.get("flags") or {}), rec.get("tokens_in", 0),
                        rec.get("tokens_out", 0), rec.get("latency_ms", 0)))
        return qid

    def set_feedback(self, qa_id, value, comment=""):
        with self._db() as db:
            r = db.execute("UPDATE assistant_qa_log SET feedback=%s, comment=%s WHERE id=%s RETURNING id",
                           (int(value), (comment or "")[:500], qa_id)).fetchone()
        return bool(r)

    def add_usage(self, tokens_in, tokens_out):
        with self._db() as db:
            db.execute("""INSERT INTO assistant_usage(day,tokens_in,tokens_out,calls) VALUES (CURRENT_DATE,%s,%s,1)
                ON CONFLICT (day) DO UPDATE SET tokens_in=assistant_usage.tokens_in+excluded.tokens_in,
                tokens_out=assistant_usage.tokens_out+excluded.tokens_out, calls=assistant_usage.calls+1""",
                       (int(tokens_in), int(tokens_out)))

    def usage_today(self):
        with self._db() as db:
            r = db.execute("SELECT tokens_in+tokens_out AS t FROM assistant_usage WHERE day=CURRENT_DATE").fetchone()
        return int(r["t"]) if r else 0

    def beat(self, details=None):
        from psycopg.types.json import Jsonb
        with self._db() as db:
            db.execute("""INSERT INTO assistant_heartbeat(service,updated_at,details) VALUES('assistant',now(),%s)
                ON CONFLICT (service) DO UPDATE SET updated_at=now(), details=excluded.details""",
                       (Jsonb(details or {}),))

    def candles_1h(self, since_ms):
        with self._db() as db:
            rows = db.execute("""SELECT (period_start_ms/3600000)*3600000 AS h,
                (array_agg((data->>'open')::float ORDER BY period_start_ms))[1] AS o, max((data->>'high')::float) AS hi,
                min((data->>'low')::float) AS lo, (array_agg((data->>'close')::float ORDER BY period_start_ms DESC))[1] AS c
                FROM observations WHERE instrument=%s AND kind='candle' AND timeframe='1m' AND period_start_ms >= %s
                GROUP BY 1 ORDER BY 1""", (INSTRUMENT, int(since_ms))).fetchall()
        return [[int(r["h"]), r["o"], r["hi"], r["lo"], r["c"]] for r in rows]

    def candles_1m(self, since_ms):
        with self._db() as db:
            rows = db.execute("""SELECT period_start_ms AS t, (data->>'open')::float AS o, (data->>'high')::float AS hi,
                (data->>'low')::float AS lo, (data->>'close')::float AS c FROM observations WHERE instrument=%s AND kind='candle'
                AND timeframe='1m' AND period_start_ms >= %s ORDER BY period_start_ms""", (INSTRUMENT, int(since_ms))).fetchall()
        return [[int(r["t"]), r["o"], r["hi"], r["lo"], r["c"]] for r in rows]

    def last_price(self):
        with self._db() as db:
            r = db.execute("""SELECT (data->>'close')::float AS c, period_start_ms FROM observations WHERE instrument=%s
                AND kind='candle' AND timeframe='1m' ORDER BY period_start_ms DESC LIMIT 1""", (INSTRUMENT,)).fetchone()
        return (r["c"], int(r["period_start_ms"])) if r else None

    def first_signal_ms(self):
        with self._db() as db:
            r = db.execute("SELECT min(event_time_ms) AS t FROM signal_events WHERE source=%s", (self.source,)).fetchone()
        return int(r["t"]) if r and r["t"] is not None else None


def now_ms() -> int:
    return int(time.time() * 1000)


def ms_to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)

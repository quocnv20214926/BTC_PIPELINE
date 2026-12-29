"""Web: FastAPI. Static UI + read-only API for the assistant. Run: python -m assistant"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import charts, explain as E, metrics, views
from .agent import Assistant
from .store import now_ms

WEB = Path(__file__).with_name("web")


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[dict] = []


class FeedbackIn(BaseModel):
    qa_id: str
    value: int = Field(ge=-1, le=1)
    comment: str = ""


def client_ip(req, trusted_proxies: int = 0) -> str:
    """IP used for rate limiting. By default it is the IP of the direct connection (headers are not trusted, to prevent X-Forwarded-For spoofing).
    Behind a reverse proxy / Tailscale Funnel: set ASSISTANT_TRUSTED_PROXIES = number of trusted proxies; take the N-th element
    from the RIGHT of X-Forwarded-For (the part the trusted proxies append themselves), not the leftmost one the client declares."""
    direct = req.client.host if req.client else "anon"
    if trusted_proxies <= 0:
        return direct
    hops = [h.strip() for h in (req.headers.get("x-forwarded-for") or "").split(",") if h.strip()]
    return hops[-trusted_proxies] if len(hops) >= trusted_proxies else direct


def create_app(store, settings, llm=None, warm: bool = False) -> FastAPI:
    app = FastAPI(title="BTC assistant", docs_url=None, redoc_url=None)
    bot = Assistant(store, settings, llm)
    cs = charts.CandleSource(settings.candles_csv, store)
    def _beat_payload() -> dict:
        try:
            used = int(store.usage_today())
        except Exception:
            used = None
        return {
            "llm_enabled": bool(settings.llm_enabled and llm is not None),
            "model": settings.model_chat,
            "tokens_today": used,
            "daily_token_budget": settings.daily_token_budget,
        }

    if warm:
        import threading, time

        def loop():
            while True:
                try:
                    store.beat(_beat_payload())
                except Exception as e:
                    print("[assistant] heartbeat error:", type(e).__name__)
                try:
                    for t in store.trades(None, 5):
                        if t["status"] != "CANCELLED" and not store.get_explanation(t["trade_id"]):
                            E.explain_trade(store, settings, llm, t["trade_id"])
                except Exception as e:  # background: must not crash the web server
                    print("[assistant] warm-up error:", type(e).__name__)
                time.sleep(60)
        threading.Thread(target=loop, daemon=True).start()

    app.mount("/static", StaticFiles(directory=str(WEB / "vendor")), name="static")

    @app.get("/health")
    def health():
        bp = _beat_payload()
        return {"ok": True, "llm": bp["llm_enabled"], "model": bp["model"],
                "tokens_today": bp["tokens_today"], "daily_token_budget": bp["daily_token_budget"]}

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        from fastapi import Response
        return Response(status_code=204)

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/signals")
    def signals(limit: int = 3):
        return views.signals_view(store, settings, max(1, min(limit, 10)))

    @app.get("/api/overview")
    def overview():
        return views.overview(store, settings)

    @app.get("/api/chart")
    def chart(tab: str = "paper"):
        try:
            return views.chart_view(store, settings, cs, tab)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/candles")
    def candles(tf: str, frm: int = Query(alias="from"), to: int = 0):
        if tf not in charts.TF_MS:
            raise HTTPException(400, "tf must be 5m | 15m | 1h | 4h | 1d")
        if to <= 0:
            to = now_ms()
        if frm < 0 or to < frm:
            raise HTTPException(400, "invalid time range")
        rows = cs.range(tf, frm, to)
        return {"tf": tf, "candles": [{"time": r[0] // 1000, "open": r[1], "high": r[2], "low": r[3], "close": r[4]} for r in rows]}

    @app.get("/api/trades")
    def trades(limit: int = 30):
        return [{"trade_id": t["trade_id"][:8], "side": t["side_name"], "status": t["status"], "r_net": t.get("r_net"),
                 "pct": t.get("pnl_pct"), "time_ms": t["hour_open_ms"]} for t in store.trades(None, max(1, min(limit, 100)))]

    @app.get("/api/trades/{ref}/explain")
    def trade_explain(ref: str, request: Request):
        if not bot.limiter.allow("exp:" + client_ip(request, settings.trusted_proxies)):
            raise HTTPException(429, "too many requests")
        rec = E.explain_trade(store, settings, llm, ref)
        if not rec:
            raise HTTPException(404, "trade not found")
        return {"text": rec["text"], "mode": rec["mode"], "facts": rec["facts"]}

    @app.get("/api/performance")
    def performance(period: str = "all"):
        try:
            lo, hi, label = metrics.period_bounds(period, now_ms())
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {**metrics.performance(metrics.window(store.trades(), lo, hi), settings.start_equity), "period_label": label}

    @app.post("/api/chat")
    def chat(body: ChatIn, request: Request):
        return JSONResponse(bot.ask(body.question, client_ip(request, settings.trusted_proxies), body.history))

    @app.post("/api/feedback")
    def feedback(body: FeedbackIn):
        if not store.set_feedback(body.qa_id, body.value, body.comment):
            raise HTTPException(404, "answer not found")
        return {"ok": True}

    return app

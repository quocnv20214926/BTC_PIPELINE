"""Assistant configuration (read from environment variables / .env). Key values are never printed anywhere."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Path | None = None) -> None:
    """Load the project-root .env into os.environ (existing variables are not overwritten). Malformed lines are skipped."""
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


@dataclass(frozen=True)
class Settings:
    source: str = "strategy_h1_v2"            # trade source in strategy_trades / signal_events
    database_url: str = ""
    api_key: str = ""                          # OPENAI_API_KEY; empty -> run in template mode (no LLM calls)
    model_chat: str = "gpt-5.6-luna"
    model_explain: str = "gpt-5.6-luna"
    model_judge: str = "gpt-5.6-terra"         # eval only; must differ from the model that generates answers
    reasoning_effort: str = "low"              # none | low | medium | high | xhigh | max; empty = provider default
    temperature: float | None = None           # None = not sent (some newer models do not accept this parameter)
    max_iterations: int = 6                    # cap on tool-call rounds within a single question
    max_tokens: int = 2000                     # output limit per call; includes reasoning tokens
    daily_token_budget: int = 400_000          # total input + output tokens per day; when exhausted, switch to template mode
    rate_per_min: int = 20
    rate_per_day: int = 300
    start_equity: float = 1.0
    risk_per_trade: float = 0.01
    utc_offset_hours: int = 7
    kb_dir: Path = ROOT / "assistant" / "kb"
    artifacts_dir: Path = ROOT / "artifacts" / "1h_strategy_v2"
    port: int = 8001
    trusted_proxies: int = 0                   # number of trusted reverse proxies in front of the service (0 = do not trust X-Forwarded-For)
    account_usdt: float = 10000.0              # hypothetical account used to convert position size to BTC (display only)
    paper_since: str = ""                      # YYYY-MM-DD; empty = the first paper trade
    candles_csv: Path = ROOT / "historical_data" / "BTCUSDT_5m_all.csv"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.api_key)


def get_settings() -> Settings:
    load_env()
    chat = os.environ.get("ASSISTANT_MODEL") or "gpt-5.6-luna"       # LLM_MODEL belongs to llm_branch, not read here
    temp = os.environ.get("ASSISTANT_TEMPERATURE")
    return Settings(
        source=os.environ.get("ASSISTANT_SOURCE", "strategy_h1_v2"),
        database_url=os.environ.get("DATABASE_URL", ""),
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        model_chat=chat,
        model_explain=os.environ.get("ASSISTANT_EXPLAIN_MODEL") or chat,
        model_judge=os.environ.get("ASSISTANT_JUDGE_MODEL", "gpt-5.6-terra"),
        reasoning_effort=os.environ.get("ASSISTANT_REASONING_EFFORT", "low"),
        temperature=float(temp) if temp not in (None, "") else None,
        max_iterations=int(_f("ASSISTANT_MAX_ITERATIONS", 6)),
        max_tokens=int(_f("ASSISTANT_MAX_TOKENS", 2000)),
        daily_token_budget=int(_f("ASSISTANT_DAILY_TOKENS", 400_000)),
        rate_per_min=int(_f("ASSISTANT_RATE_PER_MIN", 20)),
        rate_per_day=int(_f("ASSISTANT_RATE_PER_DAY", 300)),
        start_equity=_f("STRATEGY_START_EQUITY", 1.0),
        risk_per_trade=_f("ASSISTANT_RISK_PER_TRADE", 0.01),
        utc_offset_hours=int(_f("TELEGRAM_UTC_OFFSET_HOURS", 7)),
        port=int(_f("ASSISTANT_PORT", 8001)),
        trusted_proxies=max(0, int(_f("ASSISTANT_TRUSTED_PROXIES", 0))),
        account_usdt=_f("ASSISTANT_ACCOUNT_USDT", 10000),
        paper_since=os.environ.get("ASSISTANT_PAPER_SINCE") or os.environ.get("PUBLIC_SINCE", ""),
        candles_csv=Path(os.environ.get("ASSISTANT_CANDLES_CSV") or ROOT / "historical_data" / "BTCUSDT_5m_all.csv"),
    )

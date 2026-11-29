import uvicorn

from .config import get_settings, load_env
from .server import create_app


def main():
    load_env()
    s = get_settings()
    if not s.database_url:
        raise SystemExit("Thiếu DATABASE_URL")
    from .store import PgStore
    store = PgStore(s.database_url, s.source)
    store.init_schema()
    llm = None
    if s.llm_enabled:
        from .llm import AnthropicLLM
        llm = AnthropicLLM(s.api_key, s.temperature)
    print(f"[assistant] chế độ: {'LLM ' + s.model_chat if llm else 'mẫu (không có ANTHROPIC_API_KEY)'}; cổng {s.port}")
    uvicorn.run(create_app(store, s, llm, warm=True), host="0.0.0.0", port=s.port, log_level="warning")


main()

import uvicorn

from .config import get_settings, load_env
from .server import create_app


def main():
    load_env()
    s = get_settings()
    if not s.database_url:
        raise SystemExit("DATABASE_URL is missing")
    from .store import PgStore
    store = PgStore(s.database_url, s.source)
    store.init_schema()
    llm = None
    if s.llm_enabled:
        from .llm import OpenAILLM
        llm = OpenAILLM(s.api_key, s.temperature, s.reasoning_effort)
    print(f"[assistant] mode: {'LLM ' + s.model_chat if llm else 'template (no OPENAI_API_KEY)'}; port {s.port}")
    uvicorn.run(create_app(store, s, llm, warm=True), host="0.0.0.0", port=s.port, log_level="warning")


main()

-- Assistant tables (created at startup, idempotent). The assistant writes to no other pipeline table.
CREATE TABLE IF NOT EXISTS assistant_explanations (
    trade_id text PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    mode text NOT NULL,                       -- llm | template
    model text,
    text text NOT NULL,
    facts jsonb NOT NULL,
    checks jsonb NOT NULL DEFAULT '{}'::jsonb,
    tokens_in integer NOT NULL DEFAULT 0,
    tokens_out integer NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS assistant_qa_log (
    id text PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    session_id text,
    question text,                            -- personal information redacted
    answer text,
    mode text,                                -- llm | template | blocked | budget
    model text,
    tools jsonb NOT NULL DEFAULT '[]'::jsonb,
    flags jsonb NOT NULL DEFAULT '{}'::jsonb,
    tokens_in integer NOT NULL DEFAULT 0,
    tokens_out integer NOT NULL DEFAULT 0,
    latency_ms integer NOT NULL DEFAULT 0,
    feedback smallint,
    comment text
);
CREATE INDEX IF NOT EXISTS assistant_qa_log_time ON assistant_qa_log(created_at DESC);
CREATE TABLE IF NOT EXISTS assistant_usage (
    day date PRIMARY KEY,
    tokens_in bigint NOT NULL DEFAULT 0,
    tokens_out bigint NOT NULL DEFAULT 0,
    calls integer NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS assistant_heartbeat (
    service text PRIMARY KEY,
    updated_at timestamptz NOT NULL DEFAULT now(),
    details jsonb NOT NULL DEFAULT '{}'::jsonb
);

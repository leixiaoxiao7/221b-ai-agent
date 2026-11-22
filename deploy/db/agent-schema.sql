-- ============================================================================
-- 221b Agent Database Schema v2.1
-- PostgreSQL 14+  库: 221b_agent  端口: 5433
-- Python Agent 的工作区。agent.py 当前不读写本库。
-- Agent 不直写 Business DB 的 cases / evidences / graph 表。
-- ============================================================================

CREATE TABLE checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    parent_id TEXT,
    checkpoint JSONB NOT NULL,
    metadata JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (thread_id, checkpoint_id)
);

CREATE INDEX idx_checkpoints_thread ON checkpoints(thread_id, created_at DESC);

COMMENT ON TABLE checkpoints IS 'LangGraph Checkpointer 会话持久化';
COMMENT ON COLUMN checkpoints.thread_id IS '对应 Business DB 的 case_id';
COMMENT ON COLUMN checkpoints.checkpoint IS 'LangGraph 状态快照';

CREATE TABLE conversations (
    conversation_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('human', 'assistant', 'system', 'tool')),
    content TEXT NOT NULL,
    tool_calls JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_conversations_case ON conversations(case_id, created_at);

COMMENT ON TABLE conversations IS '可查询的对话历史。case_id 软关联 Business DB';

CREATE TABLE task_records (
    task_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
           CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    input_params JSONB,
    output_result JSONB,
    error_message TEXT,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_task_records_case ON task_records(case_id, created_at DESC);

COMMENT ON TABLE task_records IS 'Agent 任务执行记录，如 supplement_evidence、entity_merge、draft_report';

CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TABLE investigation_sessions (
    session_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active'
           CHECK (status IN ('active', 'paused', 'completed')),
    current_step TEXT,
    steps_completed TEXT[],
    findings JSONB DEFAULT '[]',
    started_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

CREATE INDEX idx_investigation_sessions_case ON investigation_sessions(case_id);

CREATE TRIGGER trg_investigation_sessions_updated_at
    BEFORE UPDATE ON investigation_sessions
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

COMMENT ON TABLE investigation_sessions IS 'Agent 调查会话汇总';

CREATE TABLE entity_merge_suggestions (
    suggestion_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    node_ids TEXT[] NOT NULL,
    merged_display_name TEXT NOT NULL,
    reason TEXT NOT NULL,
    confidence NUMERIC(3, 2) CHECK (confidence >= 0 AND confidence <= 1),
    review_status TEXT NOT NULL DEFAULT 'pending'
                  CHECK (review_status IN ('pending', 'approved', 'rejected')),
    reviewed_by TEXT,
    reviewed_at TIMESTAMPTZ,
    merge_executed BOOLEAN DEFAULT FALSE,
    merged_node_id TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_entity_merge_suggestions_case
    ON entity_merge_suggestions(case_id, review_status);

COMMENT ON TABLE entity_merge_suggestions IS 'AI 生成的实体归并建议。人工确认后 Go 才改 Business DB 的 graph_nodes';
COMMENT ON COLUMN entity_merge_suggestions.reason IS 'Agent 生成的归并理由';
COMMENT ON COLUMN entity_merge_suggestions.review_status IS 'pending 由系统设置; approved / rejected 由人工操作';
COMMENT ON COLUMN entity_merge_suggestions.reviewed_by IS 'Business DB users.username';

CREATE TABLE generated_graph_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    nodes JSONB NOT NULL,
    edges JSONB NOT NULL,
    purpose TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_generated_graph_snapshots_case
    ON generated_graph_snapshots(case_id, created_at DESC);

COMMENT ON TABLE generated_graph_snapshots IS 'Agent 生成的图分析快照，用途如 risk_analysis、path_finding、report_generation';
